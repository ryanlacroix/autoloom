"""Sandboxed file access: every path is confined to one project directory.

The one deliberate widening is allowed_dirs: directories the harness lists
there (loom.py passes /tmp on Linux) may be read and written like any other
path in the sandbox — subject to the same approver, and still refused if they
are blocked files or protected directories, or a symlink pointing out of them.

The file tools are the base capability; shell commands are the one deliberate
extension, and only when the harness passes a runner: run_command delegates to
an injected CommandRunner (core/commands.py) — the model's test-and-iterate
channel — still confirmed by the same approver every write goes through.
Screen capture is the same shape once more: screenshot delegates to an injected
ScreenRunner (core/screen.py), the model's window-watching channel, gated by the
runner's absence exactly like command execution, and confirmed by the same
approver too.

Also handles text encodings (UTF-8, or a fallback such as cp1252) and line
endings, so files are written back in the format they were read in. Every
write (overwrite, edit, append) is confirmed by an injected approver — in the
harness, a prompt showing a coloured diff of just the areas that changed — and
a write to a file that looks executable by convention (a build or test entry
file) carries an extra warning. Nothing
inside a protected directory such as .git — whose config and hooks are a
command-execution vector — can be read or written, list_directory does not
even show such directories, and search never follows a
symlink, so nothing outside the workspace can be reached through the walk.
"""

import base64
import codecs
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from core.redact import Redactor
from ui import style
from ui.diff import render_diff

# The command runner is optional and arrives fully built (core/commands.py):
# only its type is named here, because commands.py imports ToolError and the
# Approver alias from this module, so a runtime import would be circular.
# The screen runner (core/screen.py) is the same shape: it imports this
# module's aliases too, so its Workspace type is named here only for the checks.
if TYPE_CHECKING:
    from core.commands import CommandRunner
    from core.screen import ScreenRunner

MAX_READ_BYTES = 1_000_000
MAX_WRITE_BYTES = 1_000_000
MAX_LIST_ENTRIES = 500
MAX_SEARCH_RESULT_CAP = 500     # hard ceiling for search's max_results parameter
MAX_MATCH_CHARS = 200           # matching-line text kept per search result
MAX_SEARCH_FILES = 5_000        # files scanned before search stops with a note
MAX_SEARCH_BYTES = 100_000_000  # bytes scanned before search stops with a note
MAX_FILE_BYTES = 100_000_000    # any one file larger than this is never read into memory
                                # whole: search skips it with a note and read_file refuses
                                # it, so one huge file in the workspace cannot exhaust memory
# The per-image cap on both image paths (read_image, and the screen capture's
# image mode in core/screen.py): the endpoint's own per-image size limit —
# about 3.75 MB — in raw bytes; base64 inflates it by roughly a third on the
# wire. An image over the cap is refused (read_image) or falls back to the
# capture's text form (screen.py), never sent to be rejected server-side.
MAX_IMAGE_BYTES = 3_750_000

# The media types the image paths accept, sniffed from the file's magic bytes:
# exactly the four the endpoint's image blocks carry. Anything else — a text
# file, a PDF, a renamed executable — is refused rather than labelled and sent.
def sniff_image_type(data: bytes) -> str | None:
    """The media type of an image's bytes by magic number, or None.

    Only the header is looked at: the sniff classifies, it does not validate,
    and a file whose body does not match its header fails at the endpoint (or,
    for the harness's own PNG encoder, never happens).
    """
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def image_block(data: bytes, media_type: str) -> dict:
    """The endpoint's image content block: base64 of the image's bytes.

    The one place image bytes enter the harness's message shapes, shared by
    read_image and the capture's image mode. Redaction never touches it
    (core/redact.py passes image blocks through), and history trimming
    degrades a whole old tool result — image included — to its placeholder.
    """
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": media_type, "data": base64.b64encode(data).decode("ascii")},
    }

# Writes to files that look executable by convention get an extra warning line in
# the confirmation prompt: the file may run when the user next builds or tests.
# A deliberately tiny tripwire, not an inventory of runnable files — anything the
# user runs is their own decision, made while reading the diff it points at.
EXEC_RISK_NAMES = (
    "Makefile",
    "conftest.py",
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "package.json",
    "requirements.txt",
    "Pipfile",
    "Cargo.toml",
)
EXEC_RISK_PARTS = ("__pycache__", "venv", ".venv", "node_modules")

# The one thing a write — and a command run — needs from outside the sandbox:
# the approver is asked before it happens, given the message, the pre-rendered
# diff lines (empty for a command, whose prompt shows the command text itself),
# the exec-risk note (or None), and the question line the prompt asks with
# (None for the write question, "Run this command?" for a command), and
# returns True to allow it. The Workspace never reads input itself; loom.py
# injects the interactive prompt (or --yes's printed note), and the tests
# inject whatever behavior they need.
Approver = Callable[[str, list[str], str | None, str | None], bool]

# Absolute-path tokens in error text that scrub_paths() rewrites relative to
# the workspace root: a Windows drive letter with its separator, or a leading
# separator — but never one embedded in a URL (every '/' of 'https://…' is
# preceded by ':' or '/'), nor a relative path such as './api/config.py' or
# 'core/redact.py', which do not start with a separator. A token must also
# carry a second separator, so bare slash-words in prose ('/talk', '/plan')
# stay as they are instead of being rewritten as '../talk'.
_ABS_PATH_RE = re.compile(r"""(?<![\w:/\\.-])(?:[A-Za-z]:[\\/]|[\\/])[^\s"'()<>,;]*[\\/][^\s"'()<>,;]*""")

# Case-insensitive path keys, for blocked files and protected directories. A
# filesystem can be case-insensitive while case-preserving (macOS's default
# APFS/HFS+, Windows), and there Path.resolve() keeps the spelling it was
# handed: exact Path comparison would let a model naming
# 'CONFIG/ollama_config.json' or '.loom-temp/Paste.TXT' through to the very
# files blocked and protected_dirs exist to keep it away from. normcase folds
# '/' and case on Windows; casefold covers the rest. On a case-sensitive
# filesystem this can only over-block a differently spelled sibling — the safe
# direction to err in — and .git already gets the same treatment by part.


def norm_key(path: Path) -> str:
    """The case-insensitive spelling of a resolved path, for the sets above."""
    return os.path.normcase(str(path)).casefold()


def at_or_under(path_key: str, dir_key: str) -> bool:
    """Whether one normalized path key is another, or sits under it."""
    if path_key == dir_key:
        return True
    if dir_key.endswith(os.sep):  # a filesystem root, e.g. '/' or 'C:\'
        return path_key.startswith(dir_key)
    return path_key.startswith(dir_key + os.sep)


def split_file_lines(text: str) -> list[str]:
    """The lines of decoded file text, numbered the same way by every tool.

    search and read_file's line window must agree on where the lines are:
    str.splitlines() also breaks on \\r, \\f, \\v, the \\x1c-\\x1e group, \\x85
    and the Unicode line separators, so a file holding any of them would give
    search one numbering and read_file another, and an offset taken from a
    search hit would land on the wrong line. Both tools therefore split here:
    on '\\n' only, after CRLF has been normalised, with the trailing empty
    piece dropped — the trailing newline is layout, not a line.
    """
    rows = text.replace("\r\n", "\n").split("\n")
    if rows and rows[-1] == "":
        rows.pop()
    return rows


# Windows reserves a handful of names as devices no matter which directory
# names them (CON, NUL, COM1, ...), and its colon introduces an alternate data
# stream (file.txt:stream) the approval diff would not show: an approved write
# would land somewhere other than the file the diff described — on the console,
# into the void (NUL), or in a hidden stream — so both are refused on Windows.
_WINDOWS_DEVICES = frozenset(
    {"CON", "PRN", "AUX", "NUL"} | {f"COM{i}" for i in range(1, 10)} | {f"LPT{i}" for i in range(1, 10)}
)


def windows_name_error(parts: tuple[str, ...]) -> str | None:
    """Why the path's components are unusable as a file name on Windows, or None.

    Win32 strips trailing dots and spaces from each component and treats any
    name whose first dot-separated piece is a device name as that device —
    'CON.txt' included — so both spellings are covered.
    """
    for part in parts:
        if ":" in part:
            return f"'{part}' contains ':' (a Windows drive or alternate-data-stream marker)"
        stem = part.rstrip(" .").split(".", 1)[0].upper()
        if stem in _WINDOWS_DEVICES:
            return f"'{part}' is a reserved Windows device name"
    return None


class ToolError(Exception):
    """An error reported back to the model as a failed tool result."""


class Workspace:
    """Confines all file access to one root directory (plus allowed_dirs)."""

    def __init__(
        self,
        root: Path,
        approver: Approver,
        fallback_encoding: str = "cp1252",
        blocked: tuple[Path, ...] = (),
        protected_parts: tuple[str, ...] = (".git",),
        protected_dirs: tuple[Path, ...] = (),
        allowed_dirs: tuple[Path, ...] = (),
        exec_risk_names: tuple[str, ...] = EXEC_RISK_NAMES,
        exec_risk_parts: tuple[str, ...] = EXEC_RISK_PARTS,
        redactor: Redactor | None = None,
        commands: "CommandRunner | None" = None,
        screen: "ScreenRunner | None" = None,
    ):
        self.root = root.resolve()
        # Asked before every write; True allows it (see the Approver note above).
        self.approver = approver
        self.fallback_encoding = fallback_encoding
        # The redaction filter, applied BEFORE any length cut so a configured
        # string straddling a truncation boundary is redacted whole rather than
        # leaking its visible fragment: search redacts each line before both its
        # match and its 200-char cap, and read_file's windowed read redacts the
        # page before its 1 MB cap (which can cut mid-line). agent.py redacts
        # every tool result a second time afterward — a harmless double pass.
        self.redactor = redactor
        # Files the model may never read or write, even inside the workspace (e.g. the key file).
        # Kept as case-insensitive keys (see norm_key): a case-preserving filesystem would
        # resolve the spelling the model typed, so exact comparison would miss it.
        self.blocked = frozenset(norm_key(p.resolve()) for p in blocked)
        # Path components nothing may sit in or under, compared case-insensitively so a
        # Windows '.GIT' checkout is covered: .git's config and hooks are a
        # command-execution vector if written, so the whole directory is off limits.
        self.protected_parts = frozenset(part.lower() for part in protected_parts)
        # Whole directories, by resolved path, nothing may sit in or under: the
        # harness's own configuration (config/, which holds the API keys and the
        # redaction list) is denied here rather than by name in protected_parts,
        # so an unrelated project's own "config" directory stays reachable.
        # resolve() keeps this working even when the directory does not exist.
        # Kept as case-insensitive keys, like blocked above.
        self.protected_dirs = frozenset(norm_key(p.resolve()) for p in protected_dirs)
        # Whole directories, by resolved path, the model MAY reach even though
        # they sit outside the workspace: the harness passes /tmp on Linux, the
        # one scratch directory a model legitimately needs for shell-adjacent
        # work. The set widens containment only — blocked files and protected
        # directories are still refused inside it, and resolve() still follows
        # symlinks first, so a link inside an allowed directory that points
        # outside it is refused like any other escape. Kept as case-insensitive
        # keys, like the two sets above.
        self.allowed_dirs = frozenset(norm_key(p.resolve()) for p in allowed_dirs)
        # Filenames, and parent directory components, whose writes carry the extra
        # confirmation warning (see EXEC_RISK_NAMES / EXEC_RISK_PARTS above).
        self.exec_risk_names = frozenset(name.lower() for name in exec_risk_names)
        self.exec_risk_parts = frozenset(part.lower() for part in exec_risk_parts)
        # Encoding and line ending of each file the model has read or written,
        # so writes can be saved back in the same format.
        self.formats: dict[Path, tuple[str, str]] = {}
        # The shell-command runner (core/commands.py), present only when
        # command execution is enabled: run_command refuses without one, so
        # absence is the gate, and the runner owns the execution itself.
        self.commands = commands
        # The screen-capture runner (core/screen.py), present only when screen
        # capture is enabled and the platform has a backend: screenshot refuses
        # without one — the same absence-is-the-gate pattern, and the runner
        # owns the capture itself.
        self.screen = screen

    def _denial(self, resolved: Path) -> str | None:
        """Why a resolved path may not be touched, or None when it may be.

        The one access rule, shared by resolve() (which turns the reason into a
        ToolError naming the path the model asked for), search's directory
        walk (which silently skips what it refuses), and list_directory (which
        hides what it refuses), so the three can never drift apart: the path
        must be the workspace root or under it — or, for the directories the
        harness lists in allowed_dirs (such as /tmp on Linux), at or under one
        of those — not one of the blocked files, and not inside a protected
        directory such as .git or the harness's configuration.
        """
        key = norm_key(resolved)
        inside_root = resolved == self.root or self.root in resolved.parents
        if not inside_root and not any(at_or_under(key, directory) for directory in self.allowed_dirs):
            return "outside the project directory"
        if key in self.blocked:
            return "a protected file"
        # The .git rule reads the path's components relative to the root, so it
        # only applies to paths under it; a path under an allowed directory has
        # no such spelling, and its own components go unchecked by design —
        # the root-relative reading is the rule, not an absolute component scan.
        if inside_root and any(
            part.lower() in self.protected_parts for part in resolved.relative_to(self.root).parts
        ):
            return "inside a protected directory (git config and hooks are a command-execution vector)"
        if any(at_or_under(key, directory) for directory in self.protected_dirs):
            return "inside a protected directory (the harness's configuration or scratch state)"
        return None

    def resolve(self, rel_path: str) -> Path:
        if not isinstance(rel_path, str) or not rel_path.strip():
            raise ToolError("path must be a non-empty string")
        if "\x00" in rel_path:
            raise ToolError("path contains a null byte")
        # resolve() follows symlinks and collapses "..", so the containment
        # check below sees where the path really points.
        target = (self.root / rel_path).resolve()
        reason = self._denial(target)
        if reason:
            raise ToolError(f"access denied: '{rel_path}' is {reason}")
        # Containment (or an allowed directory) has settled, so the path is
        # somewhere this Workspace may touch. On Windows a reserved device name
        # or an alternate-data-stream colon would make an approved write go
        # somewhere the diff did not show; the check reads the path relative to
        # the root when it is under one, and by its full components otherwise
        # (an allowed directory outside the root has no root-relative spelling).
        if os.name == "nt":
            inside_root = target == self.root or self.root in target.parents
            parts = target.relative_to(self.root).parts if inside_root else target.parts
            problem = windows_name_error(parts)
            if problem:
                raise ToolError(f"access denied: {problem}")
        return target

    def display(self, path: Path) -> str:
        # Paths under an allowed directory outside the root have no relative
        # spelling under the root, so they fall back to os.path.relpath, which
        # crosses drives' worth of distance as '../..' chains (e.g. ../tmp/x).
        try:
            return str(path.relative_to(self.root)) or "."
        except ValueError:
            return os.path.relpath(path, self.root)

    def scrub_paths(self, text: str) -> str:
        """Rewrite every absolute path in error text relative to the workspace.

        Raw OSError messages carry the resolved absolute path the filesystem
        call was given, and agent.py puts that text into the failed tool result
        — so without this the model would learn the developer's home directory,
        project location, and machine layout from every missing-file or
        permission error. Instead of redacting, which would leave the model no
        way to fix the input, each absolute path becomes its workspace-relative
        spelling: the root's own path turns into '.' (or './' plus the rest
        when it names something inside), and any other absolute path, which
        containment makes unreachable in normal operation, is rewritten with
        os.path.relpath as a '../…' path relative to this root too — with a
        console note, because a path from outside the workspace reaching the
        model deserves a look. The model keeps enough of every path to correct
        the input that caused the error; only the absolute spelling goes.

        ToolError messages need none of this: they name the path as the model
        asked for it, which is already relative, and pass through untouched.
        """
        rooted = str(self.root)
        # (?![\w.\-]) after the root keeps the rewrite off longer names that
        # merely start with the root's path — a workspace 'proj' sitting next
        # to a sibling 'proj.backup' must not become '.backup'; such a sibling
        # is genuinely outside the workspace, so the fallback below rewrites
        # it as a '../…' path instead. The captured trailing separator tells
        # a child from the bare root ('.' vs './' + the rest).
        spellings = [(rooted, os.sep)]
        if os.altsep and os.altsep != os.sep:
            spellings.append((rooted.replace(os.sep, os.altsep), os.altsep))
        for spelling, sep in spellings:
            text = re.sub(
                "(?:" + re.escape(spelling) + r")(?![\w.\-])(" + re.escape(sep) + r")?",
                lambda match: "./" if match.group(1) else ".",
                text,
            )
        named_outside = False

        def to_relative(match: re.Match[str]) -> str:
            nonlocal named_outside
            named_outside = True
            token = match.group()
            try:
                return os.path.relpath(token, rooted)
            except ValueError:
                # os.path.relpath refuses a path on a Windows drive other than
                # the root's: no relative spelling exists, so the token stays
                # and the console note below reports it.
                return token

        text = _ABS_PATH_RE.sub(to_relative, text)
        if named_outside:
            print(style.warning(
                "  [this error text named a path outside the workspace; it was rewritten relative to the root]"
            ))
        return text

    def list_directory(self, path: str) -> str:
        target = self.resolve(path)
        if not target.is_dir():
            raise ToolError(f"not a directory: {path}")
        # What the access rule refuses is not shown either, so the protected
        # directories (.git, the harness's config/) and the blocked files stay
        # completely invisible rather than merely untouchable; each entry is
        # resolved first, so a symlink refused by name is hidden the same way.
        entries = sorted(
            (e for e in target.iterdir() if self._denial(e.resolve()) is None),
            key=lambda p: (not p.is_dir(), p.name),
        )
        lines = [e.name + ("/" if e.is_dir() else "") for e in entries[:MAX_LIST_ENTRIES]]
        if len(entries) > MAX_LIST_ENTRIES:
            lines.append(f"... ({len(entries) - MAX_LIST_ENTRIES} more entries not shown)")
        return "\n".join(lines) if lines else "(empty directory)"

    def decode(self, data: bytes) -> tuple[str, str]:
        """Decode file bytes, returning (text, encoding).

        Valid UTF-8 is unambiguous, so it is tried first. Anything else is
        treated as the fallback encoding, with latin-1 as a last resort
        because it accepts every byte (cp1252 leaves five bytes undefined).
        """
        utf8 = "utf-8-sig" if data.startswith(codecs.BOM_UTF8) else "utf-8"
        for encoding in (utf8, self.fallback_encoding, "latin-1"):
            try:
                return data.decode(encoding), encoding
            except UnicodeDecodeError:
                continue
        raise ToolError("could not decode file")

    def read_file(self, path: str, offset: int = 0, limit: int = 0) -> str | list:
        """Read a text file, optionally as a page of its lines.

        offset is the 1-based number of the first line to return and limit the
        maximum number of lines; both default to 0 (no window). A read never
        returns more than MAX_READ_BYTES of text: larger files (or pages) are
        cut at a line boundary where possible, followed by a note naming the
        line range shown and the offset to continue from, so files of any size
        can be read in slices — except one larger than MAX_FILE_BYTES, which is
        refused rather than loaded whole. Line numbers here match search
        results. Every read records the file's encoding and line endings, so a
        paged read also counts as the read required before editing or
        overwriting.
        """
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            raise ToolError("offset must be a non-negative integer (1-based first line to read)")
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
            raise ToolError("limit must be a non-negative integer (maximum number of lines)")
        target = self.resolve(path)
        if not target.is_file():
            raise ToolError(f"not a file: {path}")
        # No file larger than MAX_FILE_BYTES is ever loaded whole: the page and
        # byte caps below bound what is returned, not what is read, so a giant
        # file in the workspace needs this guard to bound memory.
        size = target.stat().st_size
        if size > MAX_FILE_BYTES:
            raise ToolError(
                f"{path} is {size:,} bytes, over the {MAX_FILE_BYTES:,}-byte cap on reading a "
                "file whole; this file is too large to read"
            )
        data = target.read_bytes()
        # The fallback encodings accept any bytes, so binary files must be
        # caught here rather than by a decode error.
        if b"\x00" in data:
            raise ToolError(f"{path} appears to be a binary file and cannot be read")
        if not offset and not limit and len(data) <= MAX_READ_BYTES:
            return self._read_whole(target, path, data)
        return self._read_window(target, path, data, offset, limit)

    def _read_whole(self, target: Path, path: str, data: bytes) -> str | list:
        """Small read within the one-call cap: the decoded text, byte for byte."""
        text, encoding = self.decode(data)
        newline = "\r\n" if "\r\n" in text else "\n"
        self.formats[target] = (encoding, newline)
        text = text.replace("\r\n", "\n") or "(empty file)"
        if encoding in ("utf-8", "utf-8-sig"):
            return text
        note = (
            f"[Note: this file is encoded as {encoding}, not UTF-8. It will be saved back as "
            f"{encoding}, so only use characters that {encoding} can represent.]"
        )
        return [{"type": "text", "text": note}, {"type": "text", "text": text}]

    def _read_window(self, target: Path, path: str, data: bytes, offset: int, limit: int) -> str | list:
        """Line-windowed read for large files and explicit offset/limit reads.

        Lines are reported without their trailing newlines. The page is capped
        at MAX_READ_BYTES bytes: cut at the last line boundary that fits, or,
        when even one line is longer than that, mid-line (with a note saying
        to use search inside such lines). Notes carry the line range shown;
        line numbers here match search results.
        """
        text, encoding = self.decode(data)
        newline = "\r\n" if "\r\n" in text else "\n"
        self.formats[target] = (encoding, newline)
        notes = []
        if encoding not in ("utf-8", "utf-8-sig"):
            notes.append(
                f"[Note: this file is encoded as {encoding}, not UTF-8. It will be saved back as "
                f"{encoding}, so only use characters that {encoding} can represent.]"
            )
        rows = split_file_lines(text)
        if offset > len(rows):
            raise ToolError(
                f"offset {offset} is past the end of the file, which has {len(rows)} lines "
                "(offset is 1-based, so use 1 for the first line)"
            )
        first = offset or 1  # 1-based number of the first line shown
        chosen = rows[first - 1 :]
        if limit:
            chosen = chosen[:limit]
        page = "\n".join(chosen)
        if self.redactor:
            # Redact before the cap cut below: when one line is longer than the
            # cap the cut is mid-line, and a configured string straddling that
            # cut would otherwise leak its visible fragment (a cut "<reda"
            # reveals nothing). Line numbers stay exact because the marker
            # contains no newline.
            page = self.redactor.redact(page)
        encoded = page.encode(encoding)
        cut = len(encoded) > MAX_READ_BYTES
        if cut:
            head = encoded[:MAX_READ_BYTES]
            end = head.rfind(b"\n")
            if end != -1:
                head = head[:end]
            page = head.decode(encoding, errors="ignore")
        shown_to = first + page.count("\n")
        if cut:
            if end == -1:
                notes.append(
                    f"[Note: line {shown_to} is longer than the {MAX_READ_BYTES:,}-byte page cap, so "
                    "only its first part is shown (use search to find text inside very long lines)"
                )
            else:
                notes.append(f"[Note: the page was cut at {MAX_READ_BYTES:,} bytes]")
        if shown_to < len(rows):
            notes.append(
                f"[Note: showing lines {first}-{shown_to} of {len(rows)} of {path}; continue with "
                f"read_file('{path}', offset={shown_to + 1}" + (f", limit={limit}" if limit else "") + ")]"
            )
        if notes:
            blocks = [{"type": "text", "text": note} for note in notes]
            blocks.append({"type": "text", "text": page or "(no text on these lines)"})
            return blocks
        return page or "(empty file)"

    def read_image(self, path: str) -> list:
        """Read an image file from the sandbox and return it as image blocks.

        The image counterpart of read_file, offered only when the session's
        endpoint carries images (loom.py gates the tool on the client's
        supports_images): the result is a text note plus one image block, so
        the model sees the actual picture — a screenshot a command produced, a
        fixture, a rendered output — instead of nothing (read_file refuses
        every image as binary). The sandbox rules are read_file's own: the
        path resolves through the same containment, blocked-file and protected-
        directory checks, symlinks are followed before the check like every
        other path, and a file over MAX_IMAGE_BYTES or without an accepted
        image header is refused with the reason.
        """
        target = self.resolve(path)
        if not target.is_file():
            raise ToolError(f"not a file: {path}")
        size = target.stat().st_size
        if size > MAX_IMAGE_BYTES:
            raise ToolError(
                f"{path} is {size:,} bytes, over the {MAX_IMAGE_BYTES:,}-byte cap on images; "
                "shrink or downsample it first"
            )
        data = target.read_bytes()
        media_type = sniff_image_type(data)
        if media_type is None:
            raise ToolError(f"{path} is not a PNG, JPEG, GIF or WebP image (read_file cannot read it either)")
        return [
            {"type": "text", "text": f"Image '{self.display(target)}' ({media_type}, {size:,} bytes)."},
            image_block(data, media_type),
        ]

    def _walkable(self, entry: Path) -> bool:
        """Whether search may read one entry from its directory walk.

        Symlinks are never followed, so a link pointing outside the workspace
        cannot be read through the walk (resolve() already refuses the same
        link when it is named directly), and every entry is re-checked with the
        same rule as resolve() — containment or an allowed directory, blocked
        files, protected directories — since the walk finds paths itself rather
        than being handed them. The protected-parts filter repeats _denial's
        check on purpose: belt and braces for the one directory whose contents
        must never be searched. It reads the entry's components relative to the
        root where one exists, so a walk rooted in an allowed directory outside
        the root keeps the rule without an absolute component scan. Refused
        entries are skipped silently; binary, unreadable and oversized files are
        the only ones a note mentions, below.
        """
        if entry.is_symlink() or not entry.is_file():
            return False
        if entry == self.root or self.root in entry.parents:
            if any(part.lower() in self.protected_parts for part in entry.relative_to(self.root).parts):
                return False
        return self._denial(entry.resolve()) is None

    def search(self, pattern: str, path: str = ".", ignore_case: bool = False, max_results: int = 50) -> str:
        """Regex-search file contents without reading files into the conversation.

        Scans files under path (default: the whole project; a single-file path
        searches just that file) in sorted order — the walk stops collecting
        entries at MAX_SEARCH_FILES, so an enormous tree is never materialised —
        skips binary files (by a null-byte sniff), files larger than
        MAX_FILE_BYTES (with a note), and symlinks (a link is never followed,
        so nothing outside the workspace can be read through the walk), and
        reports every matching line as 'relpath:line: first 200 characters'
        with 1-based line numbers. With redaction configured, each line is
        redacted before it is matched, so a pattern can never confirm the
        content of a configured string (at most it matches the marker, which
        the reported line shows anyway). Stops at max_results (at most 500),
        or after MAX_SEARCH_FILES files or MAX_SEARCH_BYTES bytes, each with a
        closing note so the caller can narrow the search.
        Reading this way does not count as the read_file required before
        editing a file.
        """
        if not isinstance(pattern, str) or not pattern:
            raise ToolError("pattern must be a non-empty string")
        if not isinstance(ignore_case, bool):
            raise ToolError("ignore_case must be boolean")
        if not isinstance(max_results, int) or isinstance(max_results, bool) or max_results < 1:
            raise ToolError("max_results must be a positive integer")
        result_cap = min(max_results, MAX_SEARCH_RESULT_CAP)
        try:
            regex = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
        except re.error as e:
            raise ToolError(f"invalid pattern: {e}")
        target = self.resolve(path)
        walk_capped = False
        if target.is_file():
            files = [target]
        elif target.is_dir():
            # Every walked entry passes _walkable: the same rule resolve()
            # applies (containment, blocked files, .git), plus never following
            # symlinks — on Python up to 3.12 the walk may enumerate under a
            # directory symlink, but every entry is re-checked against that
            # rule, so nothing outside is ever read through it. Binary files
            # are skipped by content below. The walk stops collecting at
            # MAX_SEARCH_FILES, so a huge tree is never materialised as one
            # list; those collected are sorted, and the closing note below
            # says when the walk stopped early.
            files = []
            for entry in target.rglob("*"):
                if self._walkable(entry):
                    files.append(entry)
                    if len(files) >= MAX_SEARCH_FILES:
                        walk_capped = True
                        break
            files.sort()
        else:
            raise ToolError(f"not a file or directory: {path}")
        matches: list[str] = []
        notes: list[str] = []
        skipped = 0
        oversized = 0
        scanned_files = 0
        scanned_bytes = 0
        for file in files:
            if len(matches) >= result_cap:
                break
            if scanned_files >= MAX_SEARCH_FILES or scanned_bytes >= MAX_SEARCH_BYTES:
                notes.append(
                    f"(search stopped after {scanned_files} files and {scanned_bytes:,} bytes; "
                    "narrow the path to search the rest)"
                )
                break
            try:
                # stat first, so a file larger than what search will ever read
                # (a single one can exhaust the whole byte budget) is skipped
                # rather than loaded whole.
                if file.stat().st_size > MAX_FILE_BYTES:
                    oversized += 1
                    continue
                data = file.read_bytes()
            except OSError:
                skipped += 1
                continue
            if b"\x00" in data[:8192]:
                skipped += 1
                continue
            scanned_files += 1
            scanned_bytes += len(data)
            text, _encoding = self.decode(data)
            # display() falls back to a relpath spelling for allowed directories
            # outside the root, so the walk can report hits under e.g. /tmp too.
            relative = self.display(file).replace(os.sep, "/")
            for line_no, line in enumerate(split_file_lines(text), 1):
                if self.redactor:
                    # Redact BEFORE the match, not only before the cap cut
                    # below. Matching the raw line would hand the model a
                    # probe: a pattern like 'sk-abc' would report whether some
                    # file holds a secret beginning exactly that way, one
                    # character at a time, through nothing but match-or-not.
                    # On the redacted line such a pattern cannot match, and
                    # the most a match can ever reveal is the marker, which a
                    # reported line shows anyway. The cap cut below is safe on
                    # the redacted line too: a configured string straddling it
                    # would otherwise leak its visible fragment (a cut "<reda"
                    # reveals nothing).
                    line = self.redactor.redact(line)
                if regex.search(line):
                    cut = line[:MAX_MATCH_CHARS] + ("..." if len(line) > MAX_MATCH_CHARS else "")
                    matches.append(f"{relative}:{line_no}: {cut}")
                    if len(matches) >= result_cap:
                        break
        if len(matches) >= result_cap:
            notes.append(
                f"(stopped at the {result_cap}-match cap; more matches may exist, so narrow "
                "the pattern or the path)"
            )
        if skipped:
            notes.append(f"(skipped {skipped} binary or unreadable file{'s' if skipped != 1 else ''})")
        if oversized:
            notes.append(
                f"(skipped {oversized} file{'s' if oversized != 1 else ''} larger than the "
                f"{MAX_FILE_BYTES:,}-byte read cap)"
            )
        if walk_capped:
            notes.append(
                f"(the walk stopped at {MAX_SEARCH_FILES} files before the whole path was "
                "listed; narrow the path to search the rest)"
            )
        lines = matches if matches else ["(no matches)"]
        return "\n".join(lines + notes)

    def run_command(self, command: str, timeout_seconds: int = 0) -> str:
        """Run one shell command through the injected runner, when there is one.

        The one tool here that is not confined by this class's path checks:
        delegation is unconditional once a runner was passed in (loom.py only
        does that when command execution is enabled), so the gate is
        self.commands being None — a call without one is refused with the note
        naming the flags that would have enabled it. The approver still
        belongs to this Workspace and is handed to the runner per run, so
        command approval and write approval stay the same one control however
        their prompts differ.
        """
        if self.commands is None:
            raise ToolError(
                "command execution is not enabled in this session: start the harness with "
                "--allow-commands (or --agentic, which implies it)"
            )
        return self.commands.run(command, timeout_seconds, self.approver)

    def screenshot(self, window: str | None = None, wait_seconds: int = 0) -> str:
        """Capture the screen through the injected runner, when there is one.

        The one tool here that is not confined by this class's path checks, in
        the same shape as run_command: delegation is unconditional once a runner
        was passed in (loom.py only does that when screen capture is enabled
        AND a platform backend exists), so the gate is self.screen being None —
        a call without one is refused with the note naming the flags that would
        have enabled it. The approver still belongs to this Workspace and is
        handed to the runner per run, so capture approval stays the same one
        control as write and command approval.
        """
        if self.screen is None:
            raise ToolError(
                "screen capture is not enabled in this session: start the harness with "
                "--allow-screenshot (or --agentic, which implies it)"
            )
        return self.screen.run(window, wait_seconds, self.approver)

    def write_file(self, path: str, content: str) -> str:
        """Create a file, or overwrite one with the complete new contents.
        An existing file must have been read first."""
        if not isinstance(content, str):
            raise ToolError("content must be a string")
        if "\x00" in content:
            raise ToolError("content contains a null byte; only text files can be written")
        target = self.resolve(path)
        if target == self.root or target.is_dir():
            raise ToolError(f"path is a directory: {path}")
        new_text = content.replace("\r\n", "\n")
        if target.exists():
            if target not in self.formats:
                raise ToolError(f"read {path} before overwriting it, so its encoding and line endings are kept")
            encoding, newline = self.formats[target]
            old_text = self._current_text(target, path)
            if old_text == new_text:
                raise ToolError("nothing to change: the file on disk already has exactly this content")
            return self._finish_write(target, path, old_text, new_text, encoding, newline, "overwrite", "updated")
        return self._finish_write(target, path, "", new_text, "utf-8", "\n", "create", "created")

    def edit_file(self, path: str, old_text: str, new_text: str) -> str:
        """Replace one exact snippet in an existing file with new text.

        Only the snippet travels in the tool call, so an edit costs a fraction
        of the output tokens that rewriting the whole file with write_file
        would. old_text must appear exactly once, or the edit is refused as
        ambiguous; new_text may be empty, deleting the snippet. The file must
        have been read first, and is written back in its original encoding and
        line endings.
        """
        if not isinstance(old_text, str) or not isinstance(new_text, str):
            raise ToolError("old_text and new_text must be strings")
        if not old_text:
            raise ToolError(
                "old_text is empty: edit_file replaces an existing snippet. Use write_file to "
                "create or replace a file, or append_file to add to its end"
            )
        if "\x00" in old_text or "\x00" in new_text:
            raise ToolError("edit text contains a null byte; only text files can be edited")
        target = self.resolve(path)
        if target == self.root or target.is_dir():
            raise ToolError(f"path is a directory: {path}")
        if not target.exists():
            raise ToolError(f"{path} does not exist; use write_file to create it")
        if target not in self.formats:
            raise ToolError(f"read {path} before editing it, so its encoding and line endings are kept")
        encoding, newline = self.formats[target]
        current = self._current_text(target, path)
        old_text = old_text.replace("\r\n", "\n")
        new_text = new_text.replace("\r\n", "\n")
        count = current.count(old_text)
        if count == 0:
            raise ToolError(
                f"old_text does not appear in {path}; copy it exactly from a fresh read_file "
                "of the file, including its indentation"
            )
        if count > 1:
            raise ToolError(
                f"old_text appears {count} times in {path}; include more of the surrounding "
                "lines so it appears exactly once"
            )
        if old_text == new_text:
            raise ToolError("nothing to change: old_text and new_text are identical")
        result = current.replace(old_text, new_text, 1)
        return self._finish_write(target, path, current, result, encoding, newline, "edit", "edited")

    def append_file(self, path: str, content: str) -> str:
        """Add text at the end of a file, creating the file if it does not exist.

        Appending to an existing file requires reading it first, and it keeps
        its encoding and line endings; if it does not end with a newline, one
        is inserted first so the appended text never joins its last line. A
        long file can be built in chunks across several calls, each fitting in
        one model response.
        """
        if not isinstance(content, str):
            raise ToolError("content must be a string")
        if "\x00" in content:
            raise ToolError("content contains a null byte; only text files can be written")
        target = self.resolve(path)
        if target == self.root or target.is_dir():
            raise ToolError(f"path is a directory: {path}")
        content = content.replace("\r\n", "\n")
        if target.exists():
            if target not in self.formats:
                raise ToolError(f"read {path} before appending to it, so its encoding and line endings are kept")
            encoding, newline = self.formats[target]
            current = self._current_text(target, path)
            if current and not current.endswith("\n"):
                content = "\n" + content
            if not content:
                raise ToolError("nothing to change: the content to append is empty")
            return self._finish_write(target, path, current, current + content, encoding, newline, "append to", "appended to")
        return self._finish_write(target, path, "", content, "utf-8", "\n", "create", "created")

    def _current_text(self, target: Path, path: str) -> str:
        """The file's text on disk right now, normalised to '\\n' line endings.

        Decoded with the encoding recorded when it was last read; if it changed
        on disk since and no longer decodes that way, falls back to the usual
        detection. The diff shown for confirmation always compares against
        what is on disk, including any edits made since the model read the file.
        """
        size = target.stat().st_size
        if size > MAX_FILE_BYTES:
            raise ToolError(
                f"{path} has grown to {size:,} bytes, over the {MAX_FILE_BYTES:,}-byte read cap, "
                "so it is too large to read whole and cannot be edited in place"
            )
        current = target.read_bytes()
        if b"\x00" in current:
            raise ToolError(f"{path} now looks like a binary file on disk; read it again before writing")
        try:
            text = current.decode(self.formats[target][0])
        except UnicodeDecodeError:
            text = self.decode(current)[0]
        return text.replace("\r\n", "\n")

    def exec_risk(self, target: Path) -> str | None:
        """The confirmation warning for a write target that may be executed by
        the user later, or None for an ordinary file.

        Matches by filename (Makefile, conftest.py, pyproject.toml, ...) or by
        any parent directory component (__pycache__, venv, .venv, node_modules),
        case-insensitively. The list is deliberately tiny: a tripwire to make
        the one human control — reading the diff — harder to sleep through, not
        an inventory of every file a build could run. The components are read
        relative to the root where one exists; an allowed directory outside the
        root has no such spelling, so its full components are used instead.
        """
        inside_root = target == self.root or self.root in target.parents
        source = target.relative_to(self.root) if inside_root else target
        parts = [part.lower() for part in source.parts]
        if (parts and parts[-1] in self.exec_risk_names) or any(
            part in self.exec_risk_parts for part in parts[:-1]
        ):
            return "note: this file may be executed when you run builds or tests — review the diff carefully"
        return None

    def _finish_write(
        self,
        target: Path,
        path: str,
        old_text: str,
        new_text: str,
        encoding: str,
        newline: str,
        action: str,
        verb: str,
    ) -> str:
        """Shared tail of the three write tools: size check, coloured diff,
        approval, then the write.

        old_text and new_text are already normalised to '\n'; new_text is
        saved back in the file's newline style and encoding. action names the
        change in the confirmation question ('Model wants to edit ...') and
        verb in the success line ('✓ edited ...').
        """
        text = new_text.replace("\n", newline)
        try:
            data = text.encode(encoding)
        except UnicodeEncodeError as e:
            bad = e.object[e.start]
            raise ToolError(
                f"{path} is encoded as {encoding}, which cannot represent {bad!r} (U+{ord(bad):04X}). "
                f"Rewrite the content without that character."
            )
        if len(data) > MAX_WRITE_BYTES:
            raise ToolError(f"content is too large ({len(data)} bytes, limit {MAX_WRITE_BYTES})")
        diff_lines, additions, removals = render_diff(old_text, new_text)
        if additions or removals:
            changes = f"+{additions}" + (f" -{removals}" if removals else "") + " lines"
        else:
            changes = "no line changes"
        details = f"{changes}, {len(data)} bytes, {encoding}" + (", CRLF" if newline == "\r\n" else "")
        if not self.approver(
            f"Model wants to {action} {self.display(target)} ({details}).", diff_lines, self.exec_risk(target)
        ):
            raise ToolError("the user declined this write")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        self.formats[target] = (encoding, newline)
        print(f"  {style.success('✓')} {verb} {style.sanitize(self.display(target))} ({details})")
        return f"wrote {len(data)} bytes to {self.display(target)}, relative to the project root ({encoding})"
"""Shell command execution: the one autoloom capability loom deliberately lacks.

loom's rule is that the model never runs anything: no module called os.system /
exec / eval, and the lone subprocess in the codebase was the /paste editor
launcher, started by the harness alone. autoloom breaks that rule on purpose —
to test its own work and iterate, the model needs to run commands — and it
keeps the break in this one module, so the subprocess-using code stays findable
here and everything else stays loom's.

This runner is honest about what it is not: a sandbox. A shell command can read,
write and execute anything the user account can reach, and the shell's own
escapes (variables, command substitution, base64) can evade any textual filter.
What it adds is a set of guardrails for the common path — a bounded, stateless,
approved ask on every run — while the real isolation is left to the machine the
harness runs on, which in autoloom's target deployment is a VM with limited
networking:

  - runs are stateless: each call starts a fresh shell with its working
    directory pinned to the workspace root, and neither a directory change nor
    an exported variable survives a call, so runs compose by chaining (&&, ;)
    rather than by remembered state;
  - every run goes through the same approver every write goes through — the
    command text and its timeout replace the diff, and the prompt asks "Run
    this command?"; in agentic mode runs are auto-approved, exactly like
    writes there;
  - a best-effort pre-filter refuses commands whose text names the paths the
    file tools keep out of reach (.git, the harness's config/ and paste
    buffer), so the obvious secret-reading and hook-planting one-liners are
    refused even though a determined spelling can get through;
  - a git guard keeps main where it is: pushes whose target is main (and the
    all-branches push forms) are refused, and any git command that would move
    main's own history — a commit, merge, reset or deletion made while on
    main — is refused with the reminder to branch first, so an unattended run
    builds its work on branches it owns; read-only git and branch-local work
    run normally, and the model learns the rule from its agentic prompt;
  - stdin is closed, so nothing waits for input; a wall-clock timeout kills
    the shell after the limit; and the captured output is capped before it is
    shown to the model, so one chatty build cannot flood the conversation.
"""

import os
import re
import subprocess
import time
from pathlib import Path

from core.workspace import Approver, ToolError

# The tool's time limits. A run without a timeout_seconds gets the default;
# nothing may ask for more than the cap, and a shell that runs past either is
# killed and its partial output returned.
DEFAULT_TIMEOUT_SECONDS = 120
MAX_TIMEOUT_SECONDS = 600

# One command line is capped so a runaway model cannot paste a whole script
# into one call; a script that size belongs in a file, written with write_file
# and then run.
MAX_COMMAND_CHARS = 4_000

# Captured output is capped twice — lines, then bytes — so one result is
# bounded even when a few lines are enormous. When trimmed, the head and the
# tail are kept and a note says what was dropped.
MAX_OUTPUT_LINES = 400
MAX_OUTPUT_BYTES = 32_000

# Path fragments a command may not name: .git (hooks and config are the
# command-execution vector the file tools already refuse), the harness's
# configuration directory (its files hold API keys), and the paste buffer.
# Written with forward slashes and matched case-insensitively after every
# backslash has been folded to one, so Windows spellings are caught too.
DENIED_TOKENS = (".git", "config/", ".loom-temp/")

# The branch names the git guard keeps from moving: main by default, plus the
# other common default, overridable by loom.py's --main-branch for a repo
# whose integration branch is named otherwise (develop, trunk, ...).
MAIN_BRANCHES = ("main", "master")

# The git global options whose arguments the invocation parser must understand:
# each consumes the token that follows it, so the subcommand is found past one.
GIT_VALUE_FLAGS = ("-C", "-c", "--git-dir", "--work-tree", "--namespace", "--super-prefix")

# The git subcommands that move main's own history when the session is on it
# (the guard refuses them there). branch and tag are handled by their own
# text rules instead, because creating a branch from main is exactly the
# workflow the guard exists to enable.
MUTATING_GIT_SUBCOMMANDS = ("commit", "merge", "rebase", "cherry-pick", "revert", "reset", "pull", "push")

# One command line is split into shell segments at the chain operators, to tell
# one git invocation from another. Quoted strings are not respected — a git
# word inside a string argument is treated as an invocation too, which is the
# over-refusing direction for a best-effort filter to err in.
_CHAIN_SPLIT = re.compile(r"&&|\|\||[;&|]")


def _shell_argv(command: str) -> list[str]:
    """The fixed shell and the unparsed command as its one argument.

    /bin/sh on POSIX, cmd on Windows: the model's command line is handed over
    whole, never parsed by this harness. On Windows, /d skips cmd's AutoRun
    registry scripts — anything in them would run on every command otherwise.
    """
    return ["cmd", "/d", "/c", command] if os.name == "nt" else ["/bin/sh", "-c", command]


def _seconds_label(seconds: float) -> str:
    """The duration a result names, in one fixed form: '1.4s'."""
    return f"{seconds:.1f}s"


def _chain_segments(command: str) -> list[list[str]]:
    """The command's shell segments, whitespace-split into token lists.

    A rough split — enough to tell one git invocation from the next without
    parsing a shell: `cd sub && git push` yields two segments, a command
    naming git mid-segment is its own segment (and treated as an invocation,
    the safe direction), and anything the real shell would read differently
    is the denial filter's and the machine's business, not the guard's.
    """
    return [part.split() for part in _CHAIN_SPLIT.split(command)]


def _git_invocation(tokens: list[str]) -> tuple[str, list[str]]:
    """One git invocation's subcommand and its arguments.

    The subcommand is the first token that is neither a flag nor a git global
    option's value: `git -C dir -c key=value log --oneline` is ("log",
    ["--oneline"]). A segment of flags with no subcommand returns ("", []).
    """
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in GIT_VALUE_FLAGS:
            index += 2  # the option's value travels with it
            continue
        if token.startswith("-"):
            index += 1  # a flag, any value embedded (--git-dir=x) or absent (--no-pager)
            continue
        return token, tokens[index + 1 :]
    return "", []


def trim_output(text: str) -> str:
    """Cap captured output for one result, keeping the head and the tail.

    Lines are cut first (a log of short lines reads badly as a byte blob), then
    bytes, so a single enormous line is bounded too. Both cuts append one note
    saying what was dropped; the note itself is outside the caps, which is why
    the byte cut keeps head and tail with the note between them.
    """
    lines = text.split("\n")
    if len(lines) > MAX_OUTPUT_LINES:
        half = MAX_OUTPUT_LINES // 2
        body = "\n".join(lines[:half] + lines[-half:])
        body += f"\n(output cut: showing the first {half} and last {half} of {len(lines)} lines)"
    else:
        body = text
    encoded = body.encode("utf-8", errors="replace")
    if len(encoded) > MAX_OUTPUT_BYTES:
        half = MAX_OUTPUT_BYTES // 2
        head = encoded[:half].decode("utf-8", errors="ignore")
        tail = encoded[-half:].decode("utf-8", errors="ignore")
        body = (
            f"{head}\n(output cut at the {MAX_OUTPUT_BYTES:,}-byte cap; the head and the "
            f"tail are shown)\n{tail}"
        )
    return body


class CommandRunner:
    """Runs the model's shell commands inside one workspace root, with approval.

    The one execution channel: every subprocess but the /paste editor launcher
    starts here (see the module docstring for what this is, and is not). A
    runner is only constructed by loom.py when command execution is enabled
    (--allow-commands, or --agentic, which implies it); the Workspace holds it
    and hands it the approver per run.
    """

    def __init__(self, root: Path, main_branches: tuple[str, ...] = MAIN_BRANCHES):
        # Only the working directory is pinned. There is no chroot, no path
        # firewall, no filtered environment: anything more would promise a
        # containment the shell escapes, and the machine provides the real one.
        self.root = root.resolve()
        # The branch names the git guard protects, case-insensitively (loom's
        # --main-branch widens or replaces the default pair).
        self.main_branches = frozenset(name.casefold() for name in main_branches)

    def run(self, command: str, timeout_seconds: int, approver: Approver) -> str:
        """Validate, deny-check, approve, then run one command and report.

        The result names the exit status and duration, then the combined
        stdout+stderr (captured together, so the model reads one chronological
        log). Neither a timeout nor a non-zero exit status is raised as an
        error: a killed run returns its partial output, and a failing test run
        is information for the model to iterate on, not a failed tool call.
        """
        if not isinstance(command, str) or not command.strip():
            raise ToolError("command must be a non-empty string")
        if len(command) > MAX_COMMAND_CHARS:
            raise ToolError(
                f"command is too long ({len(command):,} characters; put longer scripts "
                f"in a file and run it, limit {MAX_COMMAND_CHARS:,})"
            )
        if "\x00" in command:
            raise ToolError("command contains a null byte")
        seconds = self._timeout(timeout_seconds)
        denial = self._denial(command)
        if denial:
            raise ToolError(
                f"command refused: it names '{denial}', which stays out of the file tools' "
                "reach too (.git, the harness's config/ directory, the paste buffer); this "
                "filter is best effort, not a sandbox"
            )
        # The git guard: a command that would move, publish or delete main is
        # refused here — before approval, so a refused run is never shown to
        # the user, and before a shell, so nothing of it executes.
        refusal = self._git_refusal(command)
        if refusal:
            raise ToolError(refusal)
        if not approver(
            f"Model wants to run a shell command ({seconds}s timeout): {command}", [], None,
            ask="Run this command? [Y/n] ",
        ):
            raise ToolError("the user declined this command")
        started = time.monotonic()
        try:
            completed = subprocess.run(
                _shell_argv(command),
                cwd=str(self.root),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                errors="replace",
                timeout=seconds,
            )
        except subprocess.TimeoutExpired as e:
            took = time.monotonic() - started
            partial = e.stdout
            if isinstance(partial, bytes):
                partial = partial.decode("utf-8", errors="replace")
            body = trim_output((partial or "").rstrip("\n"))
            body = body if body.strip() else "(no output before the timeout)"
            return f"killed after the {seconds}s timeout ({_seconds_label(took)}; partial output below)\n{body}"
        except OSError as e:
            # A missing shell (or any failure to start one) is a harness-level
            # problem, not model input that could be corrected — a failed
            # result either way, so the turn continues.
            raise ToolError(f"could not start a shell for this command: {e}")
        body = trim_output((completed.stdout or "").rstrip("\n"))
        took = time.monotonic() - started
        return f"exit status {completed.returncode} ({_seconds_label(took)})\n" + (
            body if body.strip() else "(no output)"
        )

    def _timeout(self, timeout_seconds: int) -> int:
        """0 or absent becomes the default; anything else must be a plain int
        within the cap, so a bool or a float the API schema did not ask for is
        refused rather than coerced (bool is an int subclass)."""
        if timeout_seconds in (None, 0):
            return DEFAULT_TIMEOUT_SECONDS
        if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int) or timeout_seconds < 1:
            raise ToolError(
                "timeout_seconds must be a positive whole number of seconds; omit it for "
                f"the default ({DEFAULT_TIMEOUT_SECONDS}s)"
            )
        if timeout_seconds > MAX_TIMEOUT_SECONDS:
            raise ToolError(
                f"timeout_seconds must be at most {MAX_TIMEOUT_SECONDS}s, for a run that "
                "long set a smaller budget or run the step in stages"
            )
        return timeout_seconds

    def _denial(self, command: str) -> str | None:
        """The first denied path fragment the command's text names, or None.

        Backslashes are folded to '/' and case is folded, so Windows spellings
        of the denied paths are caught. Only the easy cases are meant to be
        caught — an escaped, split or computed spelling gets through, which is
        why the filter goes before approval (a refused command is never shown
        to the user for approval) and why it must never be relied on.
        """
        folded = command.replace("\\", "/").casefold()
        for token in DENIED_TOKENS:
            if token in folded:
                return token
        return None

    def _git_refusal(self, command: str) -> str | None:
        """Why the guard refuses this command's git work, or None.

        Segments of the command line are checked one by one, so a chained line
        is refused when any of its git invocations violates a rule. Read-only
        git reaches no check at all, and the one state query (the current
        branch, issued by the harness itself) runs only for a subcommand that
        would move refs — a chat of status and log commands costs no process.
        A refusal lands before approval, so the user is never shown a command
        the harness has already refused.

        Best effort, like everything here: git driven from python or through
        aliases, a renamed git on PATH and other escapes get through — the
        machine, not this guard, is the sandbox.
        """
        for segment in _chain_segments(command):
            if not segment or segment[0] != "git":
                continue
            subcommand, args = _git_invocation(segment[1:])
            refusal = self._subcommand_refusal(subcommand, args)
            if refusal:
                return refusal
        return None

    def _subcommand_refusal(self, subcommand: str, args: list[str]) -> str | None:
        """The rule one git subcommand hits, or None.

        branch and tag are text rules only — creating a branch from main must
        keep working, so they name main in their arguments rather than asking
        where HEAD is. push is the refspec rule, and its no-refspec forms (a
        push is "the current branch") fall to the on-main check like the rest.
        """
        if subcommand == "push":
            return self._push_refusal(args)
        if subcommand == "branch":
            return self._branch_refusal(args)
        if subcommand == "tag":
            return self._tag_refusal(args)
        if subcommand in MUTATING_GIT_SUBCOMMANDS:
            # rebase/merge/cherry-pick interrupted by their own recovery
            # options move nothing: --abort puts the branch back the way it was.
            if any(flag in ("--abort", "--continue", "--quit", "--skip") for flag in args):
                return None
            return self._on_main_refusal(subcommand)
        return None

    def _push_refusal(self, args: list[str]) -> str | None:
        """Why a git push is refused, or None.

        The push refspec grammar is [remote [refspec...]]: with refspecs, only
        their destination can name main (pushing main's history to a new
        branch is allowed — publishing history under a name is not moving
        main), and without any refspec the push names the current branch, so
        the on-main check owns it. --all/--branches/--mirror publish every
        local branch, main included, and are refused outright.
        """
        specs = [token for token in args if not token.startswith("-")]
        if any(token in ("--all", "--branches", "--mirror") for token in args):
            return (
                "git push --all/--branches/--mirror publishes every local branch, main "
                "included; main stays unpublishable — push your own branch by name "
                "(git push origin <branch>)"
            )
        if len(specs) < 2:  # a remote at most: the push is "the current branch"
            return self._on_main_refusal("push")
        for ref in specs[1:]:
            spec = ref.lstrip("+")
            src, _, dst = spec.partition(":")
            base = (dst or src).removeprefix("refs/heads/")
            if base.casefold() in self.main_branches:
                return (
                    f"git push may not publish main: refspec '{ref}' targets a main "
                    "branch; push your own branch instead (git push origin <branch>)"
                )
        return None

    def _branch_refusal(self, args: list[str]) -> str | None:
        """Why a git branch invocation is refused, or None.

        Only deletion, renaming and force moves of a main branch are refused;
        plain creation (`git branch feature`, checked out later) is the
        workflow the guard is there to enable.
        """
        if not any(
            flag in ("-d", "-D", "-m", "-M", "-f", "--delete", "--move", "--force") for flag in args
        ):
            return None
        for token in args:
            if token.startswith("-"):
                continue
            if token.removeprefix("refs/heads/").casefold() in self.main_branches:
                return "git branch may not delete, rename or force-move main — main stays where it is"
        return None

    def _tag_refusal(self, args: list[str]) -> str | None:
        """Why a git tag invocation is refused, or None: only the deletion of a
        tag named after a main branch is; other tag work is untouched."""
        if not any(flag in ("-d", "--delete") for flag in args):
            return None
        for token in args:
            if token.startswith("-"):
                continue
            if token.removeprefix("refs/tags/").casefold() in self.main_branches:
                return "git tag may not delete a tag named after main"
        return None

    def _on_main_refusal(self, subcommand: str) -> str | None:
        """The on-main rule, checked only when a command would move refs: any
        mutating git subcommand in this session's branch is refused there —
        main's own history is the harness's to leave untouched (read-only git
        and a checkout of main to look around run normally)."""
        if not self._on_main():
            return None
        return (
            f"git {subcommand} would move main: this session is on it. Create your own branch and "
            "switch to it first (git checkout -b <name>), and commit there — main stays where it is"
        )

    def _on_main(self) -> bool:
        """True when the harness's own branch query names a main branch.

        A query that fails (git missing, no repository, an unborn HEAD) reports
        not-on-main, and that is the correct answer in each case: a git command
        without a repository fails on its own, and an unborn HEAD means the
        branch it names does not exist yet — there is no main ref there to
        move, so a repository's first commit (its bootstrap) stays possible.
        A detached HEAD reports 'HEAD', which is no branch name at all.
        """
        branch = self._current_branch()
        return branch is not None and branch.casefold() in self.main_branches

    def _current_branch(self) -> str | None:
        """The repository's current branch, by a harness-issued query, or None.

        The query is the runner's own — a fixed git name, no shell, a timeout —
        so it cannot be steered by the command text it protects; this is also
        the only subprocess in the module that runs beyond the model's own.
        """
        try:
            completed = subprocess.run(
                ["git", "rev-parse", "--abbrev-ref", "HEAD"],
                cwd=str(self.root),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                errors="replace",
                timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired, ValueError):
            return None
        if completed.returncode != 0:
            return None
        return (completed.stdout or "").strip() or None

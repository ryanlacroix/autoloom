"""The tools the model may call. Anything not listed here is refused."""

from core.commands import DEFAULT_TIMEOUT_SECONDS, MAX_COMMAND_CHARS, MAX_TIMEOUT_SECONDS
from core.screen import MAX_GRID_COLS, MAX_GRID_ROWS, MAX_WAIT_SECONDS
from core.workspace import MAX_IMAGE_BYTES, ToolError, Workspace

TOOLS = [
    {
        "name": "list_directory",
        "description": "List the files and subdirectories in a directory inside the project. "
        "Directories are shown with a trailing '/'. Use '.' for the project root.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory path relative to the project root."}
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "read_file",
        "description": "Read a text file inside the project. A read never returns more than a 1 MB "
        "page of text: larger files are cut at a line boundary, with a note giving the line range "
        "shown and the offset to continue from. A file larger than 100 MB is refused rather than "
        "read whole. Use offset (1-based first line) and limit (maximum "
        "lines) to page through a large file; paging line numbers agree with search results. Line "
        "endings are shown as '\\n'. If the file is not UTF-8, the result starts with a note naming "
        "its encoding.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path relative to the project root."},
                "offset": {
                    "type": "integer",
                    "description": "1-based number of the first line to read; omit to read from the first line.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of lines to read; omit for no line limit (the byte cap still applies).",
                },
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search",
        "description": "Search file contents in the project with a regular expression, without reading "
        "whole files; each result is 'path:line: text' for a matching line. Binary, oversized "
        "(over 100 MB) and symlinked "
        "files are skipped in directory searches, protected paths such as .git are never searched, "
        "and results are capped: when the cap is reached, narrow the pattern or the path. This does "
        "not count as the read_file needed before editing a file. Prefer simple, literal search terms: "
        "one word or short phrase per call, scoped to a specific file or directory, with a modest max_results. "
        "Do not use long alternation patterns (e.g. a|b|c), escaped brackets, or heavy regex metacharacters - broad/complex "
        "patterns can be misflagged by endpoint-security software on Windows (e.g. Defender) and cause the call to fail. "
        "If you need several terms, issue separate narrow searches instead of one broad one.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Python regular expression matched against each line of each file.",
                },
                "path": {
                    "type": "string",
                    "description": "Directory or single file to search, relative to the project root. "
                    "Default: the whole project (except .git/).",
                },
                "ignore_case": {
                    "type": "boolean",
                    "description": "True for case-insensitive matching. Default: false.",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of matching lines to return, at most 500. Default: 50.",
                },
            },
            "required": ["pattern"],
            "additionalProperties": False,
        },
    },
    {
        "name": "write_file",
        "description": "Create or overwrite a text file inside the project with the given complete "
        "contents. An existing file must be read first, and is saved in its original encoding and "
        "line endings. Parent directories are created as needed. For changes to existing files or "
        "long new files this is the most expensive tool in output tokens: prefer edit_file or "
        "append_file. The user must approve the write.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path relative to the project root."},
                "content": {"type": "string", "description": "The complete new contents of the file."},
            },
            "required": ["path", "content"],
            "additionalProperties": False,
        },
    },
    {
        "name": "edit_file",
        "description": "Replace the single occurrence of an old snippet in an existing text file with "
        "new text, changing nothing else. An existing file must be read first, and is saved in its "
        "original encoding and line endings. old_text is matched literally (not as a regex) and must "
        "appear exactly once, so include enough surrounding lines to make it unique: the edit is "
        "refused if it matches zero or several times. new_text may be empty, deleting the snippet. "
        "Only the snippet travels in the call, so editing is far cheaper in output tokens than "
        "rewriting the file with write_file; prefer this for changes to existing files. "
        "The user must approve the write.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path relative to the project root."},
                "old_text": {
                    "type": "string",
                    "description": "The exact existing snippet to replace, copied from a fresh read "
                    "of the file, including its indentation.",
                },
                "new_text": {"type": "string", "description": "The replacement. May be empty to delete the snippet."},
            },
            "required": ["path", "old_text", "new_text"],
            "additionalProperties": False,
        },
    },
    {
        "name": "append_file",
        "description": "Add text at the end of a text file, creating it if it does not exist yet "
        "(parent directories are created as needed). Appending to an existing file requires reading "
        "it first, and it is saved in its original encoding and line endings; if it does not end "
        "with a newline, one is inserted first so lines never join. Build a long file in several "
        "append_file chunks (roughly one per 150 lines) rather than one huge write_file. "
        "The user must approve the write.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path relative to the project root."},
                "content": {"type": "string", "description": "Text to add at the end of the file."},
            },
            "required": ["path", "content"],
            "additionalProperties": False,
        },
    },
]


COMMAND_TOOL = {
    "name": "run_command",
    "description": (
        "Run one shell command with its working directory set to the project root, and get its combined "
        "stdout+stderr, the exit status and the duration. Each call is stateless: a fresh shell starts for "
        "every call with this same working directory and nothing carries over between calls, so compose "
        "longer work with && or ; and keep useful output in project files with redirection. Use it to test "
        "your work and iterate: run the project's tests or build, read what failed, fix it, run again. "
        "stdin is closed, so a command cannot be interactive, and anything still running after "
        f"timeout_seconds (omit for {DEFAULT_TIMEOUT_SECONDS}s; at most {MAX_TIMEOUT_SECONDS}s) is killed "
        "and its partial output is returned. The user approves each run (auto-approved in agentic mode), "
        "and commands naming .git or the harness's config/ directory are refused by a best-effort "
        "pre-filter: this is not a sandbox — the machine this runs on is. A very long command over "
        f"{MAX_COMMAND_CHARS:,} characters is refused: put longer scripts in a file with write_file "
        "and run that file."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The shell command line to run, as it would be typed in a terminal "
                "in the project root.",
            },
            "timeout_seconds": {
                "type": "integer",
                "description": f"Wall-clock limit in seconds for this command; omit for "
                f"{DEFAULT_TIMEOUT_SECONDS}s, at most {MAX_TIMEOUT_SECONDS}s.",
            },
        },
        "required": ["command"],
        "additionalProperties": False,
    },
}


_SCREENSHOT_DESC_MAP = (
    "Capture the screen (or, on Windows, the one visible window whose title contains "
    "'window', case-insensitively) and see it as a coarse luminance map - use it to watch the "
    "visual output of a program you launched with run_command: run it, then look. The map is "
    f"downsampled to at most {MAX_GRID_COLS}x{MAX_GRID_ROWS} cells of the ramp ' .:-=+*#%@' (dark "
    "to light), so read layout, colors and large text, not small text; the full-resolution PNG is "
    "saved outside the workspace for the user (you cannot read it). wait_seconds (omit for none, "
    f"at most {MAX_WAIT_SECONDS}s) pauses before the capture, so a freshly launched window has time "
    "to render. Each call asks the user (auto-approved in agentic mode), and pixels bypass the "
    "harness's text redaction: whatever is on the display - any window, not just this project's - "
    "can end up in the conversation, so capture deliberately."
)

# The same tool on an endpoint that carries images: the capture arrives as the
# picture itself (subject to the per-image cap, with the map as the fallback),
# so the description promises the image and not the grid.
_SCREENSHOT_DESC_IMAGE = (
    "Capture the screen (or, on Windows, the one visible window whose title contains "
    "'window', case-insensitively) and see the captured image itself in the result - use it to "
    "watch the visual output of a program you launched with run_command: run it, then look. "
    f"The result carries the full-resolution capture as an image, unless it is over the "
    f"{MAX_IMAGE_BYTES:,}-byte image cap, in which case a coarse luminance map "
    f"(at most {MAX_GRID_COLS}x{MAX_GRID_ROWS} cells of the ramp ' .:-=+*#%@') follows instead. "
    f"The PNG is also saved outside the workspace for the user. wait_seconds (omit for none, "
    f"at most {MAX_WAIT_SECONDS}s) pauses before the capture, so a freshly launched window has "
    "time to render. Each call asks the user (auto-approved in agentic mode), and pixels bypass "
    "the harness's text redaction: whatever is on the display - any window, not just this "
    "project's - can end up in the conversation, so capture deliberately."
)

SCREENSHOT_TOOL = {
    "name": "screenshot",
    "description": _SCREENSHOT_DESC_MAP,
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "window": {
                "type": "string",
                "description": "Optional: capture the one visible window whose title contains this text "
                "(case-insensitively) instead of the whole screen. Windows only; other platforms refuse, "
                "so fall back to the whole screen.",
            },
            "wait_seconds": {
                "type": "integer",
                "description": f"Seconds to wait before capturing, so a just-launched window can render; "
                f"omit for none, at most {MAX_WAIT_SECONDS}s.",
            },
        },
        "required": [],
        "additionalProperties": False,
    },
}


READ_IMAGE_TOOL = {
    "name": "read_image",
    "description": (
        "Read an image file inside the project (PNG, JPEG, GIF or WebP) and see it: the result "
        "carries the image itself, so you can look at a screenshot a command produced, a fixture, "
        f"or a rendered output. Files over {MAX_IMAGE_BYTES:,} bytes are refused; text files are "
        "not images — read_file reads those. This tool exists only on endpoints that carry "
        "images."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path relative to the project root."}
        },
        "required": ["path"],
        "additionalProperties": False,
    },
}


WORKER_TOOL = {
    "name": "delegate_worker",
    "description": (
        "Hand ONE assignment to a worker: a fresh agent, in a completely new context with none of "
        "this conversation, implementing exactly the instructions given — the same project and the "
        "same tools, but it cannot delegate further. This is the only implementation channel: "
        "do not write or edit files yourself — every implementation task goes through this tool, "
        "however small or fast doing it directly would seem. The result is the worker's final "
        "report; its full transcript is saved outside the workspace for the user. One assignment "
        "per call: verify the report against the project (read what it changed, run the tests) "
        "before handing over the next item. The worker's file changes persist even if its run "
        "fails."
    ),
    "strict": True,
    "input_schema": {
        "type": "object",
        "properties": {
            "instructions": {
                "type": "string",
                "description": "The one assignment: what to implement, which files or area it "
                "concerns, and how the result should be reported (which tests to run, which "
                "commit to make).",
            },
        },
        "required": ["instructions"],
        "additionalProperties": False,
    },
}


def all_tools(commands: bool, screenshot: bool = False, delegate: bool = False, images: bool = False) -> list:
    """The tool definitions for one session: the six base tools, plus run_command
    only when command execution is enabled (loom.py: --allow-commands, or --agentic,
    which implies it), plus screenshot only when screen capture is enabled
    (--allow-screenshot, or --agentic, which implies it) AND the platform has a
    capture backend, plus delegate_worker only when delegation is enabled
    (--delegate, which implies --agentic), plus read_image only when the
    session's endpoint carries images (the client's supports_images — Anthropic
    yes, Ollama no), where it also swaps the screenshot definition's description
    for the one that promises the captured image itself. A disabled tool is left
    out of the request entirely, so the model is never offered a channel it
    cannot use; the dispatch allowlist below still refuses any call whose name
    it does not know. delegate_worker is the one tool whose dispatch is not
    here: it needs the WorkerRunner agent.py holds, not the Workspace, so it is
    routed in execute_tools — and an Agent wired without a runner refuses it,
    absence being the gate exactly as for the runners below."""
    base = list(TOOLS)
    if images:
        base.append(READ_IMAGE_TOOL)
    if commands:
        base.append(COMMAND_TOOL)
    if screenshot:
        base.append({**SCREENSHOT_TOOL, "description": _SCREENSHOT_DESC_IMAGE} if images else SCREENSHOT_TOOL)
    if delegate:
        base.append(WORKER_TOOL)
    return base


def run_tool(workspace: Workspace, name: str, tool_input: dict) -> str | list:
    # Explicit allowlist: anything not named here is refused.
    if name == "list_directory":
        return workspace.list_directory(tool_input.get("path"))
    if name == "read_file":
        return workspace.read_file(
            tool_input.get("path"),
            offset=tool_input.get("offset", 0),
            limit=tool_input.get("limit", 0),
        )
    if name == "search":
        return workspace.search(
            tool_input.get("pattern"),
            path=tool_input.get("path", "."),
            # Passed through raw: the workspace refuses a non-boolean, where
            # bool() here would silently turn a string like "false" into True.
            ignore_case=tool_input.get("ignore_case", False),
            max_results=tool_input.get("max_results", 50),
        )
    if name == "write_file":
        return workspace.write_file(tool_input.get("path"), tool_input.get("content"))
    if name == "edit_file":
        return workspace.edit_file(tool_input.get("path"), tool_input.get("old_text"), tool_input.get("new_text"))
    if name == "append_file":
        return workspace.append_file(tool_input.get("path"), tool_input.get("content"))
    if name == "run_command":
        return workspace.run_command(tool_input.get("command"), tool_input.get("timeout_seconds", 0))
    if name == "screenshot":
        return workspace.screenshot(tool_input.get("window"), tool_input.get("wait_seconds", 0))
    if name == "read_image":
        # Offered only when the endpoint carries images (all_tools' gate), but
        # dispatched regardless: a hallucinated call on a text-only session
        # still gets a proper failed result rather than an "unknown tool"
        # surprise, and the client's conversion names any image it cannot carry.
        return workspace.read_image(tool_input.get("path"))
    raise ToolError(f"unknown tool: {name}")
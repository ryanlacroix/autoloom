#!/usr/bin/env python3
"""The autoloom harness: loom's locked-down agentic coding harness, plus one
deliberate capability — running shell commands.

The model gets loom's six file tools, all confined to a single workspace
directory:
  - list_directory: list entries in a directory
  - read_file:      read a text file (UTF-8, or the fallback encoding, cp1252 by default),
                    paged by line (offset/limit) so files of any size are readable in slices
  - search:         regex-search file contents ('path:line: text' per match) without
                    reading whole files; results are capped and binary files are skipped
  - write_file:     create or overwrite a text file (asks you first); existing files
                    keep their original encoding and line endings
  - edit_file:      replace one exact snippet in a file instead of rewriting it whole,
                    which costs a fraction of the output tokens
  - append_file:    add text to the end of a file, or create it; a long file can be
                    written in several chunks, one per model response

The one autoloom deviation, off by default: run_command runs the model's shell
commands inside the workspace, so it can run the project's own tests or builds
and iterate on them itself. --allow-commands enables it; --agentic implies it
and auto-approves runs like writes. Every run is confirmed by the same approver
every write goes through, each run is stateless — a fresh shell in the workspace
root with stdin closed, bounded in time and output — and a best-effort pre-filter
refuses commands naming .git or config/. Its git guard keeps main where it is
(commits made on main and pushes to main are refused; the model is told to work
on its own branches, and --main-branch renames the protected branch). This is
not a sandbox: a shell reaches
whatever the user account can, so the real isolation is the machine's job —
autoloom's target deployment is a VM with limited networking. The execution code
lives in one module, core/commands.py, so loom's rule "find what runs commands
by finding what starts subprocesses" keeps working; the only other subprocess in
the codebase is the /paste editor launcher, started by the harness alone and
never given model-supplied input.

The second deviation, the same shape: screenshot captures the screen (or one
window, on Windows) and shows the model a coarse luminance map of it, so it can
watch the visual output of a program it launched. --allow-screenshot enables
it; --agentic implies it and auto-approves captures. The capture code lives in
core/screen.py (whose non-Windows backends are further fixed-argv subprocesses);
the full-resolution PNGs it saves land in .loom-temp/shots/, outside the
workspace — for the user; the map the model gets is text, so it flows through
redaction and caps like every other tool result, but the pixels themselves
bypass text redaction.

The third, supervisor/worker: --delegate (which implies --agentic) gives the
model a delegate_worker tool that hands one assignment at a time to a worker —
a fresh agent in a completely new context, same workspace and tools, no view of
the supervisor's conversation — and returns its final report as the tool
result, so the supervisor's context stays the size of the reports rather than
of the work. Each worker's full transcript is saved to .loom-temp/workers/
(next to the screenshots: protected by path, for the user's audit); the
delegation code lives in core/delegate.py, and the worker cannot delegate
further — the runner drops the tool from its list.

The model can still only list, read and write files inside the workspace; any
path that resolves outside it (via "..", absolute paths, or symlinks) is
rejected. The .git directory is off limits too — its config and hooks are a
command-execution vector — and search never follows symlinks or reads blocked
or protected files, so the walk cannot reach anything outside the workspace
either.

Approval: by default every write is confirmed by a diff prompt, and every
command run (when enabled) is confirmed by a prompt showing the command. --yes
auto-approves both, and --agentic implies that and is agentic mode as a whole —
the model works unattended, and its system prompt swaps the approval rule so it
carries the task through instead of pausing. Without either flag, the
interactive flow is exactly loom's.

Long tasks run in phases, and their state lives in files, not in the
conversation: the model keeps PROGRESS.md (and a ROADMAP.md when the work
spans phases) in the workspace — the convention its commands-enabled prompt
carries — and the planning flow saves the newest plan to .loom-temp/plan.md.
/continue-plan quotes that saved plan back into a fresh session (or revises an
open one), pointing the model at its durable state; --drive runs unattended,
resubmitting the resume message turn after turn (it implies --agentic) until
the model's reply ends with the word DONE, the turn budget is reached, or the
first API error stops the run. --agentic-long (it implies --agentic too) keeps
the prompt loop but answers the model's own done announcements — replies ending
with that same DONE word — instead of the next prompt: the conversation is
cleared (a /reset) and the continue-plan message is submitted again, so the
model keeps implementing the plan unattended at the prompt's seat. --hours
HOURS (it requires --agentic-long) bounds that loop by time: for HOURS hours
from startup every DONE is answered; once the budget is spent, the run
continues only until the model's next DONE declaration, after which the
harness stops telling the model to continue and the prompt returns. Every
completed turn's summary — its final reply, timestamped — is appended to
.loom-temp/log.txt, a file the model can neither read nor write, so the
record of what each turn did outlives the loop's resets. The model can also
end the run itself: a reply whose last line is PLAN_COMPLETE tells the
harness the whole plan is finished, and the continuous run stops there —
DONE keeps its reset-and-continue meaning for the stretches in between.

Auth: the harness reads every secret, and its own configuration, from config/ —
a directory inside this repo that is in .gitignore and invisible to the model
(the Workspace is given config/ as a protected directory: nothing in it can be
listed, read, written, or searched, even when this repo is the workspace). The
provider is Ollama by default, configured by config/ollama_config.json: a JSON
file holding that endpoint's api_key (required — the only key source), plus
optional base_url, model, models, headers. To use a custom Anthropic-compatible
/v1/messages endpoint instead, pass --api-config FILE: the file (config/
anthropic_config.json is the conventional place) has the same shape, with
base_url and api_key required, and only the flag selects the endpoint.
config/redact.json is the redaction list (see REDACT_FILE).

Uses only the Python standard library; the API is called directly over HTTPS.
"""

import argparse
import codecs
import difflib
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ui import splash, style
from core.agent import Agent
from core.commands import MAIN_BRANCHES, CommandRunner
from core.delegate import WORKERS_DIR, WorkerRunner
from core.prompts import (
    AGENTIC_LONG_CONTINUE_NOTE,
    CONTINUE_MESSAGE,
    DRIVE_DONE_WORD,
    DRIVE_NOTE,
    PLAN_COMPLETE_WORD,
    continue_plan_note,
    system_prompt,
)
from core.screen import SHOTS_DIR, ScreenRunner, screen_backend
from core.session import PASTE_FILE, PLAN_FILE, TEMP_DIR, Session, Submit
from api.anthropic_client import AnthropicClient, load_endpoint_config
from api.http_client import APIConnectionError, APIError
from api.models import OLLAMA_DEFAULT_MODEL, OLLAMA_MODELS, format_tokens
from api.ollama_client import OllamaClient, load_ollama_config
from core.redact import Redactor, load_redactions
from core.tools import all_tools
from core.workspace import EXEC_RISK_NAMES, Workspace

try:
    # Importing readline gives input() line editing (arrow keys, history).
    # It is not available on Windows, where the console already provides this.
    import readline  # noqa: F401
except ImportError:
    pass

SCRIPT_DIR = Path(__file__).resolve().parent
# The harness's configuration directory, inside this repo: each endpoint's
# key-bearing config file and the redaction list live here. It is
# passed to the Workspace's protected_dirs below, so nothing under it — not a
# listing, not a read, not a write, not a search — ever reaches the model,
# whichever directory is open as the workspace; and it is in .gitignore, so
# the secrets stay out of git history too.
CONFIG_DIR = SCRIPT_DIR / "config"
# Each endpoint is described by a JSON file here that holds its key (see the
# docstring). Ollama is the default provider and its file is required; the
# Anthropic-compatible endpoint runs only when --api-config names its file.
OLLAMA_CONFIG_FILE = CONFIG_DIR / "ollama_config.json"

# Every text sent to the model — user input, /paste buffers, and everything the
# tools return (file contents, search matches, listings, error notes) — passes
# through a redaction filter (core/redact.py, applied in core/agent.py before
# anything joins the conversation): each string in redact.json's "redactList"
# is replaced with the "replaceWith" marker, "<redacted>" by default. The file
# lives in config/ with the keys, so the model can neither read nor edit its
# own redaction list. Read once at startup; edits need a restart.
REDACT_FILE = "redact.json"

# Slash commands typed at the "you>" prompt: each command is one small function
# below (its docstring is its /help text), registered in the COMMANDS table by
# the @command decorator, so /help, the typo suggestion, and the dispatch in
# main() all read from one place. A handler receives (session, args, line) —
# line is the whole input line, word-matched, so trailing text after the
# no-argument commands ("/exit now") is ignored rather than slipping through
# to the model — and returns:
#   None    handled; nothing is sent to the model, keep reading input
#   Submit  a message to send to the model, with its plan/read-only marking
#   EXIT    stop the loop
# The commands that send nothing leave a pending paste pending; any Submit
# consumes it. A new command is one function plus one decorator.
EXIT = object()


@dataclass(frozen=True)
class Command:
    word: str        # what the user types: "/model"
    usage: str       # how /help spells it: "/model [name]"
    help: str        # the /help description, taken from the handler's docstring
    handler: Callable


COMMANDS: dict[str, Command] = {}


def command(word: str, usage: str | None = None, aliases: tuple[str, ...] = ()) -> Callable:
    """Register a prompt command handler under its word and its aliases."""

    def register(handler: Callable) -> Callable:
        entry = Command(word=word, usage=usage or word, help=handler.__doc__.strip(), handler=handler)
        for name in (word, *aliases):
            COMMANDS[name] = entry
        return handler

    return register


def print_commands() -> None:
    """The /help listing: each registered command's usage and description."""
    entries = []
    for entry in COMMANDS.values():  # insertion order; aliases share one entry
        if entry not in entries:
            entries.append(entry)
    width = max(len(entry.usage) for entry in entries)
    print()
    for entry in entries:
        print(f"  {style.bold(entry.usage.ljust(width))}  {entry.help}")


# The names /model lists (and marks as known): Ollama's catalogue defaults, or
# the active endpoint config file's "models" list. Replaced by main() at startup;
# any name is accepted either way, /model <name> just notes when the name is not
# in the list.
MODEL_CHOICES: tuple = OLLAMA_MODELS


def print_models(current: str) -> None:
    """The /model list: the models /model can switch to, with the current one marked."""
    print()
    for name in MODEL_CHOICES:
        line = style.model_label(name)
        if name == current:
            line += style.dim("  (current)")
        print(f"  {line}")
    if not MODEL_CHOICES:
        print(style.dim("  [no model list configured; /model <name> accepts any name]"))


def unknown_command_error(word: str) -> str:
    """The rejection message for a prompt line whose first word is not a command.

    Such a line — /page, /jump, a bare "/" — is not sent to the model as
    conversation text (in plan mode it would silently have revised the plan).
    The nearest real command by spelling (difflib) is suggested, so /page
    points at /paste, and the /help pointer lists them all.
    """
    close = difflib.get_close_matches(word, sorted(COMMANDS), n=1, cutoff=0.6)
    hint = f" ~ did you mean {close[0]}?" if close else ""
    return f"command not recognized: {word}{hint} (/help for all commands)"


def harness_source_names() -> tuple[str, ...]:
    """The harness's own Python file names, for the exec-risk tripwire in main().

    loom.py plus every module in core/, api/, ui/ and tests/: when this
    repository itself sits at or under the workspace, those are the files the
    user runs on the next launch (and the acceptance criteria their own tests
    check), so a write the user approves there gets the same extra caution
    line as a Makefile — without it, a diff that quietly removes the sandbox
    reads like any other edit.
    """
    names = {entry.name for entry in SCRIPT_DIR.glob("*.py")}
    for package in ("core", "api", "ui", "tests"):
        names.update(entry.name for entry in (SCRIPT_DIR / package).glob("*.py"))
    return tuple(sorted(names))


def make_approver(auto_approve: bool):
    """Build the write/command approver the harness passes to the Workspace.

    The approver is the one human control over the model's writes and its
    command runs: it shows the coloured diff of just the areas that changed
    and asks, or with --yes (or --agentic, which implies it) prints an
    auto-approved note instead of asking. diff_lines is the pre-rendered
    output of diff.render_diff; an empty list means nothing changes at line
    level (e.g. a new empty file, or a command run, whose prompt shows the
    command text itself instead of a diff). risk_note, when set, flags a write
    to a file that may be executed later (a build or test entry file): the
    diff it sits above is the user's one chance to check it. ask names the
    question line — "Run this command?" for a command run, the write question
    when None.
    """

    def approve(
        message: str,
        diff_lines: list[str],
        risk_note: str | None = None,
        ask: str | None = None,
    ) -> bool:
        if auto_approve:
            print(f"  {style.dim('[auto-approved]')} {style.sanitize(message)}")
            if risk_note:
                print(f"  {style.warning(risk_note)}")
            return True
        print(f"\n  {style.paint(message, style.BOLD, style.YELLOW)}")
        if risk_note:
            print(f"  {style.warning(risk_note)}")
        for line in diff_lines:
            print(f"  {style.dim('|')} {line}")
        # Like every prompt the user types at, the question is preceded by a blank line.
        print()
        try:
            answer = input(style.prompt(f"  {ask or 'Allow this write? [Y/n] '}", style.BOLD)).strip().lower()
        except EOFError:
            return False
        # Enter alone is the default yes. Only an explicit no (or any
        # unrecognised text) declines, and a dead stdin (EOF) also declines
        # rather than start approving a model's writes.
        return answer in ("y", "yes", "")

    return approve


# Handles for editors launched by open_in_editor, kept here so they are never
# garbage-collected while the editor still runs (a finalised Popen can emit a
# "subprocess ... is still running" warning). Nothing ever waits on these.
_EDITOR_PROCS = set()


def open_in_editor(path: Path) -> bool:
    """Open a file with the user's default text-file editor; True if launched.

    The one place the harness ever starts a subprocess: a fixed launcher per
    platform plus the path itself as a single argument, so there is no command
    line for anything to be injected into. The call frees the terminal at once
    and never waits for the editor: os.startfile is async by design on Windows,
    and on POSIX Popen hands the editor its own session (no controlling terminal)
    and DEVNULL std streams, so even an xdg-open that blocks until the app exits,
    or a chatty editor inheriting stdio, can neither print into nor hold the
    harness's terminal, and the prompt is usable immediately. With no parent to
    wait for it, the editor also survives the harness exiting.
    """
    detached = dict(
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True
    )
    try:
        if sys.platform == "win32":
            os.startfile(path)
        elif sys.platform == "darwin":
            _EDITOR_PROCS.add(subprocess.Popen(["open", str(path)], **detached))
        else:
            _EDITOR_PROCS.add(subprocess.Popen(["xdg-open", str(path)], **detached))
    except (OSError, AttributeError) as e:
        # AttributeError: os.startfile does not exist off Windows; OSError covers
        # a missing xdg-open/open (FileNotFoundError is an OSError subclass).
        print(style.warning(f"  [could not open an editor for {path}: {e}]"))
        return False
    return True


# Long-task state lives in files, and the harness's share of it is .loom-temp/
# plan.md (saved by the planning flow): /continue-plan and --drive hand that
# text back to the model together with a pointer at the durable workspace
# state — the model's own PROGRESS.md/ROADMAP.md and, when it has commands,
# the branch it was working on.
PROGRESS_FILES = ("PROGRESS.md", "ROADMAP.md")


def read_saved_plan() -> str | None:
    """The newest saved plan's text from .loom-temp/plan.md, or None.

    A missing file (never created, or /reset's scratch was cleared) is the
    normal case, so an OSError is reported the same way: no plan text, not a
    failure of /continue-plan itself.
    """
    try:
        return (TEMP_DIR / PLAN_FILE).read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


# The --agentic-long run's turn log: .loom-temp/log.txt, next to the plan file
# and outside the workspace, so the record of what each turn ended with outlives
# the loop's /reset — which clears the conversation, not this. The Workspace's
# blocked list keeps the model from reading or planting entries.
LOG_FILE = "log.txt"


def log_turn_summary(agent: Agent) -> None:
    """Append one completed turn's summary to .loom-temp/log.txt, timestamped.

    --agentic-long only: every turn that fully succeeded — the user's and each
    auto-continue's — has its final reply text (the model's report of what it
    did) appended under a local-time stamp, so the user can see when the model
    finished each action. A reply with no text (e.g. a cut-off that left only
    thinking) logs nothing. The directory is created when missing; a write that
    fails is reported and never fatal — the log is for the user, the run is the
    point.
    """
    text = agent.last_reply_text().strip()
    if not text:
        return
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    try:
        TEMP_DIR.mkdir(parents=True, exist_ok=True)
        with (TEMP_DIR / LOG_FILE).open("a", encoding="utf-8") as log:
            log.write(f"[{stamp}]\n{text}\n\n")
    except OSError as e:
        print(style.warning(f"  [could not log the turn summary to {TEMP_DIR / LOG_FILE}: {e}]"))


def build_resume_message(root: Path, commands: bool, user_text: str | None, driven: bool) -> str | None:
    """The message /continue-plan sends and --drive submits, or None.

    None means there is nothing to resume from — no saved plan file and no
    PROGRESS.md or ROADMAP.md in the workspace — so a /continue-plan typed
    into a fresh session is a helpful refusal rather than a hallucinated
    restart. Otherwise the message is the resume frame (core/prompts.py's
    continue_plan_note, which names the files and branch that carry the
    task's state), the saved plan's own text when there is one, the user's
    extra instructions, and — in drive mode — the paragraph that explains
    turn-by-turn driving and its DONE ending.
    """
    plan_text = read_saved_plan()
    has_progress = any((root / name).is_file() for name in PROGRESS_FILES)
    if plan_text is None and not has_progress:
        return None
    parts = [continue_plan_note(commands)]
    if plan_text:
        parts.append("The saved plan, as it was left:\n\n" + plan_text)
    if user_text:
        parts.append(user_text)
    message = "\n\n".join(parts)
    if driven:
        message += DRIVE_NOTE
    return message


def reply_is_done(reply: str) -> bool:
    """The driver's stop signal: the reply's last non-empty line is the DONE
    word alone (case and trailing punctuation forgiven), which is exactly how
    DRIVE_NOTE asks the model to end its final turn. Any other ending keeps
    the driving going."""
    lines = [line.strip() for line in reply.split("\n")]
    non_empty = [line for line in lines if line]
    return bool(non_empty) and non_empty[-1].rstrip(" .!").casefold() == DRIVE_DONE_WORD.casefold()


def reply_is_plan_complete(reply: str) -> bool:
    """The --agentic-long finish signal: the reply's last non-empty line is the
    PLAN_COMPLETE word alone (the same forgiving shape reply_is_done uses),
    which is how DONE_ANNOUNCE_RULE asks the model to end the final reply of a
    finished plan. Unlike DONE — whose answer is a /reset and a continue — this
    word ends the continuous run and returns the prompt."""
    lines = [line.strip() for line in reply.split("\n")]
    non_empty = [line for line in lines if line]
    return bool(non_empty) and non_empty[-1].rstrip(" .!").casefold() == PLAN_COMPLETE_WORD.casefold()


@command("/help")
def cmd_help(session, args, line):
    """show this list of commands"""
    print_commands()


@command("/paste")
def cmd_paste(session, args, line):
    """paste long text into an external editor"""
    # Creates a fresh empty buffer when nothing is pending and only reopens the
    # file when something is, so an unsent draft is kept. Works while a plan is
    # open and sends nothing to the model, so the pending paste stays pending
    # until some message is actually submitted. Anything typed after the word is
    # ignored.
    path = session.open_paste()
    if path:
        open_in_editor(path)
        print(style.dim(f"  [pasting into file: {path}]"))


def _set_thinking(session, on: bool) -> None:
    # "off" stops thinking server-side as well as hiding it; turning it back on
    # restores the startup --think setting, which may be a level
    # (low/medium/high) rather than plain "on". In plan mode the setting is
    # applied and the `plan>` prompt returns with its pending plan intact.
    # Anything typed after the command word is ignored, and nothing is sent to
    # the model.
    session.agent.show_thinking = on
    session.agent.client.think = session.think if on else "off"
    print(style.dim(f"  [thinking {'on' if on else 'off'}]"))


@command("/thinking-on")
def cmd_thinking_on(session, args, line):
    """turn thinking on for all later messages"""
    _set_thinking(session, True)


@command("/thinking-off")
def cmd_thinking_off(session, args, line):
    """turn thinking off for all later messages"""
    _set_thinking(session, False)


@command("/model", usage="/model [name]")
def cmd_model(session, args, line):
    """list the models, or switch to <name> for later messages"""
    # With no argument, list the models it can switch to (the current one
    # marked); with a name, switch for all later messages, accepting any model
    # name, like --model at startup. Also works while a plan is open, and
    # nothing is sent to the model.
    name = line[len("/model") :].strip()
    if not name:
        print_models(session.agent.model)
        return
    session.agent.set_model(name)
    print(style.dim(f"  [model set to {name}]"))
    if name not in MODEL_CHOICES:
        print(style.dim("  [not in the /model list; the name is still sent to the API as given]"))


@command("/talk", usage="/talk <question>")
def cmd_talk(session, args, line):
    """ask the model something without any files being changed"""
    text = line[len("/talk") :].strip()
    if not text:
        print(style.dim("  [usage: /talk <question>; the model can read files but not change them]"))
        return
    if not args.talk:
        # With --talk the read-only state was already announced at startup.
        print(style.dim("  [read-only: no files will be changed]"))
    # Never a plan update: a side question stays a side question.
    return Submit(text, read_only=True)


@command("/plan", usage="/plan <task>")
def cmd_plan(session, args, line):
    """propose an implementation plan for the task, changing no files"""
    text = line[len("/plan") :].strip()
    if not text:
        print(style.dim("  [usage: /plan <task>; the model proposes a plan and changes no files]"))
        return
    print(style.dim("  [plan mode: the model will propose what to implement; no files will be changed]"))
    return Submit(text, plan="start")


@command("/ok")
def cmd_ok(session, args, line):
    """approve the current plan and have the model implement it"""
    if not session.plan_mode:
        print(style.dim("  [no plan to accept — start one with /plan <task>]"))
        return
    print(style.dim("  [plan approved]"))
    return Submit("", plan="approved")  # the approval note is all the model needs


@command("/cancel")
def cmd_cancel(session, args, line):
    """leave plan mode without implementing the plan"""
    if not session.plan_mode:
        print(style.dim("  [not in plan mode]"))
        return
    session.plan_mode = False
    print(style.dim("  [plan mode off; the plan stays in the conversation]"))


@command("/continue")
def cmd_continue(session, args, line):
    """resume after a reply cut off by the output limit"""
    # The fixed nudge replaces the user text; with a plan open it revises the
    # plan instead, and pending paste quoting, error rollback, and usage
    # printing apply as for any message. agent.py's max_tokens handling drops
    # any cut-off tool call first, so the history it resumes from is valid.
    # Anything typed after the command word is ignored.
    submit = Submit(CONTINUE_MESSAGE)
    if session.plan_mode:
        return session.as_plan_update(submit)
    return submit


@command("/continue-plan", usage="/continue-plan [instructions]")
def cmd_continue_plan(session, args, line):
    """resume the saved plan: quote it back with the task's file and branch state"""
    # This is the cross-session resume: the conversation it resumed came from
    # is gone, so the message carries the saved .loom-temp/plan.md text and
    # points at the durable state the model rebuilds from itself (PROGRESS.md,
    # ROADMAP.md, and its branch when commands are enabled). Nothing to
    # continue from is a refusal with a pointer at /plan, not a hallucinated
    # restart. With a plan already open the message revises it instead of
    # acting, like any other message would.
    text = line[len("/continue-plan") :].strip()
    message = build_resume_message(
        session.agent.workspace.root, getattr(args, "commands_enabled", False), text or None, driven=False
    )
    if message is None:
        print(
            style.dim(
                "  [nothing saved to continue from: no plan in .loom-temp/plan.md and no "
                "PROGRESS.md or ROADMAP.md in the workspace; start one with /plan <task>]"
            )
        )
        return
    print(style.dim("  [continue-plan: the saved plan is quoted into the message; the model reads its files and branch itself]"))
    submit = Submit(message, read_only=getattr(args, "talk", False))
    if session.plan_mode:
        return session.as_plan_update(submit)
    return submit


@command("/compact", usage="/compact [instructions]")
def cmd_compact(session, args, line):
    """summarize everything older than the last two turns (those stay, stale tool results trimmed)"""
    # One tool-free API call asks for the summary of everything older than the
    # kept turns — the recent turns stay verbatim, their stale tool results
    # trimmed — plus any focus instructions typed after the word; only a
    # completed summary becomes the new history, so a failed or unusable one
    # changes nothing. A pending
    # paste stays pending, and plan mode keeps its state: the summary carries
    # the plan discussion forward. agent.compact raises API/connection errors
    # for the caller to report, because the loop's own except only wraps
    # agent.send.
    if not session.agent.messages:
        print(style.dim("  [nothing to compact]"))
        return
    count = len(session.agent.messages)
    print(style.dim("  [compacting: the model summarizes the conversation below]"))
    try:
        usage = session.agent.compact(line[len("/compact") :].strip() or None)
    except APIError as e:
        report_api_error(e, args)
        return
    except APIConnectionError as e:
        print(style.error(f"  [could not reach the API: {e}]"))
        return
    except KeyboardInterrupt:
        print("\n" + style.warning("  [interrupted]"))
        return
    if usage is None:
        return  # agent.compact already said why the conversation is unchanged
    print("\n" + style.dim(f"  [{count} messages became the summary above; {format_tokens(usage.input)} input tokens, {format_tokens(usage.output)} output]"))


@command("/reset")
def cmd_reset(session, args, line):
    """clear the conversation and start over"""
    # Also clears the planning state and any pending paste, and reverts the
    # prompt label. Anything typed after the command word is ignored.
    session.reset()


@command("/exit", aliases=("/quit",))
def cmd_exit(session, args, line):
    """leave the harness (also: /quit)"""
    return EXIT


def plain_submit(session, args, line) -> Submit:
    """An ordinary (non-command) message: sent as-is, or as plan feedback while planning.

    With --talk every message is read-only; while a plan is open, ordinary
    messages are feedback that revises it (/talk stays a side question).
    """
    submit = Submit(line, read_only=args.talk)
    if session.plan_mode:
        return session.as_plan_update(submit)
    return submit


def report_api_error(e: APIError, args) -> None:
    """The shared wording for a failed API call, in the turn loop and /compact.

    Both endpoints hold their key in their config file, so a 401 says which one
    to check; 429 gets its own retry advice; anything else prints the endpoint's
    message, with the thinking hint when thinking was on and the failure looks
    like a model that lacks it.
    """
    if e.status == 401:
        source = args.api_config if args.api_config else OLLAMA_CONFIG_FILE
        print(style.error(f"  [authentication failed: check the API key in {source}]"))
    elif e.status == 429:
        print(style.warning("  [rate limited: wait a moment and try again]"))
    else:
        print(style.error(f"  [API error {e.status}: {e.message}]"))
        if args.think and "think" in e.message.lower():
            print(style.warning("  [this model may not support thinking: try again with --think off]"))


def run_drive(agent: Agent, base_message: str, turns: int, args) -> None:
    """The --drive loop: submit the resume message, then submit it again after
    every cleanly ended turn, with no prompt between.

    Each send() is one full agentic turn — auto-continues included — so the
    driving is the interactive loop's shape with the user's next message
    replaced by the same fixed one. The loop ends on the DONE word (the
    reply's last line, as DRIVE_NOTE asks), after `turns` turns, at the first
    API failure, or at Ctrl+C; a failed or interrupted turn rolls its
    messages back and leaves the workspace state exactly as the last
    successful turn left it, so a later launch continues from the same
    branch and PROGRESS.md.
    """
    for turn in range(1, turns + 1):
        print(f"\n{style.bold(f'[drive: turn {turn}/{turns}]')}")
        history_len = len(agent.messages)
        try:
            agent.send(base_message)
        except KeyboardInterrupt:
            print("\n" + style.warning("  [interrupted; the driving stops here]"))
            del agent.messages[history_len:]
            return
        except APIError as e:
            report_api_error(e, args)
            del agent.messages[history_len:]
            return
        except APIConnectionError as e:
            print(style.error(f"  [could not reach the API: {e}; the driving stops here]"))
            del agent.messages[history_len:]
            return
        if reply_is_done(agent.last_reply_text()):
            print(style.success("  DONE") + style.dim("  [drive: the plan reports completion]"))
            return
    print(
        "\n"
        + style.dim(
            f"[drive: {turns} turns reached; continue interactively — the saved plan, PROGRESS.md "
            "and the branch carry the state a later /continue-plan picks up]"
        )
    )


def run_agentic_long(
    session: Session, args, root: Path, commands_enabled: bool, deadline: float | None = None
) -> None:
    """The --agentic-long loop: answer every announced done with a /reset and a continue.

    Called after a turn succeeds in the prompt loop. While the model's newest
    reply announces completion — the last non-empty line is the DONE word,
    exactly the shape reply_is_done already knows from --drive — the
    conversation is cleared (Session.reset, what /reset does) and a resume
    message is submitted: the continue-plan frame with the saved plan's text
    when one exists (build_resume_message), or a bare continue instruction
    (AGENTIC_LONG_CONTINUE_NOTE) when nothing was saved to quote. Each of these
    auto-turns is a full agentic turn — auto-continues included — and the same
    rollback applies: an interrupted or failed auto-turn is reported and drops
    back to the prompt, leaving the history as the last clean state.

    deadline (--hours' monotonic deadline, computed at startup) bounds the
    loop: between turns, a DONE arriving at or past the deadline is left
    unanswered — no reset, no continue — and the loop returns to the prompt.
    The check never lands inside a turn, so the run always drains to its next
    declared DONE before the auto-continuing stops. None means no budget.

    A reply ending with PLAN_COMPLETE ends the run outright: the newest reply
    is checked for it before anything else, so the loop returns without
    resetting or continuing and the prompt returns — the model's own signal
    that the whole plan is finished (DONE_ANNOUNCE_RULE), not a harness limit.
    """
    while True:
        reply = session.agent.last_reply_text()
        if reply_is_plan_complete(reply):
            print(
                style.dim(
                    "  [the model reports the whole plan complete: the continuous run stops; the prompt returns]"
                )
            )
            return
        if not reply_is_done(reply):
            return
        if deadline is not None and time.monotonic() >= deadline:
            print(
                style.dim(
                    "  [--hours budget spent: this DONE ends the auto-continuing; the prompt returns]"
                )
            )
            return
        print(style.dim("  [the model reports done: clearing the conversation and asking it to continue]"))
        session.reset()
        message = build_resume_message(root, commands_enabled, None, driven=False)
        if message is None:
            message = AGENTIC_LONG_CONTINUE_NOTE
        history_len = len(session.agent.messages)
        try:
            session.agent.send(message)
        except KeyboardInterrupt:
            print("\n" + style.warning("  [interrupted; the agentic-long loop stops here]"))
            del session.agent.messages[history_len:]
            return
        except APIError as e:
            report_api_error(e, args)
            del session.agent.messages[history_len:]
            return
        except APIConnectionError as e:
            print(style.error(f"  [could not reach the API: {e}; the agentic-long loop stops here]"))
            del session.agent.messages[history_len:]
            return
        # The turn fully succeeded: its summary goes to the log before the next
        # iteration's /reset clears it out of the conversation.
        log_turn_summary(session.agent)


def main() -> None:
    # Rebinds the module's MODEL_CHOICES when an endpoint config supplies its own list.
    global MODEL_CHOICES
    # Clear the console before anything is printed, including argparse usage errors.
    style.clear_screen()
    parser = argparse.ArgumentParser(description="Locked-down file-only coding agent for Ollama Cloud.")
    parser.add_argument("dir", help="project directory the model may access (required)")
    parser.add_argument(
        "--yes",
        action="store_true",
        help="approve file writes without asking; you lose the diff review that checks "
        "writes to files you may later execute",
    )
    parser.add_argument(
        "--agentic",
        action="store_true",
        help="agentic mode: every file write and command run is approved automatically, "
        "without the diff review --yes also skips, and replies cut off by the output "
        "limit continue automatically (up to 10 times); once the context passes 200k "
        "input tokens the conversation is compacted automatically (the model summarizes "
        "what precedes the last two turns, which stay verbatim with stale tool results "
        "trimmed — exactly as /compact does); also implies --allow-commands, "
        "since an unattended run needs to test its own work; the model reports what "
        "it changed and ran",
    )
    parser.add_argument(
        "--agentic-long",
        action="store_true",
        help="agentic mode that answers its own completion (implies --agentic): everything "
        "--agentic does — auto-approved writes, commands and captures, self-resuming replies, "
        "automatic compaction — plus one loop: when the model's reply ends with the single word "
        f"{DRIVE_DONE_WORD} (its announced done), the harness clears the conversation (a /reset) "
        "and submits a fixed message telling the model to continue implementing the plan — the "
        "saved plan quoted back when one exists — instead of waiting at the prompt; a reply "
        f"ending with {PLAN_COMPLETE_WORD} (the whole plan is finished) stops the loop and "
        "returns the prompt",
    )
    parser.add_argument(
        "--hours",
        type=float,
        default=None,
        metavar="HOURS",
        help="bound the --agentic-long loop by time (requires --agentic-long): the "
        "done-and-reset loop answers DONE announcements normally for HOURS hours from "
        "startup; once the budget is spent the run continues only until the model's "
        "next DONE declaration, after which the harness stops telling the model to "
        "continue and the prompt returns",
    )
    parser.add_argument(
        "--allow-commands",
        action="store_true",
        help="let the model run shell commands in the project directory, so it can run "
        "the project's own tests and build and iterate on them: each run is confirmed "
        "like a write (--agentic implies this flag and auto-approves the runs)",
    )
    parser.add_argument(
        "--allow-screenshot",
        action="store_true",
        help="let the model capture the screen (or one window, on Windows) and see it as a "
        "downsampled luminance map, so it can watch the visual output of a program it launched: "
        "each capture is confirmed like a command run, and pixels bypass text redaction — whatever "
        "is on the display joins the conversation (--agentic implies this flag and auto-approves; "
        "with no capture backend on this platform the tool is not offered)",
    )
    parser.add_argument(
        "--delegate",
        action="store_true",
        help="delegate mode (implies --agentic): the model gets a delegate_worker tool that hands "
        "one assignment at a time to a worker — a fresh agent in a completely new context, with "
        "the same tools but none of this conversation — and receives its final report as the tool "
        "result, so the supervisor's context stays the size of the reports rather than of the "
        "work; the supervisor verifies each report against the project before assigning the next "
        "item, and each worker's full transcript is saved to .loom-temp/workers/ for the user",
    )
    parser.add_argument(
        "--main-branch",
        default=None,
        help="the branch name(s) the git guard keeps from moving — the model may work on "
        "its own branches but never on main, and pushes to main are blocked "
        f"(comma-separated; default: {', '.join(MAIN_BRANCHES)})",
    )
    parser.add_argument(
        "--drive",
        nargs="?",
        const=20,
        default=None,
        type=int,
        metavar="TURNS",
        help="unattended drive mode (implies --agentic): instead of waiting at the prompt, the "
        "same continue-plan message is submitted again after every cleanly ended turn, for at "
        f"most TURNS turns (default: 20); the model ends the driving by finishing its reply "
        f"with the single word {DRIVE_DONE_WORD} once the whole plan is complete, and the run "
        "also stops on the first API error",
    )
    parser.add_argument(
        "--talk",
        action="store_true",
        help="read-only session: every message behaves like /talk, so no files can be changed",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"model to use; the active endpoint config's \"model\" is the default, and its "
        f"\"models\" list feeds /model. Absent a config default, an Ollama Cloud model is "
        f"used (the cloud catalogue decides what exists; default: {OLLAMA_DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--api-config",
        metavar="FILE",
        type=Path,
        help="use an Anthropic-compatible /v1/messages endpoint described by this JSON file "
        "(base_url and api_key required; model, models and headers optional) instead of "
        "Ollama Cloud, the default provider, which only this flag can override: "
        "config/anthropic_config.json existing next to loom.py selects nothing. "
        "The named file must exist. The file holds the key, so it lives in "
        "config/, hidden from the model",
    )
    parser.add_argument(
        "--think",
        choices=["on", "off", "low", "medium", "high"],
        help="thinking for models that support it. Use a level (low/medium/high) "
        "for gpt-oss models, and 'off' for models that cannot think. With "
        "--api-config the levels set an extended-thinking token budget "
        "(default: on)",
    )
    parser.add_argument(
        "--hide-thinking",
        action="store_true",
        help="don't show the model's thinking as it streams (the reply still streams)",
    )
    parser.add_argument(
        "--fallback-encoding",
        default="cp1252",
        help="encoding assumed for files that are not valid UTF-8 (default: cp1252)",
    )
    parser.add_argument(
        "--redact-file",
        type=Path,
        default=CONFIG_DIR / REDACT_FILE,
        help=f"the strings listed under 'redactList' are replaced with the file's 'replaceWith' "
        f"marker ('<redacted>' by default) in everything sent to the model "
        f"(default: {REDACT_FILE} in config/, next to loom.py)",
    )
    args = parser.parse_args()
    # --agentic-long is --agentic plus the done-and-reset loop in the prompt
    # loop (run_agentic_long): it implies --agentic here, like --drive does,
    # so every downstream switch (approver, prompt, tools, auto-continues,
    # compaction) is the agentic one. It works by answering the model at the
    # prompt, so --drive's promptless shape contradicts it, and the implied
    # --agentic's autonomy meets --talk's read-only stance the same way
    # --agentic's own does (the check below, once the implication has run).
    if args.agentic_long and args.drive is not None:
        parser.error("--agentic-long answers DONE at the prompt; --drive never reaches a prompt; drop one of them")
    if args.agentic_long:
        args.agentic = True
    # --delegate is agentic too: a supervisor that waits on a worker's report
    # is a run meant to go unattended, so the workers it spawns run with the
    # auto-approvals and self-resuming turns like their own. The --talk refusal
    # below covers it through the implied --agentic.
    if args.delegate:
        args.agentic = True
    # --hours bounds only the --agentic-long loop: the budget counts from
    # startup, and once it is spent the loop answers no further DONE — the
    # in-flight turn always drains to its next announcement first, because the
    # check sits between turns, never inside one. Without --agentic-long there
    # is no loop to bound, so the pair is refused rather than silently ignored.
    if args.hours is not None:
        if not args.agentic_long:
            parser.error("--hours bounds the --agentic-long loop; pass --agentic-long with it")
        if args.hours <= 0 or not math.isfinite(args.hours):
            parser.error("--hours needs a positive, finite number of hours")
    # The budget's deadline on the monotonic clock (immune to system-clock
    # changes), computed once at startup: run_agentic_long checks it between
    # turns and answers no DONE after it. None when the run has no budget.
    deadline: float | None = None
    if args.agentic_long and args.hours is not None:
        deadline = time.monotonic() + args.hours * 3600
    if args.agentic and args.talk:
        # A pair that contradicts itself is refused rather than resolved by
        # precedence: --talk stops every write, so the auto-approval would never
        # fire, while --agentic exists to run unattended. Neither reading of the
        # pair is what it says, so the run stops here.
        parser.error("--agentic is autonomous, --talk is read-only; drop one of them")
    # --drive is the unattended shape of --agentic: the auto-approvals and
    # auto-continues are what let turns keep moving with no one at the prompt,
    # so implying it is the honest spelling of a flag meant for long tasks.
    drive_turns: int | None = None
    if args.drive is not None:
        if args.talk:
            parser.error("--drive is autonomous, --talk is read-only; drop one of them")
        if args.drive < 1:
            parser.error("--drive needs a positive number of turns")
        args.agentic = True
        drive_turns = args.drive

    # The provider: Ollama by default, or the Anthropic-compatible /v1/messages
    # endpoint only when --api-config names a file — anthropic_config.json's
    # mere presence selects nothing. Both providers are described by a
    # JSON file in config/ that also holds the key, so the Ollama file is
    # required (there is no other key source); with the flag, the file the
    # user named must be there (the loader's note says so). Each file is read
    # here, before any client exists, because its "model" is the default
    # --model and its "models" the /model list below; a problem with it stops
    # the harness.
    endpoint_config = {}
    if args.api_config:
        endpoint_config, config_error = load_endpoint_config(args.api_config)
        if config_error:
            sys.exit(config_error)
        if not endpoint_config.get("model"):
            sys.exit(f'{args.api_config} names no model: add a "model" (or a "models" list) or pass --model')
        MODEL_CHOICES = tuple(endpoint_config.get("models") or ())
    elif OLLAMA_CONFIG_FILE.is_file():
        endpoint_config, config_error = load_ollama_config(OLLAMA_CONFIG_FILE)
        if config_error:
            sys.exit(config_error)
        # "models" absent or empty: fall back to the Ollama catalogue defaults
        # (an Anthropic config must list its models; Ollama has hard defaults).
        MODEL_CHOICES = tuple(endpoint_config.get("models") or OLLAMA_MODELS)
    else:
        sys.exit(
            f"No endpoint configuration found. Put the Ollama endpoint's settings in {OLLAMA_CONFIG_FILE}: "
            'an "api_key" (required), plus optional "base_url", "model", "models" and "headers"'
        )
    args.model = args.model or endpoint_config.get("model") or OLLAMA_DEFAULT_MODEL
    args.think = args.think or "on"
    if not args.dir.strip():
        parser.error("a project directory is required")
    root = Path(args.dir)
    if not root.is_dir():
        sys.exit(f"Not a directory: {root}")
    try:
        codecs.lookup(args.fallback_encoding)
    except LookupError:
        sys.exit(f"Unknown encoding: {args.fallback_encoding}")

    # The redaction list is read before anything else touches the model: the
    # filter it configures wraps every text that joins the conversation
    # (core/agent.py). A missing file is the normal opt-out; one that exists
    # but cannot be loaded (unreadable, invalid JSON, wrong shape) is reported
    # next to the splash and text is sent unredacted — never a silent failure.
    redaction_strings, redaction_marker, redaction_error = load_redactions(args.redact_file)
    redactor = Redactor(redaction_strings, redaction_marker)

    # The write-approval tripwire list: the fixed build/test entry names, plus
    # the harness's own source files when this repository sits at or under the
    # workspace root — those run on the next `python loom.py`, so their writes
    # carry the extra caution line too. Nothing is blocked; the note only makes
    # a diff that would change the harness itself harder to skim past.
    resolved_root = root.resolve()
    exec_risk_names = EXEC_RISK_NAMES
    if SCRIPT_DIR == resolved_root or resolved_root in SCRIPT_DIR.parents:
        exec_risk_names = EXEC_RISK_NAMES + harness_source_names()

    # Command execution: --agentic implies it (an unattended run must be able
    # to test its own work), --allow-commands opts in on its own. The tool
    # list, the system prompt, the Workspace's runner and the splash all come
    # from this one switch, so they cannot drift apart. A run without either
    # flag has no run_command at all, exactly as loom's did.
    commands_enabled = args.agentic or args.allow_commands
    # The commands switch /continue-plan's note mentions git on: stashed here
    # so the command handlers (which get args) see the same switch main used.
    args.commands_enabled = commands_enabled
    # Screen capture: --agentic implies it (an unattended run may need to watch
    # the visual output of what it launches), --allow-screenshot opts in on its
    # own. The platform decides whether a backend exists: without one the
    # screenshot tool is not offered at all and the flag is a no-op, reported
    # at startup — the same gate shape as the commands switch above.
    screenshot_requested = args.agentic or args.allow_screenshot
    # The backend is the tool's name and its capture callable (screen.py picks
    # one at startup); the name is what the startup line and every capture
    # failure call it by, so a broken backend is diagnosable at a glance.
    capture_backend = screen_backend()
    capture_tool = capture_backend[0] if capture_backend else None
    screenshot_enabled = screenshot_requested and capture_backend is not None
    # The branches the git guard protects: default main and master, or the
    # names the user gave (--main-branch), so a repo whose integration branch
    # is named otherwise is guarded the same way. Names are freed of
    # whitespace and deduplicated.
    main_branches = MAIN_BRANCHES
    if args.main_branch:
        main_branches = tuple(dict.fromkeys(n.strip() for n in args.main_branch.split(",") if n.strip()))

    # Images on the wire: the Anthropic endpoint carries image content blocks,
    # so a screen capture arrives as the real image and read_image exists; the
    # Ollama endpoint stays text-only (luminance map, no read_image). This is
    # the same branch make_client() below takes to pick the client class, so
    # the capability cannot drift from the client the run actually talks to.
    images_enabled = args.api_config is not None
    # /tmp is the one directory outside the workspace the file tools may reach:
    # on Linux it is the model's scratch space (shell commands run under
    # --allow-commands already land there), so read_file/write_file and friends
    # open it too — still through the same approver, and still refused for a
    # symlink pointing out of it. Auto-enabled on Linux only; every other
    # platform keeps the workspace as the only reachable directory.
    allowed_dirs = (Path("/tmp"),) if sys.platform == "linux" else ()

    workspace = Workspace(
        root,
        # --yes or --agentic: every write approved without asking (--agentic is
        # agentic mode, so the auto-approval is implied). Without either flag the
        # interactive diff prompt is asked, exactly as before — and, with
        # commands enabled, every command run asks on the same prompt.
        approver=make_approver(args.yes or args.agentic),
        fallback_encoding=args.fallback_encoding,
        # search and read_file redact configured strings BEFORE their length cuts
        # (search's 200-char match cap, read_file's page cap), so a secret
        # straddling a truncation boundary is never shown as a partial fragment;
        # search redacts each line before it is matched as well, so a pattern
        # cannot probe a configured string's content. agent.py still redacts
        # every tool result again afterward.
        redactor=redactor,
        # The paste buffer is off-limits to the model: it can neither read the
        # pending paste out of the harness's .loom-temp/paste.txt nor plant text
        # there to be quoted into a later "user" message. The buffer lives outside
        # the workspace, so containment already keeps it out of reach; the blocked
        # entry stays as defense in depth for a workspace that contains the
        # harness folder itself (e.g. this repo used as a project). workspace.py
        # resolves every blocked entry with Path.resolve(), which succeeds for a
        # file that does not exist yet, so this holds even before the first /paste
        # creates the file.
        # A --redact-file or --api-config named outside config/ is blocked the
        # same way (its path can be anywhere the user chose); the ones in
        # config/ need no entry, because the whole directory is protected below.
        blocked=(TEMP_DIR / PASTE_FILE, TEMP_DIR / LOG_FILE, args.redact_file)
        + ((args.api_config,) if args.api_config else ()),
        # config/ holds the API keys and the redaction list, so it is refused
        # outright — not listed, not readable, not writable, not searchable —
        # wherever it sits relative to the workspace: by path, not by name, so
        # a project's own "config" directory stays reachable. The screenshots
        # and worker-transcripts directories are protected the same way (by
        # path, so the model can never read or plant a PNG or a transcript even
        # when this repo is the workspace): their files are the capture and
        # delegation pipelines' own state, not project material.
        protected_dirs=(CONFIG_DIR, TEMP_DIR / SHOTS_DIR, TEMP_DIR / WORKERS_DIR),
        exec_risk_names=exec_risk_names,
        # The shell-command runner (core/commands.py): present only when
        # command execution is enabled, so absence is the gate run_command
        # refuses on. The runner holds only the working directory and the
        # protected branch names; execution, time and output caps live in it,
        # approval still lives here.
        commands=CommandRunner(root, main_branches=main_branches) if commands_enabled else None,
        # The screen-capture runner (core/screen.py): the same gate, present
        # only when capture is enabled and a backend exists. The runner holds
        # the shots directory and the numbering; the capture lives in it, the
        # approval still lives here. send_images carries the run's image
        # capability in: an Anthropic run's captures arrive as real images.
        screen=ScreenRunner(TEMP_DIR / SHOTS_DIR, capture_backend[1], send_images=images_enabled)
        if screenshot_enabled else None,
        # /tmp on Linux: the one outside-root directory the file tools reach,
        # decided just above so the splash below reports the same boundary.
        allowed_dirs=allowed_dirs,
    )
    # The client talks to whichever API was chosen: Ollama Cloud by default, or
    # the --api-config endpoint. Each provider's config file holds its key, and
    # endpoint_config is that file's contents. Both take the same think setting
    # and expose the same interface to the Agent. A factory rather than one
    # instance: --delegate's workers each get a fresh client of their own.
    def make_client():
        return (
            AnthropicClient(endpoint_config, think=args.think)
            if args.api_config
            else OllamaClient(endpoint_config, think=args.think)
        )

    # --delegate: the worker runner the supervisor's delegate_worker dispatch
    # needs, built only under the flag (absence is the gate, like the command
    # and screen runners above). The worker is given the run's full tool list;
    # the runner itself drops delegate_worker from it, so the one-level limit
    # holds no matter who wires it.
    delegate_runner = (
        WorkerRunner(
            client_factory=make_client,
            workspace=workspace,
            tools=all_tools(commands_enabled, screenshot=screenshot_enabled, delegate=True, images=images_enabled),
            model=args.model,
            redactor=redactor,
            show_thinking=not args.hide_thinking,
            transcript_dir=TEMP_DIR / WORKERS_DIR,
            commands_enabled=commands_enabled,
            screenshot_enabled=screenshot_enabled,
            images_enabled=images_enabled,
        )
        if args.delegate
        else None
    )
    agent = Agent(
        make_client(),
        workspace,
        model=args.model,
        show_thinking=not args.hide_thinking,
        redactor=redactor,
        # The system prompt is assembled for the run's shape: commands on adds
        # the run_command bullet and its rules, agentic swaps the approval
        # rule, delegate adds the delegation bullet. A run without any of them
        # sends exactly what loom sent.
        system_prompt=system_prompt(
            agentic=args.agentic,
            commands=commands_enabled,
            screenshot=screenshot_enabled,
            agentic_long=args.agentic_long,
            delegate=args.delegate,
            images=images_enabled,
        ),
        # The tool definitions follow the same switches: run_command, screenshot,
        # delegate_worker and read_image are offered only when the session can
        # use them (read_image only on an endpoint that carries images).
        tools=all_tools(
            commands_enabled,
            screenshot=screenshot_enabled,
            delegate=args.delegate,
            images=images_enabled,
        ),
        # ...and --agentic turns on run_turn's automatic /continue for
        # cut-off replies.
        agentic=args.agentic,
        commands_enabled=commands_enabled,
        screenshot_enabled=screenshot_enabled,
        # ...and --delegate turns on the delegate_worker dispatch.
        delegate=delegate_runner,
        # The streamed labels carry the role under --delegate, so the
        # supervisor's and the workers' voices are tellable apart in one
        # terminal; every other run keeps the bare model name.
        role="supervisor" if args.delegate else None,
    )

    splash.print_splash()
    print(f"{style.bold('Workspace:')} {workspace.root}")
    if allowed_dirs:
        joined = ", ".join(str(d) for d in allowed_dirs)
        print(f"{style.bold('Also open:')}  {joined} {style.dim('(readable and writable)')}")
    if images_enabled:
        print(f"{style.bold('Images:')}    on {style.dim('(captures and read_image carry real images)')}")
    print(f"{style.bold('Model:')}     {style.model_label(args.model)}")
    if args.think:
        print(f"{style.bold('Thinking:')}  {args.think} {style.dim('(toggle with /thinking-on, /thinking-off)')}")
    if redaction_error:
        # The config exists but is unreadable: say so instead of failing to
        # start, but never quietly drop the redaction the user asked for.
        print(f"{style.bold('Redaction:')} off {style.warning(f'({redaction_error}; text is sent unredacted)')}")
    elif len(redactor):
        print(
            f"{style.bold('Redaction:')} {len(redactor)} string{'s' if len(redactor) != 1 else ''}"
            f" replaced with {redaction_marker} {style.dim(f'({args.redact_file.name})')}"
        )
    else:
        state = "no entries yet" if args.redact_file.exists() else "file not found"
        print(f"{style.bold('Redaction:')} none {style.dim(f'({args.redact_file}: {state})')}")
    print()
    if commands_enabled:
        if args.yes or args.agentic:
            print(
                style.warning(
                    "Command execution is enabled: shell runs are auto-approved, like writes, without a review."
                )
            )
        else:
            print(style.warning("Command execution is enabled: every shell run asks, like a write."))
    else:
        print(style.dim("The model can read and write files here only. No commands can be run, and .git is protected."))
    if screenshot_requested and not screenshot_enabled:
        print(
            style.warning(
                "Screen capture was requested, but no capture tool was found on this system; the "
                "screenshot tool was not offered. Looked for: screencapture (macOS); on Linux, grim "
                "(wlroots Wayland only), spectacle (KDE Plasma — on Fedora it ships with Plasma, so "
                "sudo dnf install spectacle if it is missing), ImageMagick's import (X11) or "
                "gnome-screenshot (GNOME)."
            )
        )
    elif screenshot_enabled:
        print(style.dim(f"Screen capture backend: {capture_tool}"))
        if args.yes or args.agentic:
            print(
                style.warning(
                    "Screen capture is enabled: captures are auto-approved, and the map of the display "
                    "bypasses text redaction — whatever is on the screen joins the conversation."
                )
            )
        else:
            print(
                style.warning(
                    "Screen capture is enabled: every capture asks, like a command run — and the map of "
                    "the display bypasses text redaction, whatever is on the screen."
                )
            )
    if args.agentic:
        print(
            style.warning(
                "Agentic mode: writes, command runs and screen captures are auto-approved; cut-off replies "
                "continue on their own; the context is compacted automatically past 200k input tokens "
                "(the last two turns stay verbatim, older tool results are trimmed); "
                "git work goes on the model's own branches — main is protected."
            )
        )
    if args.delegate:
        print(
            style.warning(
                "Delegate mode: the model can hand one assignment at a time to a worker — a fresh "
                "agent in a completely new context — and gets its report back; the supervisor "
                "verifies each report against the project before the next assignment, and each "
                "worker's full transcript is saved to .loom-temp/workers/ (outside the workspace, "
                "hidden from the model)."
            )
        )
    if args.agentic_long:
        print(
            style.warning(
                "Agentic-long mode: every reply that ends with the single word DONE is answered "
                "with a /reset and a fixed continue message (the saved plan quoted back when one "
                "exists), so the model keeps implementing the plan without anyone at the prompt; "
                "a reply ending with the single word PLAN_COMPLETE stops the continuous run and "
                "returns the prompt."
            )
        )
    if args.agentic_long and args.hours is not None:
        print(
            style.warning(
                f"Hours budget: the done-and-reset loop runs for {args.hours:g} hour(s) from startup; "
                "afterwards the run continues only until the model's next DONE, and the harness "
                "stops telling it to continue."
            )
        )
    if drive_turns is not None:
        print(
            style.warning(
                f"Drive mode: the continue-plan message is submitted again after every ended turn "
                f"for at most {drive_turns} turns; the run ends when a reply finishes with the "
                f"single word {DRIVE_DONE_WORD}."
            )
        )
    if args.talk:
        extra = "; no screens can be captured" if screenshot_enabled else ""
        print(
            style.warning(
                f"Read-only mode: every message behaves like /talk; no files can be changed, and no "
                f"commands can run{extra}."
            )
        )
    else:
        print(style.dim("Start a message with /talk to ask, or /plan to get a plan to approve, without any files being changed."))
    print(style.dim("Type /help to list commands, /reset to clear the conversation, /exit to quit."))

    # The loop's state: the planning mode and the pending /paste buffer, with
    # the prompt label, the plan file, and the paste quoting all owned by one
    # place (core/session.py).
    session = Session(agent, args.think)

    # Drive mode has no prompt at all: the resume message is built once (the
    # saved plan's text does not change while it runs — the model re-reads its
    # own PROGRESS.md each turn) and submitted again after every ended turn
    # until DONE, the turn budget, or the first API failure ends the run.
    if drive_turns is not None:
        base_message = build_resume_message(root, commands_enabled, None, driven=True)
        if base_message is None:
            print(
                style.warning(
                    "Drive mode needs something to continue: no saved plan in "
                    ".loom-temp/plan.md and no PROGRESS.md or ROADMAP.md in the workspace. "
                    "Run /plan first, or pass --drive once a plan exists."
                )
            )
            return
        run_drive(agent, base_message, drive_turns, args)
        return

    while True:
        try:
            # A blank line always separates the prompt from whatever came before it
            # (the splash, a command's note, the tail of a model turn), so no other
            # output needs to end with a blank line of its own. The prompt label is
            # rebuilt every iteration so /thinking-on, /thinking-off, /plan and /ok
            # take effect on the very next prompt.
            print()
            user_text = input(session.prompt()).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_text:
            continue
        # The first word decides. A line starting with "/" is a command attempt;
        # if its first word matches no command — /page, /jump, a bare "/" — it
        # is a typo, rejected here instead of being sent to the model as normal
        # conversation text (in plan mode it would silently revise the plan).
        # The note points at /help and suggests the closest command by spelling.
        # Nothing below runs, so a pending paste stays pending.
        word = user_text.split(None, 1)[0]
        if user_text.startswith("/"):
            if word not in COMMANDS:
                print(style.warning(f"  [{unknown_command_error(word)}]"))
                continue
            result = COMMANDS[word].handler(session, args, user_text)
        else:
            result = plain_submit(session, args, user_text)
        if result is EXIT:
            break
        if not isinstance(result, Submit):
            continue
        # The pending paste is quoted in front of the submitted text at the last
        # moment, so whatever was last saved in the editor is what the model
        # sees. This counts as the submission for /plan, plan revisions, /ok and
        # /talk too, and the flag is consumed before sending whatever the turn's
        # outcome, so a failed turn does not re-paste on the next attempt.
        if session.paste_pending:
            session.with_paste(result)
        history_len = len(agent.messages)
        try:
            agent.send(result.text, read_only=result.read_only, plan=result.plan)
            # Plan state advances only once the turn fully succeeded, so a failed
            # or interrupted turn leaves the previous state in place.
            session.advance(result.plan)
            if args.agentic_long:
                # The done-and-reset loop: a reply that announced completion is
                # answered here (a /reset plus the continue message, over and
                # over while the announcements keep coming) instead of the next
                # input() — so the prompt only returns when the run stalls, or
                # once --hours' budget is spent and the next DONE arrives.
                # The turn's summary is logged first, timestamped, so the
                # record survives the loop's resets.
                log_turn_summary(agent)
                run_agentic_long(session, args, root, commands_enabled, deadline)
        except KeyboardInterrupt:
            print("\n" + style.warning("  [interrupted]"))
            del agent.messages[history_len:]
        except APIError as e:
            report_api_error(e, args)
            del agent.messages[history_len:]
        except APIConnectionError as e:
            print(style.error(f"  [could not reach the API: {e}]"))
            del agent.messages[history_len:]


if __name__ == "__main__":
    main()

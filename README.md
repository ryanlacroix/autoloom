# autoloom

A minimal coding harness for Ollama Cloud models — or any Anthropic-compatible
`/v1/messages` endpoint via `--api-config` — written with only the Python
standard library. It is loom's locked-down harness by default, plus four
autoloom deviations: `--agentic`, which turns the approval flow over to the
harness, resumes cut-off replies automatically, prints interim token counts
with every call that continues a turn, and compacts the conversation itself
once the context — measured exactly from the endpoint's usage (input plus the
prompt-cache creation and read tokens) — passes 200k input tokens — the model
summarizes only what
precedes the last two turns (which stay verbatim, older tool results swapped
for placeholders, and trimmed between turns with no model call at all), so
the model can work unattended,
`--allow-commands`, which lets the model run shell commands in
its workspace — implied by `--agentic`, since an unattended run needs to test
its own work and iterate — and `--allow-screenshot`, which lets the model
capture the screen (or one window) and see it, implied by `--agentic` too,
since an unattended run may need to watch the visual output of what it
launched, and `--delegate`, the supervisor/worker handoff (implied by
`--agentic` too, since a supervising run is unattended as well): a
`delegate_worker` tool that runs one assignment in a fresh worker agent — a
completely new context, the same workspace and tools, none of the supervisor's
conversation — and returns its final report as the tool result, so the
supervisor's context stays the size of the reports rather than of the work;
each worker's full transcript is saved to `.loom-temp/workers/`, hidden from
the model like the screenshots. In agentic mode the model is told, and the runner
enforces, that git work happens on its own branches and never on main: commits
made on main and pushes to main are refused.

The model gets six file tools (list_directory, read_file, search, write_file,
edit_file, append_file), all confined to one workspace directory — plus `/tmp`
on Linux, the model's scratch space, which the tools open automatically for
reading and writing — and — only
when `--allow-commands` or `--agentic` is passed — one execution tool
(`run_command`), which runs shell commands inside that same directory so the
model can run the project's own tests or build and iterate on what fails.
A second opt-in channel in the same shape — `--allow-screenshot`, also implied
by `--agentic`, and only when the platform has a capture backend — is one
visualization tool (`screenshot`): it captures the screen (or one window, on
Windows) and shows the model a downsampled character map of it, so the model
can watch the visual output of a program that has a window; the
full-resolution PNG is saved to the harness's own `.loom-temp/shots/`, outside
the workspace, for the user, since the model cannot read binary files.
On the Anthropic endpoint (`--api-config`), which carries image content
blocks, the capture instead arrives as the real image — the map only when the
PNG is over the per-image cap — and a seventh tool (`read_image`) joins the
list for looking at PNG/JPEG/GIF/WebP files inside the workspace. Ollama runs
keep the text-only shape: the character map, and no `read_image`.
Everything else stays shut: no tool reaches outside the workspace (or outside
`/tmp` on Linux, which is the one named exception), and no other
execution channel exists (subprocesses start only in `core/commands.py`, the
non-Windows capture backends of `core/screen.py`, and the /paste editor
launcher). Every write shows the user a diff first, and every command run and
screen capture is confirmed the same way with the command text or the capture
scope in place of the diff — except in
agentic mode (`--agentic`), where the harness approves all of them itself. Slash
commands add a read-only side question (`/talk`), a
plan-then-approve flow (`/plan` → `/ok`), model switching (`/model`),
conversation compaction (`/compact`), pasting via your editor (`/paste`),
resuming a saved plan (`/continue-plan`), and thinking toggles.

## Quick start

    python loom.py <project-dir>            # interactive session (needs config/ollama_config.json)
    python loom.py <dir> --talk            # read-only: nothing can be changed
    python loom.py <dir> --yes             # auto-approve writes (no diff review)
    python loom.py <dir> --allow-commands  # the model can run shell commands (each run asks)
    python loom.py <dir> --allow-screenshot  # the model can capture the screen or one window (each capture asks)
    python loom.py <dir> --agentic         # agentic mode: auto-approved writes, commands and captures, unattended; replies self-resume
    python loom.py <dir> --delegate        # supervisor mode: delegate_worker hands assignments to fresh-context workers (implies --agentic)
    python loom.py <dir> --agentic-long    # agentic mode, kept going: every DONE reply triggers a /reset and a continue (implies --agentic)
    python loom.py <dir> --agentic-long --hours 8  # same, with a time budget: the next DONE after 8h ends the loop
    python loom.py <dir> --drive 30        # continue the saved plan turn by turn until DONE (implies --agentic)
    python -m unittest discover -v         # run the test suite

Every secret and the harness's own configuration live in `config/`, a directory
inside this repo that is in `.gitignore` (so nothing lands in git history) and
completely invisible to the model: it is passed to the Workspace as a protected
directory, so nothing in it can be listed, read, written, or searched, even when
this repo itself is the workspace.

- `config/ollama_config.json` — the Ollama endpoint, the default provider; the
  file is required, because it holds the endpoint's key:

    {
      "api_key": "sk-...",
      "base_url": "https://ollama.com",
      "model": "glm-5.3-flash",
      "models": ["glm-5.3", "glm-5.3-flash", "minimax-m3"]
    }

  `api_key` is required (sent as a Bearer token). `base_url` defaults to Ollama
  Cloud (`/api/chat` is appended to the base), `model` is the default model and
  `models` the list `/model` offers (both fall back to the catalogue in
  `api/models.py`), and `headers` adds or overrides request headers.
- `config/redact.json` — optionally, strings replaced with `<redacted>` in
  everything the model ever sees
- `config/anthropic_config.json` — an Anthropic-compatible `/v1/messages` endpoint, selected only by `--api-config` (normally this file); the shape:

    {
      "base_url": "https://llm.internal.example.com",
      "api_key": "sk-...",
      "model": "claude-sonnet-4-5",
      "models": ["claude-sonnet-4-5", "claude-haiku-4-5"]
    }

`base_url` and `api_key` are required (`/v1/messages` is appended to the base);
`model` is the default model (the first `models` entry if absent), `models` is
the list `/model` offers, and `headers` adds or overrides request headers. The
key is sent as a Bearer token; an endpoint that wants it in `x-api-key`
too can add that header under `headers`. Only `--api-config FILE`
selects this endpoint — the file's presence alone does nothing. `FILE` points
at a file kept elsewhere, and `--redact-file` overrides the redaction list's
path the same way. Plans are saved to `.loom-temp/plan.md`; the /paste buffer is
`.loom-temp/paste.txt`.

## Long tasks

Long work runs in successive plans (`/plan` → `/ok` → next planning round),
and its state lives in files, not in the conversation:

- The model keeps `PROGRESS.md` in the project root — one bullet per completed
  milestone, each with its commit reference, plus what remains or failed — and
  a `ROADMAP.md` ahead of it when the work spans phases. It updates both after
  every verified milestone and commits them with the work on the same branch;
  the convention is in its commands-enabled system prompt, so it happens
  without being asked.
- The planning flow writes the newest approved plan to `.loom-temp/plan.md`,
  next to loom.py and outside the workspace, so it survives restarts.
- `/continue-plan [instructions]` resumes in any session, including a fresh
  one: it quotes the saved plan into the message and points the model at its
  durable state — `PROGRESS.md`/`ROADMAP.md` and, when commands are enabled,
  its working branch (`git status` plus the recent log). With neither a saved
  plan nor a progress file, it refuses with a pointer at `/plan` instead of
  guessing. With a plan already open, the message revises it instead.
- `--drive` (implies `--agentic`; an optional `TURNS`, default 20) is the
  unattended form of the same resume: the continue-plan message is submitted
  again after every cleanly ended turn until the model ends a reply with the
  single word `DONE`, the turn budget is reached, or the first API error
  stops the run — a failed or interrupted turn rolls its messages back and
  leaves the branch and `PROGRESS.md` exactly as the last successful turn
  left them, so the next `/continue-plan` picks up where it stopped. In
  agentic mode the context (measured exactly from the endpoint's usage: input
  plus the prompt-cache creation and read tokens) is compacted automatically
  once it passes 200k input tokens: the harness keeps the last two units
  verbatim — user turns
  and, once a turn runs long, its finished tool round trips — swaps older
  units' tool results for placeholders — the same trim runs between turns
  and, at a wider window, before every request mid-turn, with no model call
  at all — and the model summarizes only what precedes
  them (the compact note asks it to keep the task, its state and the next
  steps), after which a fixed note tells it to carry on — so a drive run
  normally ends on `DONE` or the turn budget rather than at the endpoint's
  context window. A turn whose history was already compacted keeps that
  compacted conversation after a failure; what the rollback guarantees is the
  durable state.
- `--agentic-long` (implies `--agentic`) keeps the prompt loop but answers its
  own progress reports: when a reply ends with the single word `DONE` — the
  word its prompt teaches the model to end a finished stretch of work with —
  the harness clears the conversation (a `/reset`) and submits the continue
  message (the continue-plan frame with the saved plan quoted back when one
  exists, a bare continue note when nothing was saved), telling the model to
  keep implementing the plan, and loops for every further `DONE` the same way.
  A reply ending with `PLAN_COMPLETE` is the model's own finish signal: the
  harness stops the continuous run right there — no reset, no continue — and
  the prompt returns. Each of the auto-turns rolls back on an interrupt or API
  error like any other. It contradicts `--drive` (which never reaches a
  prompt) and is refused alongside `--talk`.
- `--hours HOURS` (a positive, finite number; requires `--agentic-long`) bounds
  that loop by time: for `HOURS` hours from startup every `DONE` is answered;
  once the budget is spent the run continues only until the model's next `DONE`
  declaration — the check sits between turns, never inside one — after which
  the harness stops telling the model to continue and the prompt returns.
- In `--agentic-long` mode, every completed turn's summary — the model's final
  reply, the report of what it did — is appended to the harness's
  `.loom-temp/log.txt` under a local timestamp, so the record of when each
  action finished outlives the loop's `/reset`s; the log is blocked from the
  model (like the paste buffer), and a failed log write is reported but never
  stops the run.

## Supervisor and worker

`--delegate` (implies `--agentic`) turns the session into a supervisor: it
gets a `delegate_worker(instructions)` tool that hands ONE assignment to a
worker — a fresh `Agent` in a completely new context, built by
`core/delegate.py`'s `WorkerRunner` over the same `Workspace` (the same
sandbox, approver and redaction) and the run's tool list minus the delegation
tool, so a worker can never delegate further and the handoff stays one level
deep. The worker runs one full agentic turn — auto-continues, trims and
auto-compaction included — under a worker system prompt (its role, the
verify-with-tests rule, the commit-on-your-branch rule, and a report contract:
end with the commit hash and the `DONE` word), and its final report comes back
to the supervisor as the tool result: the supervisor's context accumulates
reports, not the work. The streamed labels say which voice is talking — the
supervisor's replies (and its compaction) stream under `model [supervisor]>`,
a worker's under `model [worker]>` — while every run without `--delegate`
keeps the bare model name. Its system prompt carries two added bullets — the
supervisor delegates every implementation task to a worker and never edits
files itself, and it verifies each report against the project (reads, tests)
before assigning the next item. Everything else is the harness's usual shape: the
worker's instructions and its report pass the redaction filter, an API failure
becomes a failed tool result like any other, read-only messages (`/talk`,
`/plan`) refuse the delegation at dispatch, and an agent wired without a
runner refuses it too (absence is the gate, like the command and screen
runners). Each worker's full transcript — assignment, report, and every tool
call and result — is saved to `.loom-temp/workers/worker-N.md`, numbered per
run and protected by path like `shots/`, so the model can neither read a
transcript nor plant one; a failed transcript write is reported but never
stops the handoff.

## Layout and dependency direction

    loom.py            the entry point and composition root: argparse, key and
                       redaction config, the command registry, the prompt loop
    core/
      agent.py         the conversation loop: request body, tool dispatch, usage,
                       and compaction
      delegate.py      the supervisor/worker handoff: the WorkerRunner that runs
                       each delegate_worker call in a fresh worker Agent, and the
                       numbered transcripts in .loom-temp/workers/
      prompts.py       every fixed text sent to the model (built by system_prompt()
                       from the run's flags; system prompt, mode notes, and the
                       worker's role prompt)
      session.py       the loop's state: plan mode, pending paste, plan saving
      tools.py         the tool schemas (all_tools(commands, screenshot, images)), the dispatch allowlist
      commands.py      the shell-command runner: the one subprocess-using module
      screen.py        the screen-capture runner: the luminance map (or the real image on an
                       image-capable endpoint), the PNG codec, the per-platform backends (the
                       only other subprocess users, non-Windows only)
      workspace.py     the sandbox and the file tools; takes an injected approver
                       and, when enabled, the command runner and the screen runner
      redact.py        the redaction filter and its config loader
    api/
      http_client.py   shared HTTP plumbing: errors, retries, the streaming POST
      ollama_client.py the Ollama Cloud chat API client
      anthropic_client.py the Anthropic-compatible /v1/messages client and its config loader
      models.py        the model names and the Usage token counts
    ui/
      style.py         colors, prompt painting, the console clear
      markdown.py      streamed Markdown rendering
      stream.py        the thinking/reply stream printer
      diff.py          the write-confirmation diff
      splash.py        the startup title art
    tests/             the unittest suite (no third-party dependencies)

Dependencies point one way: `core` may import `api` and `ui`; `ui` imports
nothing from `core` or `api`; `api` imports nothing from `core` or `ui`.
loom.py is the only module that ties them together.

## Security model

- One access rule (`Workspace._denial`): a path must resolve inside the root,
  not be a blocked file, and not sit under a protected directory — `.git` by
  name, plus any whole path given in `protected_dirs`. `resolve()`, search's
  directory walk, and list_directory's output all use it, so a named path, the
  walk, and a listing can never disagree.
- The blocked-file and protected-directory comparisons are case-insensitive,
  like `.git`'s: a filesystem can be case-insensitive while case-preserving
  (macOS's default, Windows), and `resolve()` keeps the spelling it was handed
  there, so a model naming `CONFIG/ollama_config.json` must be refused by
  spelling comparison, not left to the filesystem.
- Symlinks are never followed by the search walk; naming one directly resolves
  it first, and one pointing outside the root is refused.
- `.git` is protected: its config and hooks are a command-execution vector.
- `config/` is protected by path: it holds the API keys and the redaction list,
  so nothing in it can be listed, read, written, or searched — completely
  invisible to the model, even when this repo is the workspace. (A project's
  own `config` directory is unaffected; protection is by path, not name.)
- Blocked files (a `--redact-file` or `--api-config` kept outside `config/`,
  the paste buffer) can never be read or written, even inside the workspace.
- No file is ever read into memory whole above the read cap
  (`MAX_FILE_BYTES`, 100 MB): read_file refuses it, search skips it with a
  note, and search's walk stops collecting entries at `MAX_SEARCH_FILES`, so
  neither a giant file nor a giant tree can exhaust memory.
- On Windows, a path component that is a reserved device name (`CON`, `NUL`,
  `COM1`, …) or contains a colon (an alternate-data-stream marker like
  `file.txt:stream`) is refused: an approved write would otherwise land
  somewhere the diff never showed.
- Every write needs the injected approver's yes; the harness's approver shows
  a diff and flags writes to build/test entry files — and, when this repo
  itself sits at or under the workspace, to the harness's own source files,
  which run on the next launch. In agentic mode (`--agentic`) the ask is
  answered by the harness: every write is approved (the auto-approver prints
  the message and the exec-risk note instead of the question), while the
  tripwire notes and everything else here are unchanged.
- Shell commands are the one execution channel, and only when enabled
  (`--allow-commands`, or `--agentic`, which implies it): `run_command`
  delegates to the injected runner (`core/commands.py`), which pins the
  working directory to the workspace root, closes stdin, caps the run in time
  (120 s default, 600 s ceiling) and output (head+tail of 400 lines /
  32 KB), confirms through the same approver with the command text in place
  of a diff, and refuses commands whose text names `.git`, `config/`, or the
  paste buffer. That filter is best effort, not a sandbox — a shell reaches
  whatever the user account can reach, through escapes this filter cannot
  parse — so isolation is the machine's job; autoloom's target deployment is
  a VM with limited networking. A session without the flag is offered no
  `run_command` at all, and a stray call is refused by the workspace.
- Inside that channel, a git guard keeps main where it is: it refuses `git
  push` refspecs whose target is main (and the all-branches `--all`,
  `--branches` and `--mirror` forms), `git branch` surgery on main (delete,
  rename, force-move), and any mutating git subcommand (`commit`, `merge`,
  `rebase`, `reset`, …, and a bare `push`, which names the current branch)
  made while the session is on main — each refusal tells the model to cut its
  own branch instead. Read-only git and work on the model's own branches run
  normally; the branch-name check is a harness-issued `git rev-parse`, and
  the branch names default to `main` and `master` (`--main-branch` overrides).
  Like the rest, it is best effort — git driven from `python -c` or through
  an alias escapes it; the machine, and in the target deployment the VM's
  limits, provide the isolation.
- Screen capture is the observation channel next to that execution channel,
  enabled the same way (`--allow-screenshot`, or `--agentic`, which implies
  it, and only once the platform has a backend — without one the tool is not
  offered and the flag is a reported no-op): `screenshot` delegates to the
  injected runner (`core/screen.py`), which caps the wait (30 s) and the
  capture (10 s per tool, a 40 M-pixel frame cap), confirms through the same
  approver with the capture scope in place of a diff, saves the numbered PNG
  to the harness's own `.loom-temp/shots/` — protected by path like `config/`,
  so the model can neither read a shot nor plant one — and returns a
  downsampled luminance map (≤ 100x36 cells ≈ 3.7 KB of text, so the result is
  bounded whatever the display's resolution). The map bypasses the text
  redaction filter — pixels cannot be redacted, and a capture sees every
  window on the display, not only this project's — which is why capture is
  offered deliberately: window-scoped capture on Windows, the approval prompt
  names its scope, and the target deployment's display is the VM's. On
  Windows the capture is ctypes + GDI alone (no subprocess); on macOS and
  Linux it is a fixed-argv system tool, and window scoping is refused
  on those platforms for now rather than half-implemented. The tool is picked
  once at startup and named there (`Screen capture backend: …`) and in every
  failure it produces: macOS uses `screencapture`; Linux looks for
  `spectacle` first on Wayland and X11 alike (KDE Plasma, and what Fedora KDE
  ships by default — on a Fedora box with no capture at all,
  `sudo dnf install spectacle` is usually the whole fix), then `grim` (for
  wlroots-based Wayland compositors, which have no portal or spectacle; on
  GNOME and KDE it exists but cannot capture, so a machine with both tools
  picks spectacle), then ImageMagick's `import` (X11) and `gnome-screenshot`
  (GNOME).
- Console output is sanitized (`style.sanitize`): control characters a
  terminal would act on are stripped from every model- or file-controlled
  string, and escape sequences are shown as their visible symbol (␛). Text
  sent to the API is never altered.
- Redaction runs before any truncation (search's 200-char cap, read_file's page
  cap) and before search's match itself, so a configured string is never shown
  as a partial fragment and a search pattern can never probe one's content
  character by character — at most a pattern matches the marker, which a
  reported line shows anyway — and every text that joins the conversation
  passes the filter.
- Error text sent to the model is scrubbed of absolute paths (`scrub_paths`).
- A tool call the API did not type-check, or any unexpected failure while
  running one, becomes a failed tool result rather than a crash: one bad call
  cannot end the session.

## Tests

`python -m unittest discover -v` pins the sandbox invariants (containment,
allowed directories outside the root,
blocked and protected paths, case-insensitive refusal, redaction-before-
truncation-and-match, line-number agreement, the read caps, encoding
round-trips), the tool dispatch allowlist (including the commands and
screenshot enabled/disabled gates), the command runner (validation, the
denial filter, the approval ask, the time and output caps, and the git
guard's main-branch rules, with the real shell touched only by a handful of
python one-liners and temp repositories), the screen runner (the PNG codec,
the luminance map's fit and caps, and the approval ask, wait bound and shot
numbering, all over fake capture backends — no test touches a real display),
the long-task helpers (the resume message builder, the
DONE stop word, and the drive loop over a fake client), the redaction filter,
the Ollama
and Anthropic message translations (the Anthropic one with a fake SSE stream),
the agent turn loop (with a fake client, including calls the API did not
type-check), the interim usage lines (agentic-only, printed for a tool call
and for a cut-off reply an auto-continue resumes), the automatic compaction
(an agentic-only inclusive trigger, the hybrid tail — the last kept units
verbatim with older ones summarized and their stale tool results trimmed,
the live turn's round trips cutting as units — the mid-task resume note, a
silent no-cut crossing that keeps the check armed, a failed attempt leaving
the history unchanged), the between-turns trim (the kept window, payload and
error-flag preservation, idempotence, the per-request live-turn trim), the
session state machine, agentic mode's prompt variants
(each differing from its interactive counterpart in exactly the approval
rule), and the delegation (`--delegate`: the tool's enabled/disabled gate,
the runner's fresh-worker handoff and numbered transcripts, the worker's tool
list without the delegation tool, redaction of instructions and report, the
no-runner and read-only refusals at dispatch, and the transcripts
directory's protection). Run them
before and after any
change under `core/` — they are the acceptance criteria for refactors.

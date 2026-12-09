"""The supervisor/worker handoff: --delegate's one new tool.

delegate_worker runs one assignment in a fresh worker Agent — a completely new
conversation, the same Workspace (so the same sandbox, approver and redaction),
its own context measurement, compaction and output budget — and returns the
worker's final report as the tool result. The supervisor never accumulates the
worker's context; the worker cannot delegate further, because the runner drops
the delegation tool from its list (and agent.py's dispatch refuses it without a
runner regardless, so the two levels cannot merge by accident).

The worker's full transcript is saved to the harness's .loom-temp/workers/
directory (WORKERS_DIR), numbered per run, outside the workspace and protected
there by path like the screenshots: for the user's audit, not the model's. The
transcript is a report aid — a failed write to it is printed and never stops
the handoff.

Dependency direction: this module imports core.agent (one way); core.agent does
not import it — the Agent takes the runner injected (loom.py builds it), the
same shape as the approver and the command and screen runners.
"""

import time
from pathlib import Path

from ui import style
from api.models import Usage, format_tokens
from core.agent import Agent
from core.prompts import worker_system_prompt
from core.workspace import ToolError

# The transcripts' directory name inside the harness's .loom-temp/, next to
# shots/: loom.py passes TEMP_DIR / WORKERS_DIR to the Workspace as a protected
# directory, so the model can neither read a transcript nor plant one.
WORKERS_DIR = "workers"

# A tool result's payload in the transcript is cut here: the transcript is a
# readable record for the user, not the conversation itself (which the worker
# Agent already trims as it runs).
MAX_TRANSCRIPT_RESULT = 2_000


def render_transcript(messages: list) -> str:
    """The worker's conversation as readable Markdown: each turn's text, every
    tool call as one '->' line and every result as one '<-' line, long payloads
    cut to MAX_TRANSCRIPT_RESULT. Thinking blocks are skipped — they are the
    worker's drafts, not its record."""
    lines: list[str] = []
    for message in messages:
        content = message["content"]
        role = message["role"]
        if isinstance(content, str):
            lines.append(f"**{role}**:\n\n{content}")
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            kind = block.get("type")
            if kind == "text":
                lines.append(f"**{role}**: {block.get('text', '')}")
            elif kind == "tool_use":
                lines.append(f"-> `{block.get('name')}` {block.get('input')}")
            elif kind == "tool_result":
                payload = block.get("content")
                text = payload if isinstance(payload, str) else str(payload)
                if len(text) > MAX_TRANSCRIPT_RESULT:
                    text = text[:MAX_TRANSCRIPT_RESULT] + "..."
                flag = " (failed)" if block.get("is_error") else ""
                lines.append(f"<-{flag} {text}")
    return "\n\n".join(lines)


class WorkerRunner:
    """Runs the supervisor's delegate_worker calls, one fresh worker Agent each.

    Built by loom.py only under --delegate, and injected into the supervisor's
    Agent as its `delegate` — absence is the gate, the same pattern as the
    command and screen runners. Everything the worker gets mirrors the run that
    delegates it: the same Workspace (sandbox, approver, redaction), the same
    model, the run's tool list minus the delegation tool, and agentic mode on,
    so a long assignment self-resumes, trims and compacts like any unattended
    turn. What it does not share is the conversation: each run starts empty and
    dies with its report.
    """

    def __init__(
        self,
        client_factory,
        workspace,
        tools: list,
        model: str,
        redactor=None,
        show_thinking: bool = True,
        transcript_dir: Path | None = None,
        commands_enabled: bool = False,
        screenshot_enabled: bool = False,
        images_enabled: bool = False,
    ):
        # Called once per delegation to build the worker's client: a fresh
        # client per run keeps the streams and any per-connection state of the
        # supervisor's own client out of the worker's business.
        self.client_factory = client_factory
        self.workspace = workspace
        # One level of supervision, guaranteed here rather than trusted to the
        # caller: whatever list it is handed, the delegation tool never reaches
        # the worker.
        self.tools = [tool for tool in tools if tool["name"] != "delegate_worker"]
        self.model = model
        self.redactor = redactor
        self.show_thinking = show_thinking
        self.transcript_dir = Path(transcript_dir) if transcript_dir is not None else Path(".loom-temp") / WORKERS_DIR
        self.commands_enabled = commands_enabled
        self.screenshot_enabled = screenshot_enabled
        # Whether the run's endpoint carries images: the worker's tool list
        # already carries read_image (loom.py builds it), and this keeps the
        # worker's prompt describing the same capabilities.
        self.images_enabled = images_enabled
        self.count = 0  # completed-and-attempted delegations, for the numbering

    def run(self, instructions) -> str:
        """Run one worker turn and return its report as the tool result.

        The instructions are validated and redacted here (run_turn does not
        redact — Agent.send does, and the worker bypasses send), then the worker
        runs exactly one turn: its auto-continues, trims and auto-compaction
        included, all inside this call. A cut-off-without-text reply, a refusal
        or anything else that leaves no report still returns a result — naming
        the empty reply — because the supervisor's turn must go on either way;
        API and connection errors raise for the supervisor's execute_tools to
        turn into a failed tool result, and the worker's file changes persist
        (its prompt tells it to commit verified work as it goes).
        """
        if not isinstance(instructions, str) or not instructions.strip():
            raise ToolError("instructions must be a non-empty string: it is the assignment the worker implements")
        instructions = instructions.strip()
        if self.redactor:
            instructions = self.redactor.redact(instructions)
        self.count += 1
        worker = Agent(
            self.client_factory(),
            self.workspace,
            model=self.model,
            show_thinking=self.show_thinking,
            redactor=self.redactor,
            system_prompt=worker_system_prompt(
                commands=self.commands_enabled,
                screenshot=self.screenshot_enabled,
                images=self.images_enabled,
            ),
            tools=self.tools,
            agentic=True,
            commands_enabled=self.commands_enabled,
            screenshot_enabled=self.screenshot_enabled,
            # The streamed labels say which voice is talking: the worker's
            # replies and thinking stream under "model [worker]", the
            # supervisor's under "model [supervisor]".
            role="worker",
        )
        usage = Usage()
        worker.run_turn(instructions, usage)
        report = worker.last_reply_text().strip()
        transcript = self._save_transcript(instructions, report, worker.messages)
        where = f"; transcript: {transcript}" if transcript else ""
        print(
            style.dim(
                f"  [worker {self.count} reported: {format_tokens(usage.input)} input tokens, "
                f"{format_tokens(usage.output)} output{where}]"
            )
        )
        return (
            (report if report else "(the worker returned no text; verify the project state yourself)")
            + f"\n\n[worker {self.count}: {format_tokens(usage.input)} input tokens, "
            f"{format_tokens(usage.output)} output{where}]"
        )

    def _save_transcript(self, instructions: str, report: str, messages: list) -> str | None:
        """Write the run's transcript to .loom-temp/workers/worker-N.md; the
        harness-relative path it landed at, or None when the write failed (a
        failed write is reported and never fatal — the handoff is the point).
        The printed path names the standard home (the harness's .loom-temp/),
        which is where loom.py points it."""
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        rel = f".loom-temp/{WORKERS_DIR}/worker-{self.count}.md"
        text = (
            f"# Worker {self.count} — {stamp}\n\n"
            f"## Assignment\n\n{instructions}\n\n"
            f"## Report\n\n{report or '(the worker returned no text)'}\n\n"
            f"## Transcript\n\n{render_transcript(messages)}\n"
        )
        try:
            self.transcript_dir.mkdir(parents=True, exist_ok=True)
            (self.transcript_dir / f"worker-{self.count}.md").write_text(text, encoding="utf-8", newline="\n")
        except OSError as e:
            print(style.warning(f"  [could not save the worker transcript to {self.transcript_dir}: {e}]"))
            return None
        return rel

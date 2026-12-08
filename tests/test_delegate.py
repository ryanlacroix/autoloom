"""Tests for --delegate: the WorkerRunner (core/delegate.py) and the
delegate_worker dispatch in agent.py's execute_tools.

The delegation is one level deep by construction: the runner drops
delegate_worker from the worker's tool list whatever it was handed, the
supervisor's agent refuses the call without an injected runner (absence is the
gate, like the command and screen runners), and read-only messages (/talk,
/plan) refuse it like the write tools — a delegated worker writes. The worker
itself is a plain agentic Agent over the same Workspace: its instructions and
its report pass the redaction filter, its failure raises for the supervisor's
turn to report, and its transcript lands numbered in the transcripts directory.
"""

import copy
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from api.http_client import APIError
from api.models import Usage
from core.agent import Agent
from core.delegate import WORKERS_DIR, WorkerRunner, render_transcript
from core.tools import all_tools
from core.workspace import ToolError

from tests.util import WorkspaceTest, make_workspace


class FakeClient:
    """Stands in for the API client, returning each canned response in turn
    (the same shape tests/test_agent.py uses)."""

    def __init__(self, responses: list):
        self.responses = list(responses)
        self.bodies = []  # every request body create_message was given

    def create_message(self, body: dict, printer) -> dict:
        self.bodies.append(copy.deepcopy(body))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class StreamingFakeClient(FakeClient):
    """The same, but exercising the printer the way a real client does: every
    text block is streamed through it, so the label the agent gave the printer
    reaches the console and a test can see which voice it belongs to."""

    def create_message(self, body: dict, printer) -> dict:
        response = super().create_message(body, printer)
        for block in response.get("content", []):
            if isinstance(block, dict) and block.get("type") == "text":
                printer.text(block.get("text", ""))
        printer.end_block()
        return response


def worker_reply(text: str, usage: Usage | None = None) -> dict:
    return {"content": [{"type": "text", "text": text}], "stop_reason": "end_turn", "usage": usage or Usage(100, 40)}


class WorkerRunnerTest(unittest.TestCase):
    """The runner itself: the handoff, the numbering, the transcript."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.transcripts = self.root / "transcripts"
        self.ws = make_workspace(self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def make_runner(self, responses: list, **kwargs) -> WorkerRunner:
        self.client = FakeClient(responses)
        kwargs.setdefault("tools", all_tools(False, delegate=True))
        return WorkerRunner(
            client_factory=lambda: self.client,
            workspace=self.ws,
            model="test-model",
            transcript_dir=self.transcripts,
            **kwargs,
        )

    def test_a_successful_delegation_returns_the_report(self) -> None:
        runner = self.make_runner([worker_reply("implemented it; commit a1b2c3d\n\nDONE", Usage(1_200, 300))])
        with redirect_stdout(io.StringIO()) as out:
            result = runner.run("implement the widget")
        self.assertIn("implemented it", result)
        self.assertIn("a1b2c3d", result)
        # The usage footer and the transcript's home ride along with the report.
        self.assertIn("1.2k input tokens, 300 output", result)
        self.assertIn(f".loom-temp/{WORKERS_DIR}/worker-1.md", result)
        self.assertIn("[worker 1 reported:", out.getvalue())

    def test_each_run_gets_a_fresh_worker_and_a_numbered_transcript(self) -> None:
        runner = self.make_runner([worker_reply("first"), worker_reply("second")])
        runner.run("task one")
        runner.run("task two")
        # One call per run: each delegation is a brand-new conversation, and
        # the second worker never sees the first's messages.
        self.assertEqual(len(self.client.bodies), 2)
        self.assertEqual(self.client.bodies[0]["messages"], [{"role": "user", "content": "task one"}])
        self.assertEqual(self.client.bodies[1]["messages"], [{"role": "user", "content": "task two"}])
        first = (self.transcripts / "worker-1.md").read_text(encoding="utf-8")
        second = (self.transcripts / "worker-2.md").read_text(encoding="utf-8")
        self.assertIn("## Assignment\n\ntask one", first)
        self.assertIn("first", first)
        self.assertIn("## Assignment\n\ntask two", second)
        self.assertNotIn("task one", second)

    def test_the_worker_never_sees_the_delegation_tool(self) -> None:
        # One level of supervision, guaranteed by the runner whatever list it
        # was handed: the worker's request carries every tool but delegate_worker.
        runner = self.make_runner([worker_reply("ok")], tools=all_tools(True, delegate=True))
        runner.run("do it")
        names = [tool["name"] for tool in self.client.bodies[0]["tools"]]
        self.assertEqual(names, ["list_directory", "read_file", "search", "write_file", "edit_file", "append_file", "run_command"])
        self.assertNotIn("delegate_worker", names)

    def test_the_workers_prompt_is_the_worker_variant(self) -> None:
        runner = self.make_runner([worker_reply("ok")])
        runner.run("do it")
        system = self.client.bodies[0]["system"]
        self.assertTrue(system.startswith("You are a worker:"))
        self.assertIn("## Working method", system)

    def test_blank_instructions_are_refused(self) -> None:
        runner = self.make_runner([])
        for bad in ("", "   ", None, 123):
            with self.subTest(instructions=bad):
                with self.assertRaises(ToolError) as cm:
                    runner.run(bad)
                self.assertIn("non-empty string", str(cm.exception))
        self.assertEqual(self.client.bodies, [])  # no API call was spent

    def test_a_worker_failure_raises_for_the_supervisor_to_report(self) -> None:
        runner = self.make_runner([APIError(500, "boom")])
        with self.assertRaises(APIError):
            runner.run("do it")

    def test_a_reply_without_text_still_returns_a_result(self) -> None:
        runner = self.make_runner([{"content": [], "stop_reason": "end_turn"}])
        with redirect_stdout(io.StringIO()):
            result = runner.run("do it")
        self.assertIn("returned no text", result)

    def test_instructions_and_report_pass_the_redactor(self) -> None:
        from core.redact import Redactor

        runner = self.make_runner([worker_reply("fixed the SEKRET thing")], redactor=Redactor(["SEKRET"]))
        with redirect_stdout(io.StringIO()):
            result = runner.run("inspect the SEKRET value")
        # The instructions the worker was sent, and the report that comes back,
        # both hold the marker — never the configured string.
        self.assertEqual(self.client.bodies[0]["messages"][0]["content"], "inspect the <redacted> value")
        self.assertNotIn("SEKRET", result)
        self.assertIn("fixed the <redacted> thing", result)
        transcript = (self.transcripts / "worker-1.md").read_text(encoding="utf-8")
        self.assertNotIn("SEKRET", transcript)


class RenderTranscriptTest(unittest.TestCase):
    def test_tool_calls_and_long_results_are_rendered_readably(self) -> None:
        messages = [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "hm"}, {"type": "text", "text": "looking"}]},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "x.txt"}}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "t1", "content": "p" * 5_000},
                    {"type": "tool_result", "tool_use_id": "t2", "content": "nope", "is_error": True},
                ],
            },
        ]
        text = render_transcript(messages)
        self.assertNotIn("hm", text)  # thinking blocks are the worker's drafts, not its record
        self.assertIn("**user**:\n\ntask", text)
        self.assertIn("**assistant**: looking", text)
        self.assertIn("-> `read_file` {'path': 'x.txt'}", text)
        self.assertIn("pppp", text)
        self.assertNotIn("p" * (5_000 - 2_000 + 1), text)  # the long payload is cut
        self.assertIn("<- (failed) nope", text)


class StreamLabelTest(WorkspaceTest):
    """The streamed labels tell the two voices apart under --delegate: the
    worker's replies stream under "model [worker]>", the supervisor's under
    "model [supervisor]>", and a role-less agent (every run but a delegated
    one) keeps the bare model name."""

    def test_the_label_carries_the_role_and_defaults_to_the_model_name(self) -> None:
        self.assertEqual(Agent(FakeClient([]), self.ws, model="m").stream_label, "m")
        self.assertEqual(Agent(FakeClient([]), self.ws, model="m", role="supervisor").stream_label, "m [supervisor]")
        self.assertEqual(Agent(FakeClient([]), self.ws, model="m", role="worker").stream_label, "m [worker]")

    def test_the_workers_reply_streams_under_the_worker_label(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = WorkerRunner(
                client_factory=lambda: StreamingFakeClient([worker_reply("done; a1b2c3d")]),
                workspace=self.ws,
                tools=all_tools(False, delegate=True),
                model="m",
                transcript_dir=Path(tmp),
            )
            with redirect_stdout(io.StringIO()) as out:
                runner.run("do it")
        self.assertIn("m [worker]>", out.getvalue())

    def test_both_voices_stream_under_their_own_labels_in_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            worker_client = StreamingFakeClient([worker_reply("done; a1b2c3d")])
            runner = WorkerRunner(
                client_factory=lambda: worker_client,
                workspace=self.ws,
                tools=all_tools(False, delegate=True),
                model="m",
                transcript_dir=Path(tmp),
            )
            supervisor_client = StreamingFakeClient(
                [
                    {
                        "content": [
                            {"type": "tool_use", "id": "d1", "name": "delegate_worker", "input": {"instructions": "do it"}}
                        ],
                        "stop_reason": "tool_use",
                    },
                    {"content": [{"type": "text", "text": "verified"}], "stop_reason": "end_turn"},
                ]
            )
            agent = Agent(
                supervisor_client,
                self.ws,
                model="m",
                tools=all_tools(False, delegate=True),
                delegate=runner,
                role="supervisor",
            )
            with redirect_stdout(io.StringIO()) as out:
                agent.send("go")
        text = out.getvalue()
        # The worker's turn streams inside the delegation, before the
        # supervisor's own reply — each under its own bracketed label.
        self.assertIn("m [worker]>", text)
        self.assertIn("m [supervisor]>", text)
        self.assertLess(text.index("m [worker]>"), text.index("m [supervisor]>"))


class DelegateDispatchTest(WorkspaceTest):
    """agent.py's execute_tools: the read-only and no-runner refusals, and the
    report landing in the supervisor's history as one tool result."""

    def make_agent(self, responses: list, **kwargs) -> Agent:
        return Agent(FakeClient(responses), self.ws, model="m", **kwargs)

    def delegate_call(self, instructions="do the widget"):
        return {
            "content": [
                {"type": "tool_use", "id": "d1", "name": "delegate_worker", "input": {"instructions": instructions}},
                {"type": "tool_use", "id": "d2", "name": "list_directory", "input": {"path": "."}},
            ],
            "stop_reason": "tool_use",
        }

    def test_without_a_runner_the_call_is_refused(self) -> None:
        agent = self.make_agent(
            [
                self.delegate_call(),
                {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"},
            ]
        )
        agent.send("delegate it")
        results = agent.messages[2]["content"]
        self.assertTrue(results[0]["is_error"])
        self.assertIn("delegation is not enabled", results[0]["content"])
        self.assertNotIn("is_error", results[1])  # the run's other tools still ran

    def test_read_only_messages_refuse_delegation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient([worker_reply("should never run")])
            runner = WorkerRunner(
                client_factory=lambda: client,
                workspace=self.ws,
                tools=all_tools(False, delegate=True),
                model="m",
                transcript_dir=Path(tmp),
            )
            agent = self.make_agent(
                [
                    self.delegate_call(),
                    {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"},
                ],
                delegate=runner,
            )
            agent.send("delegate it", read_only=True)
        results = agent.messages[2]["content"]
        self.assertTrue(results[0]["is_error"])
        self.assertIn("delegation is disabled", results[0]["content"])
        self.assertEqual(client.bodies, [])  # the worker never ran

    def test_the_report_lands_in_the_history_as_one_tool_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient([worker_reply("done; commit a1b2c3d\n\nDONE")])
            runner = WorkerRunner(
                client_factory=lambda: client,
                workspace=self.ws,
                tools=all_tools(False, delegate=True),
                model="m",
                transcript_dir=Path(tmp),
            )
            agent = self.make_agent(
                [
                    self.delegate_call(),
                    {"content": [{"type": "text", "text": "verified"}], "stop_reason": "end_turn"},
                ],
                delegate=runner,
            )
            with redirect_stdout(io.StringIO()):
                agent.send("delegate it")
        results = agent.messages[2]["content"]
        self.assertEqual(results[0]["tool_use_id"], "d1")
        self.assertNotIn("is_error", results[0])
        self.assertIn("a1b2c3d", results[0]["content"])
        # The supervisor's own history holds the report — never the worker's
        # conversation — and the turn carries on to its end.
        self.assertEqual(len(agent.messages), 4)
        self.assertEqual(agent.messages[3]["content"][0]["text"], "verified")
        self.assertEqual((Path(tmp) / "worker-1.md").is_file(), True)

    def test_a_worker_failure_becomes_a_failed_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = WorkerRunner(
                client_factory=lambda: FakeClient([APIError(500, "boom")]),
                workspace=self.ws,
                tools=all_tools(False, delegate=True),
                model="m",
                transcript_dir=Path(tmp),
            )
            agent = self.make_agent(
                [
                    self.delegate_call(),
                    {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"},
                ],
                delegate=runner,
            )
            agent.send("delegate it")
        results = agent.messages[2]["content"]
        self.assertTrue(results[0]["is_error"])
        self.assertIn("Error: boom.", results[0]["content"])

    def test_the_echo_cuts_a_long_assignment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            client = FakeClient([worker_reply("ok")])
            runner = WorkerRunner(
                client_factory=lambda: client,
                workspace=self.ws,
                tools=all_tools(False, delegate=True),
                model="m",
                transcript_dir=Path(tmp),
            )
            agent = self.make_agent(
                [
                    self.delegate_call("x" * 500),
                    {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"},
                ],
                delegate=runner,
            )
            with redirect_stdout(io.StringIO()) as out:
                agent.send("delegate it")
        # The console echo cuts the long assignment...
        self.assertIn("delegate_worker(" + "x" * 200 + "...)", out.getvalue())
        # ...while the worker itself was fed it uncut, like the command's echo.
        self.assertEqual(client.bodies[0]["messages"][0]["content"], "x" * 500)


class WorkersDirProtectionTest(WorkspaceTest):
    """The transcripts directory is protected by path exactly like the shots
    directory: loom.py passes it to the Workspace, so the model can neither
    read a transcript nor plant one, even when this repo is the workspace."""

    def setUp(self) -> None:
        super().setUp()
        (self.root / ".loom-temp" / WORKERS_DIR).mkdir(parents=True)
        (self.root / ".loom-temp" / WORKERS_DIR / "worker-1.md").write_text("# Worker 1\n")
        (self.root / "a.txt").write_text("plain\n")
        self.ws = make_workspace(self.root, protected_dirs=(self.root / ".loom-temp" / WORKERS_DIR,))

    def test_transcripts_cannot_be_read_written_or_listed(self) -> None:
        with self.assertRaises(ToolError) as cm:
            self.ws.read_file(f".loom-temp/{WORKERS_DIR}/worker-1.md")
        self.assertIn("protected directory", str(cm.exception))
        with self.assertRaises(ToolError):
            self.ws.write_file(f".loom-temp/{WORKERS_DIR}/worker-2.md", "x")
        with self.assertRaises(ToolError):
            self.ws.list_directory(f".loom-temp/{WORKERS_DIR}")

    def test_the_transcripts_directory_is_hidden_from_listings(self) -> None:
        self.assertEqual(self.ws.list_directory(".loom-temp"), "(empty directory)")


if __name__ == "__main__":
    unittest.main()

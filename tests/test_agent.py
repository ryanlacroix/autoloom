"""Tests for core.agent: the turn loop, the mode notes, tool dispatch, and redaction."""

import copy
import io
import unittest
from contextlib import redirect_stdout
from unittest import mock

from api.http_client import APIError
from api.models import Usage, format_tokens
from core.agent import (
    AUTO_COMPACT_INPUT_TOKENS,
    KEEP_RECENT_ROUNDS,
    KEEP_RECENT_TURNS,
    MAX_TOKENS,
    Agent,
    cut_off_reason,
    cut_points,
    trim_tool_results,
    turn_starts,
)
from core.prompts import (
    AUTO_COMPACT_RESUME_MESSAGE,
    COMPACT_NOTE,
    COMPACT_SUMMARY_NOTE,
    COMPACT_TAIL_NOTE,
    SYSTEM_PROMPT,
    TOOL_RESULT_TRIMMED_NOTE,
)
from core.redact import Redactor
from core.tools import TOOLS, all_tools, run_tool
from core.workspace import ToolError

from tests.util import WorkspaceTest, make_command_workspace, make_screen_workspace


class FakeClient:
    """Stands in for the API client, returning each canned response in turn."""

    def __init__(self, responses: list):
        self.responses = list(responses)
        self.bodies = []  # every request body create_message was given

    def create_message(self, body: dict, printer) -> dict:
        # Recorded as a snapshot: a real client serializes the body as it
        # sends, and the live history keeps growing afterwards — the recorded
        # body must stay the one that went out.
        self.bodies.append(copy.deepcopy(body))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class AllToolsTest(unittest.TestCase):
    """The read_image tool and the screenshot definition follow the session's
    image capability (the client's supports_images, loom.py's images flag):
    offered only when the endpoint carries images, with the screenshot
    description swapped for the one that promises the captured image itself."""

    def names(self, **kwargs):
        return [tool["name"] for tool in all_tools(**kwargs)]

    def screenshot_description(self, **kwargs):
        return next(t for t in all_tools(**kwargs) if t["name"] == "screenshot")["description"]

    def test_read_image_is_offered_only_when_images_are_supported(self) -> None:
        self.assertNotIn("read_image", self.names(commands=False))
        self.assertNotIn("read_image", self.names(commands=True, screenshot=True))
        self.assertIn("read_image", self.names(commands=True, screenshot=True, images=True))

    def test_the_screenshot_description_follows_the_capability(self) -> None:
        text = self.screenshot_description(commands=True, screenshot=True)
        image = self.screenshot_description(commands=True, screenshot=True, images=True)
        self.assertIn("see it as a coarse luminance map", text)
        self.assertIn("see the captured image itself", image)
        self.assertIn("image cap", image)
        # The swap copies the definition: the shared constant keeps its text,
        # so a later all_tools(screenshot=True) still carries the map wording.
        self.assertIn("see it as a coarse luminance map", self.screenshot_description(commands=True, screenshot=True))

    def test_an_unknown_tool_is_still_refused(self) -> None:
        # read_image is dispatched, but nothing else new slips in: an
        # unrecognised name is a failed result, before the workspace is touched.
        with self.assertRaises(ToolError):
            run_tool(None, "read_picture", {})


class CutOffReasonTest(unittest.TestCase):
    def test_reasons_for_each_kind_of_cut_off(self) -> None:
        tool_call = [{"type": "tool_use", "id": "x", "name": "n", "input": {}}]
        self.assertIn("middle of a tool call", cut_off_reason(tool_call))
        self.assertIn("still thinking", cut_off_reason([{"type": "thinking", "thinking": "..."}]))
        self.assertIn("was cut off", cut_off_reason([{"type": "text", "text": "hi"}]))
        self.assertIn("was cut off", cut_off_reason([]))


class FormatTokensTest(unittest.TestCase):
    """The scaled "12.3k" rendering the usage footers report token counts in."""

    def test_exact_below_a_thousand_and_one_decimal_above(self) -> None:
        cases = {
            0: "0",
            890: "890",
            999: "999",
            1_000: "1k",
            1_250: "1.3k",
            12_000: "12k",
            12_340: "12.3k",
            123_456: "123.5k",
            1_234_567: "1.2m",
        }
        for count, text in cases.items():
            with self.subTest(count=count):
                self.assertEqual(format_tokens(count), text)


class AgentTurnTest(WorkspaceTest):
    def make_agent(self, responses: list, **kwargs) -> Agent:
        return Agent(FakeClient(responses), self.ws, model="test-model", **kwargs)

    def test_one_tool_round_trip(self) -> None:
        agent = self.make_agent(
            [
                {
                    "content": [{"type": "tool_use", "id": "t1", "name": "list_directory", "input": {"path": "."}}],
                    "stop_reason": "tool_use",
                },
                {"content": [{"type": "text", "text": "done"}], "stop_reason": "end_turn"},
            ]
        )
        agent.send("list the root")
        self.assertEqual([m["role"] for m in agent.messages], ["user", "assistant", "user", "assistant"])
        self.assertEqual(agent.messages[1]["content"][0]["name"], "list_directory")
        tool_result = agent.messages[2]["content"][0]
        self.assertEqual(tool_result["tool_use_id"], "t1")
        self.assertEqual(tool_result["content"], "(empty directory)")
        self.assertEqual(agent.messages[3]["content"][0]["text"], "done")

    def test_the_footer_reports_the_context_not_the_turn_sum(self) -> None:
        agent = self.make_agent(
            [
                {
                    "content": [{"type": "tool_use", "id": "t1", "name": "list_directory", "input": {"path": "."}}],
                    "stop_reason": "tool_use",
                    "usage": Usage(10_000, 50),
                },
                {
                    "content": [{"type": "text", "text": "done"}],
                    "stop_reason": "end_turn",
                    "usage": Usage(10_000, 890, cache_read_input=2_340),
                },
            ]
        )
        with redirect_stdout(io.StringIO()) as out:
            agent.send("list the root")
        # The context is the newest call's exact size by the Anthropic formula
        # — input plus the prompt-cache counts (10,000 + 2,340 here), the
        # widest request of the turn — not the turn's calls added up. The
        # output count is the opposite: the whole turn's output (50 + 890),
        # as it always was.
        self.assertIn("[context 12.3k, 940 output]", out.getvalue())
        self.assertEqual(agent.context_input, 12_340)

    def test_counts_of_a_thousand_and_up_render_the_k_form(self) -> None:
        agent = self.make_agent(
            [
                {
                    "content": [{"type": "tool_use", "id": "t1", "name": "list_directory", "input": {"path": "."}}],
                    "stop_reason": "tool_use",
                    "usage": Usage(10_000, 350),
                },
                {"content": [{"type": "text", "text": "done"}], "stop_reason": "end_turn", "usage": Usage(10_000, 890, cache_read_input=2_340)},
            ]
        )
        with redirect_stdout(io.StringIO()) as out:
            agent.send("list the root")
        # Once a count passes 1,000 the footer scales it: the exact context
        # (10,000 input + 2,340 cache read) and the turn output (350 + 890),
        # with neither the comma form nor an approximation mark.
        self.assertIn("[context 12.3k, 1.2k output]", out.getvalue())
        self.assertNotIn("1,240", out.getvalue())
        self.assertNotIn("~", out.getvalue())

    def test_agentic_turns_print_interim_usage_when_the_turn_continues(self) -> None:
        # A tool loop keeps a turn going call after call; each continuing call's
        # counts print as they arrive, with the turn-end footer still the last.
        agent = self.make_agent(
            [
                {
                    "content": [{"type": "tool_use", "id": "t1", "name": "list_directory", "input": {"path": "."}}],
                    "stop_reason": "tool_use",
                    "usage": Usage(143_000, 50),
                },
                {"content": [{"type": "text", "text": "done"}], "stop_reason": "end_turn", "usage": Usage(141_700, 890, cache_read_input=2_400)},
            ],
            agentic=True,
        )
        with redirect_stdout(io.StringIO()) as out:
            agent.send("list the root")
        text = out.getvalue()
        # Each figure is the endpoint's exact count for the request it rode
        # with — the last one including its cache reads (141,700 + 2,400) —
        # and the turn-end footer still comes last.
        self.assertIn("[context 143k, 50 output so far]", text)
        self.assertIn("[context 144.1k, 940 output]", text)

    def test_a_resumable_cut_off_prints_the_interim_count_too(self) -> None:
        agent = self.make_agent(
            [
                {
                    "content": [{"type": "text", "text": "half a reply"}],
                    "stop_reason": "max_tokens",
                    "usage": Usage(90_000, MAX_TOKENS),
                },
                {"content": [{"type": "text", "text": "the rest"}], "stop_reason": "end_turn", "usage": Usage(91_500, 300)},
            ],
            agentic=True,
        )
        with redirect_stdout(io.StringIO()) as out:
            agent.send("write something long")
        text = out.getvalue()
        self.assertIn("[context 90k, 16k output so far]", text)
        self.assertIn("[continuing automatically (1/10)]", text)

    def test_interactive_turns_print_only_the_turn_end_footer(self) -> None:
        agent = self.make_agent(
            [
                {
                    "content": [{"type": "tool_use", "id": "t1", "name": "list_directory", "input": {"path": "."}}],
                    "stop_reason": "tool_use",
                    "usage": Usage(143_000, 50),
                },
                {"content": [{"type": "text", "text": "done"}], "stop_reason": "end_turn", "usage": Usage(144_100, 890)},
            ]
        )
        with redirect_stdout(io.StringIO()) as out:
            agent.send("list the root")
        self.assertIn("[context 144.1k, 940 output]", out.getvalue())
        self.assertNotIn("output so far", out.getvalue())

    def test_read_only_messages_refuse_write_tools(self) -> None:
        agent = self.make_agent(
            [
                {
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "write_file", "input": {"path": "x.txt", "content": "hi"}},
                        {"type": "tool_use", "id": "t2", "name": "list_directory", "input": {"path": "."}},
                    ],
                    "stop_reason": "tool_use",
                },
                {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"},
            ]
        )
        agent.send("make a file", read_only=True)
        self.assertTrue(agent.messages[0]["content"].startswith("[Read-only message:"))
        results = agent.messages[2]["content"]
        self.assertTrue(results[0]["is_error"])
        self.assertIn("writes are disabled", results[0]["content"])
        self.assertNotIn("is_error", results[1])  # the read-only tools still ran
        self.assertEqual(results[1]["content"], "(empty directory)")
        self.assertFalse((self.root / "x.txt").exists())

    def test_read_only_messages_refuse_run_command(self) -> None:
        # With commands enabled the tool is offered, so read-only messages
        # must refuse it at dispatch, exactly like the write tools, and its
        # note names commands rather than writes.
        agent = Agent(
            FakeClient(
                [
                    {
                        "content": [
                            {"type": "tool_use", "id": "t1", "name": "run_command", "input": {"command": "echo hi"}},
                            {"type": "tool_use", "id": "t2", "name": "list_directory", "input": {"path": "."}},
                        ],
                        "stop_reason": "tool_use",
                    },
                    {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"},
                ]
            ),
            make_command_workspace(self.root),
            model="m",
            tools=all_tools(True),
            commands_enabled=True,
        )
        agent.send("run something", read_only=True)
        self.assertTrue(agent.messages[0]["content"].startswith("[Read-only message:"))
        results = agent.messages[2]["content"]
        self.assertTrue(results[0]["is_error"])
        self.assertIn("commands are disabled", results[0]["content"])
        self.assertNotIn("is_error", results[1])  # the read-only tools still ran

    def test_read_only_messages_refuse_screenshot(self) -> None:
        # With capture enabled the tool is offered, so read-only messages must
        # refuse it at dispatch too, like the write tools and run_command.
        agent = Agent(
            FakeClient(
                [
                    {
                        "content": [
                            {"type": "tool_use", "id": "t1", "name": "screenshot", "input": {"window": "App"}},
                            {"type": "tool_use", "id": "t2", "name": "list_directory", "input": {"path": "."}},
                        ],
                        "stop_reason": "tool_use",
                    },
                    {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"},
                ]
            ),
            make_screen_workspace(self.root),
            model="m",
            tools=all_tools(False, screenshot=True),
            screenshot_enabled=True,
        )
        agent.send("look at the window", read_only=True)
        self.assertTrue(agent.messages[0]["content"].startswith("[Read-only message:"))
        self.assertIn("screenshot", agent.messages[0]["content"])
        results = agent.messages[2]["content"]
        self.assertTrue(results[0]["is_error"])
        self.assertIn("screen capture is disabled", results[0]["content"])
        self.assertNotIn("is_error", results[1])  # the read-only tools still ran

    def test_plan_notes_are_prepended_by_mode(self) -> None:
        for plan, prefix in (
            ("start", "[Plan request:"),
            ("update", "[Plan update:"),
            ("approved", "[Plan approved:"),
        ):
            with self.subTest(plan=plan):
                agent = self.make_agent([{"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}])
                agent.send("task", plan=plan)
                self.assertTrue(agent.messages[0]["content"].startswith(prefix))

    def test_tool_errors_become_failed_results(self) -> None:
        agent = self.make_agent(
            [
                {
                    "content": [{"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "missing.txt"}}],
                    "stop_reason": "tool_use",
                },
                {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"},
            ]
        )
        agent.send("read it")
        result = agent.messages[2]["content"][0]
        self.assertTrue(result["is_error"])
        self.assertIn("not a file: missing.txt", result["content"])

    def test_redaction_reaches_user_text_and_tool_results(self) -> None:
        (self.root / "note.txt").write_text("SEKRET value\n")
        agent = Agent(
            FakeClient(
                [
                    {
                        "content": [{"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "note.txt"}}],
                        "stop_reason": "tool_use",
                    },
                    {"content": [{"type": "text", "text": "done"}], "stop_reason": "end_turn"},
                ]
            ),
            self.ws,
            model="m",
            show_thinking=False,
            redactor=Redactor(["SEKRET"]),
        )
        agent.send("what is in my SEKRET note")
        self.assertEqual(agent.messages[0]["content"], "what is in my <redacted> note")
        result = agent.messages[2]["content"][0]["content"]
        self.assertNotIn("SEKRET", result)
        self.assertIn("<redacted>", result)

    def test_request_body_shape(self) -> None:
        agent = self.make_agent([])
        agent.set_model("other-model")
        body = agent.request_body()
        self.assertEqual(set(body), {"model", "max_tokens", "system", "tools", "messages"})
        self.assertEqual(body["model"], "other-model")
        self.assertEqual(body["max_tokens"], MAX_TOKENS)
        self.assertEqual(body["tools"], TOOLS)
        self.assertTrue(body["system"].startswith("You are a coding assistant"))
        self.assertIs(body["messages"], agent.messages)

    def test_request_body_carries_the_session_tool_list(self) -> None:
        # loom.py passes all_tools(commands_enabled, screenshot=...): run_command
        # joins the request only when the session can actually run it, and the
        # default (no argument) is the base tool list, content-equal to TOOLS.
        agent = self.make_agent([], tools=all_tools(True))
        self.assertEqual(agent.request_body()["tools"][-1]["name"], "run_command")
        self.assertEqual(self.make_agent([]).request_body()["tools"], TOOLS)


class MalformedToolCallTest(WorkspaceTest):
    """A tool call the API did not type-check must not end the session.

    Ollama does not enforce input schemas, so a null, number or missing field
    can arrive where the schema asked for a string; every failure, expected
    or not, becomes a failed tool result and the turn goes on.
    """

    def make_agent(self, responses: list, **kwargs) -> Agent:
        return Agent(FakeClient(responses), self.ws, model="m", **kwargs)

    def test_non_string_paths_and_patterns_become_failed_results(self) -> None:
        agent = self.make_agent(
            [
                {
                    "content": [
                        {"type": "tool_use", "id": "t1", "name": "write_file", "input": {"path": 123, "content": "x"}},
                        {"type": "tool_use", "id": "t2", "name": "search", "input": {"pattern": None, "path": "."}},
                        {"type": "tool_use", "input": {"path": "."}},  # no name, no id
                    ],
                    "stop_reason": "tool_use",
                },
                {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"},
            ]
        )
        agent.send("go")
        results = agent.messages[2]["content"]
        self.assertTrue(all(result["is_error"] for result in results))
        self.assertIn("path must be a non-empty string", results[0]["content"])
        self.assertIn("pattern must be a non-empty string", results[1]["content"])
        self.assertIn("unknown tool", results[2]["content"])
        self.assertEqual(results[2]["tool_use_id"], "")
        self.assertEqual(agent.messages[3]["content"][0]["text"], "ok")

    def test_an_unexpected_error_becomes_a_failed_result(self) -> None:
        agent = self.make_agent(
            [
                {
                    "content": [{"type": "tool_use", "id": "t1", "name": "list_directory", "input": {"path": "."}}],
                    "stop_reason": "tool_use",
                },
                {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"},
            ]
        )
        with mock.patch.object(self.ws, "list_directory", side_effect=RuntimeError("boom")):
            agent.send("list")
        result = agent.messages[2]["content"][0]
        self.assertTrue(result["is_error"])
        self.assertIn("Error: boom.", result["content"])
        self.assertEqual(agent.messages[3]["content"][0]["text"], "ok")


class AgentCompactTest(WorkspaceTest):
    """The compaction: one tool-free call summarizes everything older than the
    kept turns (the hybrid default), and only a complete summary replaces it —
    anything less (an empty or cut-off summary, a refusal, a stray tool call,
    or a failed call) leaves the history exactly as it was. These tests pin the
    keep_recent=0 whole-history form that remains available explicitly; the
    hybrid boundary and its tail trim have their own tests below."""

    HISTORY = [
        {"role": "user", "content": "list the root"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "t1", "name": "list_directory", "input": {"path": "."}}],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "(empty directory)"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
    ]

    def make_agent(self, responses: list, **kwargs) -> Agent:
        return Agent(FakeClient(responses), self.ws, model="test-model", **kwargs)

    def test_summary_replaces_the_history(self) -> None:
        agent = self.make_agent(
            [
                {
                    "content": [{"type": "thinking", "thinking": "hm"}, {"type": "text", "text": "the summary"}],
                    "stop_reason": "end_turn",
                    "usage": Usage(500, 60),
                }
            ]
        )
        agent.messages = [dict(m) for m in self.HISTORY]
        agent.context_input = 123_000  # the pre-compaction size a successful compact must clear
        usage = agent.compact(keep_recent=0)  # the whole-history form
        self.assertEqual((usage.input, usage.output), (500, 60))
        self.assertEqual(agent.messages, [{"role": "user", "content": COMPACT_SUMMARY_NOTE + "the summary"}])
        self.assertEqual(agent.context_input, 0)  # the next turn re-measures the summary-sized history

    def test_the_compact_call_is_tool_free_and_carries_the_focus(self) -> None:
        agent = self.make_agent([{"content": [{"type": "text", "text": "s"}], "stop_reason": "end_turn"}])
        agent.messages = [dict(m) for m in self.HISTORY]
        agent.compact("the failing test", keep_recent=0)
        body = agent.client.bodies[-1]
        self.assertEqual(set(body), {"model", "max_tokens", "system", "messages"})
        self.assertEqual(body["max_tokens"], MAX_TOKENS)
        self.assertEqual(body["system"], SYSTEM_PROMPT)
        self.assertEqual(body["messages"][:-1], self.HISTORY)
        self.assertEqual(body["messages"][-1]["role"], "user")
        # The note (plus the focus line) is only ever sent, never parked in the
        # live history.
        self.assertEqual(
            body["messages"][-1]["content"], COMPACT_NOTE + "Focus especially on: the failing test\n"
        )

    def test_an_unusable_summary_leaves_the_history_unchanged(self) -> None:
        for response, _why in (
            # only thinking, no text
            ({"content": [{"type": "thinking", "thinking": "hm"}], "stop_reason": "end_turn"}, "no summary text"),
            ({"content": [{"type": "text", "text": "no"}], "stop_reason": "refusal"}, "declined to summarize"),
            ({"content": [{"type": "text", "text": "half a summary"}], "stop_reason": "max_tokens"}, "cut off"),
            (
                {
                    "content": [
                        {"type": "text", "text": "let me look"},
                        {"type": "tool_use", "id": "x", "name": "list_directory", "input": {}},
                    ],
                    "stop_reason": "tool_use",
                },
                "run a tool",
            ),
        ):
            with self.subTest(stop=response["stop_reason"]):
                agent = self.make_agent([response])
                history = [dict(m) for m in self.HISTORY]
                agent.messages = history
                agent.context_input = 555  # a failed compact keeps the last measured context
                self.assertIsNone(agent.compact(keep_recent=0))
                self.assertEqual(agent.messages, history)
                self.assertEqual(agent.context_input, 555)

    def test_the_failure_footer_reports_both_counts_scaled(self) -> None:
        agent = self.make_agent(
            [
                {
                    "content": [{"type": "text", "text": "half a summary"}],
                    "stop_reason": "max_tokens",
                    "usage": Usage(3_412, 890),
                }
            ]
        )
        agent.messages = [dict(m) for m in self.HISTORY]
        with redirect_stdout(io.StringIO()) as out:
            self.assertIsNone(agent.compact(keep_recent=0))
        self.assertIn("[3.4k input tokens, 890 output]", out.getvalue())
        self.assertNotIn("~", out.getvalue())

    def test_a_failed_call_leaves_the_history_unchanged(self) -> None:
        agent = self.make_agent([APIError(500, "boom")])
        agent.messages = [dict(m) for m in self.HISTORY]
        with self.assertRaises(APIError):
            agent.compact(keep_recent=0)
        self.assertEqual(agent.messages, self.HISTORY)

    def test_an_empty_conversation_refuses_to_compact(self) -> None:
        agent = self.make_agent([])
        with self.assertRaises(ValueError):
            agent.compact()
        self.assertEqual(agent.messages, [])

    def test_the_stored_summary_is_redacted(self) -> None:
        agent = self.make_agent(
            [{"content": [{"type": "text", "text": "the note held SEKRET"}], "stop_reason": "end_turn"}],
            redactor=Redactor(["SEKRET"]),
        )
        agent.messages = [dict(m) for m in self.HISTORY]
        agent.compact(keep_recent=0)
        self.assertEqual(agent.messages[0]["content"], COMPACT_SUMMARY_NOTE + "the note held <redacted>")

    # Three turns, each a str user message, an assistant reply, and a tool
    # result: the turn starts sit at 0, 3 and 6, so the hybrid default (keep
    # the last two turns) cuts at index 3.
    TURNS = [
        {"role": "user", "content": "task 1"},
        {"role": "assistant", "content": [{"type": "text", "text": "reply 1"}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "r1", "content": "result 1"}]},
        {"role": "user", "content": "task 2"},
        {"role": "assistant", "content": [{"type": "text", "text": "reply 2"}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "r2", "content": "result 2"}]},
        {"role": "user", "content": "task 3"},
        {"role": "assistant", "content": [{"type": "text", "text": "reply 3"}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "r3", "content": "result 3"}]},
    ]

    def test_the_hybrid_keeps_the_last_turns_and_summarizes_the_prefix(self) -> None:
        agent = self.make_agent(
            [
                {
                    "content": [{"type": "text", "text": "the older turns, briefly"}],
                    "stop_reason": "end_turn",
                    "usage": Usage(2_500, 120),
                }
            ]
        )
        agent.messages = [dict(m) for m in self.TURNS]
        agent.context_input = 45_000
        usage = agent.compact(keep_recent=KEEP_RECENT_TURNS)
        self.assertEqual((usage.input, usage.output), (2_500, 120))
        # The last two turns survive after the summary; turn 1 became it.
        self.assertEqual(len(agent.messages), 7)
        self.assertEqual(agent.messages[0]["content"], COMPACT_SUMMARY_NOTE + "the older turns, briefly")
        self.assertEqual(agent.messages[1], self.TURNS[3])
        # The tail's older turn's tool result holds the placeholder; the newest
        # turn's is intact. /compact's call landed in the session totals.
        self.assertEqual(agent.messages[3]["content"][0]["content"], TOOL_RESULT_TRIMMED_NOTE)
        self.assertEqual(agent.messages[6]["content"][0]["content"], "result 3")
        self.assertEqual(agent.context_input, 0)
        self.assertEqual(agent.session_usage.input, 2_500)

    def test_the_hybrid_call_carries_the_prefix_note_and_tail(self) -> None:
        agent = self.make_agent([{"content": [{"type": "text", "text": "s"}], "stop_reason": "end_turn"}])
        agent.messages = [dict(m) for m in self.TURNS]
        agent.compact(keep_recent=KEEP_RECENT_TURNS)
        body = agent.client.bodies[-1]
        self.assertEqual(set(body), {"model", "max_tokens", "system", "messages"})
        # The prefix is turn 1 — the part being summarized — then the note...
        self.assertEqual(body["messages"][:3], self.TURNS[:3])
        self.assertEqual(body["messages"][3]["role"], "user")
        self.assertEqual(body["messages"][3]["content"], COMPACT_NOTE + COMPACT_TAIL_NOTE)
        # ...and the kept tail, whose older turn's result already holds the
        # placeholder while the newest turn's is intact.
        self.assertEqual(body["messages"][4:], agent.messages[1:])
        self.assertEqual(body["messages"][6]["content"][0]["content"], TOOL_RESULT_TRIMMED_NOTE)
        self.assertEqual(body["messages"][9]["content"][0]["content"], "result 3")

    def test_the_hybrid_note_still_carries_the_focus(self) -> None:
        agent = self.make_agent([{"content": [{"type": "text", "text": "s"}], "stop_reason": "end_turn"}])
        agent.messages = [dict(m) for m in self.TURNS]
        agent.compact("the failing test")
        body = agent.client.bodies[-1]
        self.assertEqual(
            body["messages"][3]["content"],
            COMPACT_NOTE + COMPACT_TAIL_NOTE + "Focus especially on: the failing test\n",
        )

    def test_a_history_of_only_kept_turns_skips_the_call(self) -> None:
        agent = self.make_agent([{"content": [{"type": "text", "text": "s"}], "stop_reason": "end_turn"}])
        agent.messages = [dict(m) for m in self.HISTORY]  # a single turn: nothing older than the kept two
        agent.context_input = 300_000
        with redirect_stdout(io.StringIO()) as out:
            self.assertIsNone(agent.compact())
        self.assertIn("nothing older than the kept turns", out.getvalue())
        self.assertEqual(agent.client.bodies, [])  # no API call was made
        self.assertEqual(agent.messages, [dict(m) for m in self.HISTORY])
        self.assertEqual(agent.context_input, 300_000)  # nothing changed, measurement included


class TrimToolResultsTest(unittest.TestCase):
    """agent.trim_tool_results: the newest turns keep their tool results,
    older turns' become the placeholder with the pairing id and the failure
    flag preserved, and re-trimming changes nothing."""

    HISTORY = [
        {"role": "user", "content": "task 1"},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "r1", "content": "payload 1", "is_error": True}],
        },
        {"role": "user", "content": "task 2"},
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "r2", "content": [{"type": "text", "text": "page 2"}]}],
        },
        {"role": "user", "content": "task 3"},
    ]

    def test_turn_starts_are_the_plain_text_user_messages(self) -> None:
        self.assertEqual(turn_starts(self.HISTORY), [0, 2, 4])
        self.assertEqual(turn_starts([]), [])

    def test_the_window_keeps_the_newest_turns_only(self) -> None:
        trimmed = trim_tool_results(self.HISTORY, 1)  # keep only the newest turn's results
        self.assertEqual(trimmed[0], self.HISTORY[0])
        self.assertEqual(trimmed[1]["content"][0]["content"], TOOL_RESULT_TRIMMED_NOTE)
        self.assertEqual(trimmed[2], self.HISTORY[2])
        self.assertEqual(trimmed[3]["content"][0]["content"], TOOL_RESULT_TRIMMED_NOTE)
        self.assertEqual(trimmed[4], self.HISTORY[4])

    def test_ids_error_flags_and_originals_survive(self) -> None:
        trimmed = trim_tool_results(self.HISTORY, 1)
        block = trimmed[1]["content"][0]
        self.assertEqual(block["tool_use_id"], "r1")
        self.assertTrue(block["is_error"])
        self.assertIsInstance(trimmed[3]["content"][0]["content"], str)  # note-block lists become the string form
        # The caller's history is untouched — the trim copies what it changes.
        self.assertEqual(self.HISTORY[1]["content"][0]["content"], "payload 1")
        self.assertEqual(self.HISTORY[3]["content"][0]["content"], [{"type": "text", "text": "page 2"}])

    def test_the_trim_is_idempotent(self) -> None:
        once = trim_tool_results(self.HISTORY, 1)
        self.assertEqual(trim_tool_results(once, 1), once)

    def test_a_history_without_turns_beyond_the_window_is_unchanged(self) -> None:
        history = self.HISTORY[:2]  # a single turn
        self.assertEqual(trim_tool_results(history, 2), history)
        self.assertEqual(trim_tool_results(history, 1), history)
        self.assertEqual(trim_tool_results([], 2), [])


class CutPointsTest(unittest.TestCase):
    """agent.cut_points: the boundaries a trim or compaction may cut at —
    plain-text user turns plus the start of every tool round trip, so the
    assistant's tool_use and its tool_result stay paired wherever the cut
    lands, and one long agentic turn is trimmable at all."""

    LIVE = [
        {"role": "user", "content": "task"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "a", "name": "list_directory", "input": {"path": "."}}],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": "out"}]},
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "reading on"},
                {"type": "tool_use", "id": "b", "name": "read_file", "input": {"path": "x"}},
            ],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "b", "content": "page"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
    ]

    def test_round_trip_starts_are_cut_points(self) -> None:
        self.assertEqual(turn_starts(self.LIVE), [0])  # one user turn for the whole live stretch
        self.assertEqual(cut_points(self.LIVE), [0, 1, 3])  # the round trips cut it into units
        self.assertEqual(cut_points([]), [])

    def test_a_text_only_history_has_only_its_turn_starts(self) -> None:
        self.assertEqual(cut_points(TrimToolResultsTest.HISTORY), turn_starts(TrimToolResultsTest.HISTORY))


class AgentAutoCompactTest(WorkspaceTest):
    """The auto-compact: agentic mode's automatic /compact.

    Past AUTO_COMPACT_INPUT_TOKENS input tokens the between-requests trim has
    already run, and the history older than the kept units (user turns and,
    since cut_points, live turn's tool round trips) is replaced with the
    model's own summary (the same tool-free hybrid call /compact makes)
    before the next request, the kept tail riding along verbatim — the turn
    carries on mid-task with the fixed resume note, at a turn's start with the
    new message itself as the instruction. With nothing older than the kept
    units to summarize there is no call at all: the trim is the fallback and
    the check stays armed for later in the turn. A genuinely failed summary
    leaves the history unchanged and is not retried within the turn. Without
    --agentic nothing happens.
    """

    def make_history(self, turns: int, results: bool = False) -> list:
        """Completed turns of user(str) + assistant(text), each optionally ending
        in a tool-result user message — enough turn starts for the hybrid
        boundary to have a prefix to summarize."""
        messages = []
        for turn in range(1, turns + 1):
            messages.append({"role": "user", "content": f"task {turn}"})
            messages.append({"role": "assistant", "content": [{"type": "text", "text": f"reply {turn}"}]})
            if results:
                messages.append(
                    {
                        "role": "user",
                        "content": [{"type": "tool_result", "tool_use_id": f"t{turn}", "content": f"result {turn}"}],
                    }
                )
        return messages

    def make_agent(self, responses: list, **kwargs) -> Agent:
        return Agent(FakeClient(responses), self.ws, model="test-model", **kwargs)

    def test_the_threshold_is_inclusive_and_agentic_only(self) -> None:
        agent = self.make_agent(
            [{"content": [{"type": "text", "text": "s"}], "stop_reason": "end_turn"}], agentic=True
        )
        agent.messages = self.make_history(3)  # three turns: the hybrid has a prefix to summarize
        agent.context_input = AUTO_COMPACT_INPUT_TOKENS - 1
        with redirect_stdout(io.StringIO()):
            self.assertIsNone(agent.maybe_auto_compact(Usage()))
            agent.context_input = AUTO_COMPACT_INPUT_TOKENS  # exactly the line: it fires
            turn_usage = Usage()
            self.assertTrue(agent.maybe_auto_compact(turn_usage))
        # The summary carries turns 1-2's place; the kept tail is turns 2-3.
        self.assertEqual(
            agent.messages,
            [{"role": "user", "content": COMPACT_SUMMARY_NOTE + "s"}] + self.make_history(3)[2:],
        )
        self.assertEqual(agent.context_input, 0)  # the next request re-measures the summary-and-tail context
        self.assertEqual(agent.session_usage.input, 0)  # the call went to the turn, not the session totals
        quiet = self.make_agent([])
        quiet.context_input = AUTO_COMPACT_INPUT_TOKENS
        with redirect_stdout(io.StringIO()):
            self.assertIsNone(quiet.maybe_auto_compact(Usage()))
        self.assertEqual(quiet.messages, [])

    def test_mid_turn_compaction_resumes_with_the_fixed_note(self) -> None:
        agent = self.make_agent(
            [
                {  # the live turn's first round trip
                    "content": [{"type": "tool_use", "id": "live1", "name": "list_directory", "input": {"path": "."}}],
                    "stop_reason": "tool_use",
                    "usage": Usage(AUTO_COMPACT_INPUT_TOKENS + 1_000, 10),
                },
                {  # the auto-compact call: the model writes the summary
                    "content": [{"type": "text", "text": "the task, its state, and what remains"}],
                    "stop_reason": "end_turn",
                    "usage": Usage(AUTO_COMPACT_INPUT_TOKENS + 1_050, 900),
                },
                {  # the resumed request, and the turn carries on to its end
                    "content": [{"type": "text", "text": "carried on"}],
                    "stop_reason": "end_turn",
                    "usage": Usage(3_400, 50),
                },
            ],
            agentic=True,
        )
        initial = self.make_history(3, results=True)
        agent.messages = [dict(m) for m in initial]
        with redirect_stdout(io.StringIO()) as out:
            agent.send("do the long task")
        text = out.getvalue()
        self.assertIn("compacting automatically", text)
        # The between-turns trim ran first (turn 1 sits outside the kept
        # window), the live turn's round trips count as cut units, so the
        # summary replaced the three earlier turns at once, and the kept tail
        # is the live turn itself: the task message plus the round trip that
        # crossed the line, its fresh result still raw.
        expected_prefix = [
            initial[0],
            initial[1],
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "t1", "content": TOOL_RESULT_TRIMMED_NOTE}],
            },
            initial[3],
            initial[4],
            initial[5],
            initial[6],
            initial[7],
            initial[8],
        ]
        expected_tail = [
            {"role": "user", "content": "do the long task"},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "live1", "name": "list_directory", "input": {"path": "."}}],
            },
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "live1", "content": "(empty directory)"}]},
        ]
        self.assertEqual(
            agent.messages,
            [{"role": "user", "content": COMPACT_SUMMARY_NOTE + "the task, its state, and what remains"}]
            + expected_tail
            + [{"role": "user", "content": AUTO_COMPACT_RESUME_MESSAGE}]
            + [{"role": "assistant", "content": [{"type": "text", "text": "carried on"}]}],
        )
        # ...and the compact call itself carried prefix + note + trimmed tail,
        # with no tool definitions.
        self.assertEqual(set(agent.client.bodies[1]), {"model", "max_tokens", "system", "messages"})
        self.assertEqual(
            agent.client.bodies[1]["messages"],
            expected_prefix + [{"role": "user", "content": COMPACT_NOTE + COMPACT_TAIL_NOTE}] + expected_tail,
        )
        # The turn footer reports the whole turn, compaction included; the
        # context figure is the last call's exact count, and the session
        # totals count every call exactly once.
        self.assertIn("[context 3.4k, 960 output]", text)
        self.assertEqual(
            agent.session_usage.input,
            (AUTO_COMPACT_INPUT_TOKENS + 1_000) + (AUTO_COMPACT_INPUT_TOKENS + 1_050) + 3_400,
        )

    def test_turn_start_compaction_keeps_the_new_message_intact(self) -> None:
        agent = self.make_agent(
            [
                {  # the auto-compact call summarizing what the earlier turns left
                    "content": [{"type": "text", "text": "state so far"}],
                    "stop_reason": "end_turn",
                },
                {  # the new message's own turn
                    "content": [{"type": "text", "text": "started"}],
                    "stop_reason": "end_turn",
                },
            ],
            agentic=True,
        )
        initial = self.make_history(3, results=True)
        agent.messages = [dict(m) for m in initial]
        agent.context_input = AUTO_COMPACT_INPUT_TOKENS + 5_000  # what the previous turn left measured
        with redirect_stdout(io.StringIO()) as out:
            agent.send("continue the task")
        self.assertIn("compacting automatically", out.getvalue())
        # The kept tail is turns 2-3 (turn 2's stale result trimmed, turn 3's
        # intact), and the new message sits on top of it verbatim.
        self.assertEqual(
            agent.messages,
            [{"role": "user", "content": COMPACT_SUMMARY_NOTE + "state so far"}]
            + [
                initial[3],
                initial[4],
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "t2", "content": TOOL_RESULT_TRIMMED_NOTE}],
                },
                initial[6],
                initial[7],
                initial[8],
            ]
            + [{"role": "user", "content": "continue the task"}]
            + [{"role": "assistant", "content": [{"type": "text", "text": "started"}]}],
        )
        # No resume note: the new message itself is the instruction, sitting on
        # top of the summary instead of being folded into it.
        self.assertNotIn(AUTO_COMPACT_RESUME_MESSAGE, [m["content"] for m in agent.messages])

    def test_a_failed_attempt_leaves_the_history_and_quits_retrying(self) -> None:
        agent = self.make_agent(
            [
                {  # the live turn's first round trip
                    "content": [{"type": "tool_use", "id": "live1", "name": "list_directory", "input": {"path": "."}}],
                    "stop_reason": "tool_use",
                    "usage": Usage(AUTO_COMPACT_INPUT_TOKENS + 1_000, 10),
                },
                {  # the compact attempt fails: the model declines to summarize
                    "content": [{"type": "text", "text": "no"}],
                    "stop_reason": "refusal",
                },
                {  # the turn goes on, unchecked, with the original history
                    "content": [{"type": "text", "text": "carried on"}],
                    "stop_reason": "end_turn",
                },
            ],
            agentic=True,
        )
        initial = self.make_history(2)  # two turns: the between-turns trim has nothing outside the window
        agent.messages = [dict(m) for m in initial]
        with redirect_stdout(io.StringIO()) as out:
            agent.send("do the third long task")
        self.assertIn("declined to summarize", out.getvalue())
        # The request after the failed attempt carried the history unchanged —
        # no summary, no trim, no resume note, and no second attempt.
        self.assertEqual(
            agent.client.bodies[2]["messages"],
            initial
            + [
                {"role": "user", "content": "do the third long task"},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "live1", "name": "list_directory", "input": {"path": "."}}],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": "live1", "content": "(empty directory)"}],
                },
                {"role": "assistant", "content": [{"type": "text", "text": "carried on"}]},
            ],
        )
        self.assertNotIn(AUTO_COMPACT_RESUME_MESSAGE, [m["content"] for m in agent.messages])
        self.assertEqual(agent.session_usage.input, AUTO_COMPACT_INPUT_TOKENS + 1_000)

    def test_a_single_live_turn_still_compacts_mid_turn(self) -> None:
        # The bug this whole change answers: one long unattended agentic turn
        # is a single user turn, so the old turn-only boundary said "nothing
        # older than the kept turns to summarize", latched the check off, and
        # let the context run unbounded past the line. The round trips are cut
        # points now, so the same turn compacts against them and carries on.
        agent = self.make_agent(
            [
                {  # the first round trip of the one long turn
                    "content": [{"type": "tool_use", "id": "live1", "name": "list_directory", "input": {"path": "."}}],
                    "stop_reason": "tool_use",
                    "usage": Usage(AUTO_COMPACT_INPUT_TOKENS + 1_000, 10),
                },
                {  # the second: the summary still has nothing to cover, so the
                    # request went out unchanged and the check stayed armed
                    "content": [{"type": "tool_use", "id": "live2", "name": "list_directory", "input": {"path": "."}}],
                    "stop_reason": "tool_use",
                    "usage": Usage(AUTO_COMPACT_INPUT_TOKENS + 1_100, 10),
                },
                {  # the summary call, spent at the crossing the live turn finally offers
                    "content": [{"type": "text", "text": "the task, its state, and what remains"}],
                    "stop_reason": "end_turn",
                    "usage": Usage(2_000, 900),
                },
                {  # the turn carries on past the summary-sized context
                    "content": [{"type": "text", "text": "carried on"}],
                    "stop_reason": "end_turn",
                    "usage": Usage(3_400, 50),
                },
            ],
            agentic=True,
        )
        with redirect_stdout(io.StringIO()) as out:
            agent.send("do the one long task")
        text = out.getvalue()
        self.assertIn("compacting automatically", text)
        self.assertNotIn("nothing older than the kept turns", text)  # never reached the summary call blind
        # The first crossing had no cut to make: the fallback was silent, the
        # request carried the history unchanged, and nothing latched.
        self.assertEqual(
            agent.client.bodies[1]["messages"],
            [
                {"role": "user", "content": "do the one long task"},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "live1", "name": "list_directory", "input": {"path": "."}}],
                },
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "live1", "content": "(empty directory)"}]},
            ],
        )
        # The second crossing: the boundary lands at the live turn's start, so
        # the summary covers the task and the kept tail is the two round trips,
        # the older one's result already placeholdered by the hybrid's tail trim.
        self.assertEqual(
            agent.client.bodies[2]["messages"],
            [{"role": "user", "content": "do the one long task"}]
            + [{"role": "user", "content": COMPACT_NOTE + COMPACT_TAIL_NOTE}]
            + [
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "live1", "name": "list_directory", "input": {"path": "."}}],
                },
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "live1", "content": TOOL_RESULT_TRIMMED_NOTE}]},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "live2", "name": "list_directory", "input": {"path": "."}}],
                },
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "live2", "content": "(empty directory)"}]},
            ],
        )
        self.assertEqual(
            agent.messages,
            [{"role": "user", "content": COMPACT_SUMMARY_NOTE + "the task, its state, and what remains"}]
            + [
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "live1", "name": "list_directory", "input": {"path": "."}}],
                },
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "live1", "content": TOOL_RESULT_TRIMMED_NOTE}]},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "live2", "name": "list_directory", "input": {"path": "."}}],
                },
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "live2", "content": "(empty directory)"}]},
            ]
            + [{"role": "user", "content": AUTO_COMPACT_RESUME_MESSAGE}]
            + [{"role": "assistant", "content": [{"type": "text", "text": "carried on"}]}],
        )
        self.assertIn("[context 3.4k, 970 output]", text)
        self.assertEqual(
            agent.session_usage.input,
            (AUTO_COMPACT_INPUT_TOKENS + 1_000) + (AUTO_COMPACT_INPUT_TOKENS + 1_100) + 2_000 + 3_400,
        )

    def test_nothing_to_summarize_stays_silent_and_armed(self) -> None:
        # A crossing with no cut to make costs nothing and prints nothing — the
        # old code spent the check, printed the note, and latched off until the
        # next user turn, which an unattended run may never reach.
        agent = self.make_agent(
            [{  # spent only once the live turn offers a boundary
                "content": [{"type": "text", "text": "the task and its state"}],
                "stop_reason": "end_turn",
            }],
            agentic=True,
        )
        live = [
            {"role": "user", "content": "do the long task"},
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "live1", "name": "list_directory", "input": {"path": "."}}],
            },
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "live1", "content": "(empty directory)"}]},
        ]
        agent.messages = [dict(m) for m in live]
        agent.context_input = AUTO_COMPACT_INPUT_TOKENS
        with redirect_stdout(io.StringIO()) as out:
            self.assertIsNone(agent.maybe_auto_compact(Usage()))  # nothing older than the kept units
        self.assertEqual(agent.messages, live)  # nothing changed
        self.assertEqual(out.getvalue(), "")  # no warning, no note
        self.assertEqual(agent.client.bodies, [])  # no summary call was spent
        self.assertEqual(agent.context_input, AUTO_COMPACT_INPUT_TOKENS)  # the line stays crossed
        # One round trip later the same crossed line compacts for real: the
        # check never latched off within the turn.
        agent.messages.append(
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "live2", "name": "list_directory", "input": {"path": "."}}],
            }
        )
        agent.messages.append(
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "live2", "content": "(still empty)"}]}
        )
        with redirect_stdout(io.StringIO()) as out:
            self.assertTrue(agent.maybe_auto_compact(Usage()))
        self.assertIn("compacting automatically", out.getvalue())
        # The cut lands at the live turn's start: the summary replaces the task,
        # and the kept tail is the two round trips, the older one's result
        # retired by the hybrid's tail trim.
        self.assertEqual(
            agent.messages,
            [{"role": "user", "content": COMPACT_SUMMARY_NOTE + "the task and its state"}]
            + [
                live[1],
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "live1", "content": TOOL_RESULT_TRIMMED_NOTE}]},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "live2", "name": "list_directory", "input": {"path": "."}}],
                },
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "live2", "content": "(still empty)"}]},
            ],
        )
        self.assertEqual(agent.context_input, 0)  # the next request re-measures

    def test_the_trim_runs_before_every_request_of_a_live_turn(self) -> None:
        # The between-turns trim runs once at a turn's start; inside one long
        # agentic turn only the per-request trim can retire a spent result, so
        # a round trip's payload stops being repaid one window behind, not
        # only when the turn finally ends.
        agent = self.make_agent(
            [
                {"content": [{"type": "tool_use", "id": "r1", "name": "list_directory", "input": {"path": "."}}], "stop_reason": "tool_use", "usage": Usage(10_000, 10)},
                {"content": [{"type": "tool_use", "id": "r2", "name": "list_directory", "input": {"path": "."}}], "stop_reason": "tool_use", "usage": Usage(10_100, 10)},
                {"content": [{"type": "tool_use", "id": "r3", "name": "list_directory", "input": {"path": "."}}], "stop_reason": "tool_use", "usage": Usage(10_200, 10)},
                {"content": [{"type": "text", "text": "all read"}], "stop_reason": "end_turn", "usage": Usage(10_300, 20)},
            ],
            agentic=True,
        )
        agent.messages = self.make_history(1, results=True)  # one earlier completed turn
        with redirect_stdout(io.StringIO()) as out:
            agent.send("sweep the tree")
        self.assertNotIn("compacting", out.getvalue())  # the small context never triggers one
        self.assertEqual(len(agent.client.bodies), 4)
        # The completed turn's result rode along raw while the live turn was
        # too young to trim it...
        self.assertEqual(agent.client.bodies[0]["messages"][2]["content"][0]["content"], "result 1")
        self.assertEqual(agent.client.bodies[2]["messages"][2]["content"][0]["content"], "result 1")
        # ...but by the fourth request the live turn was four round trips
        # wide, so the trim retired it; the kept window's results stay raw.
        self.assertEqual(agent.client.bodies[3]["messages"][2]["content"][0]["content"], TOOL_RESULT_TRIMMED_NOTE)
        self.assertEqual(agent.client.bodies[3]["messages"][5]["content"][0]["content"], "(empty directory)")
        self.assertEqual(agent.client.bodies[3]["messages"][7]["content"][0]["content"], "(empty directory)")
        self.assertEqual(agent.client.bodies[3]["messages"][9]["content"][0]["content"], "(empty directory)")

    def test_interactive_mode_is_unchanged(self) -> None:
        # No --agentic: the same oversized context triggers nothing.
        agent = self.make_agent(
            [
                {
                    "content": [{"type": "tool_use", "id": "t1", "name": "list_directory", "input": {"path": "."}}],
                    "stop_reason": "tool_use",
                    "usage": Usage(AUTO_COMPACT_INPUT_TOKENS + 1_000, 10),
                },
                {"content": [{"type": "text", "text": "done"}], "stop_reason": "end_turn"},
            ]
        )
        agent.context_input = AUTO_COMPACT_INPUT_TOKENS
        with redirect_stdout(io.StringIO()) as out:
            agent.send("list the root")
        self.assertNotIn("compacting", out.getvalue())
        self.assertEqual(len(agent.messages), 4)
        self.assertEqual(len(agent.client.bodies), 2)  # no third (compact) call

    def test_agentic_turns_trim_older_turns_before_anything_else(self) -> None:
        # The between-turns trim runs at the top of every agentic turn: tool
        # results from before the kept window become the placeholder, the kept
        # turns' stay verbatim, and no model call is involved.
        agent = self.make_agent(
            [{"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn"}], agentic=True
        )
        agent.messages = [dict(m) for m in self.make_history(3, results=True)]
        with redirect_stdout(io.StringIO()) as out:
            agent.send("go on")
        self.assertNotIn("compacting", out.getvalue())  # the trim alone never triggers one
        self.assertEqual(agent.messages[2]["content"][0]["content"], TOOL_RESULT_TRIMMED_NOTE)  # turn 1: outside the window
        self.assertEqual(agent.messages[5]["content"][0]["content"], "result 2")  # inside the kept window
        self.assertEqual(agent.messages[8]["content"][0]["content"], "result 3")
        self.assertEqual(agent.messages[9]["content"], "go on")
        self.assertEqual(agent.messages[10]["content"][0]["text"], "ok")
        self.assertEqual(len(agent.client.bodies), 1)


if __name__ == "__main__":
    unittest.main()

"""Tests for agentic mode (--agentic): the prompt variant, the auto-approval, and
the auto-continue after a cut-off reply.

Without --agentic nothing changes: Agent's default system prompt is the shared
SYSTEM_PROMPT, loom.py wires make_approver's interactive path, and a cut-off
reply ends the turn. These tests pin that the agentic prompt differs from the
shared one by exactly the approval rule, that request_body()/compact_body()
send the agent's own prompt, that the auto-approving approver approves every
write without ever asking (even an exec-risk write, whose caution note still
prints), and that a reply the output limit cut off is resumed with the exact
/continue text, bounded by MAX_AUTO_CONTINUES.
"""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import tests.util  # noqa: F401  turns colors off, so printed text is plain

from loom import make_approver

from core.agent import Agent
from core.prompts import (
    AGENTIC_APPROVAL_RULE,
    AGENTIC_COMMAND_APPROVAL_RULE,
    COMMAND_TOOL_BULLET,
    CONTINUE_MESSAGE,
    SCREENSHOT_TOOL_BULLET,
    SYSTEM_PROMPT,
    USER_APPROVAL_RULE,
    USER_COMMAND_APPROVAL_RULE,
    _AGENTIC_GIT_RULE,
    _PROGRESS_MEMORY_RULE,
    continue_plan_note,
    plan_feedback_note,
    plan_note,
    read_only_note,
    system_prompt,
)
from core.prompts import DRIVE_NOTE

from tests.test_agent import FakeClient
from tests.util import WorkspaceTest, make_workspace


class AgenticPromptTest(unittest.TestCase):
    """The agentic variant is assembled with exactly one rule swapped.

    system_prompt() builds every shape: agentic swaps only the approval rule
    for its automatic counterpart, and the commands flag adds the run_command
    bullet and its rules. These pins keep each agentic variant one line from
    its interactive counterpart, so agentic mode rewrites nothing else.
    """

    def test_the_shared_prompt_holds_the_user_rule(self) -> None:
        # Pins the splice: if SYSTEM_PROMPT's bullet is ever reworded without
        # updating the constant, the assembled variant would stop matching and
        # agentic mode would describe the wrong approval policy.
        self.assertIn(USER_APPROVAL_RULE, SYSTEM_PROMPT)

    def test_the_agentic_variant_differs_by_exactly_the_rule_line(self) -> None:
        # The preservation guarantee for the prompt: every line but the rule is
        # carried over untouched, so agentic mode rewrites nothing else.
        shared = SYSTEM_PROMPT.split("\n")
        agentic = system_prompt(agentic=True).split("\n")
        self.assertEqual(len(shared), len(agentic))
        differing = [i for i, (a, b) in enumerate(zip(shared, agentic)) if a != b]
        self.assertEqual(differing, [shared.index(USER_APPROVAL_RULE)])
        self.assertEqual(agentic[differing[0]], AGENTIC_APPROVAL_RULE)

    def test_the_commands_pair_differs_by_exactly_the_rule_line(self) -> None:
        # With commands enabled (--agentic implies them), the same guarantee:
        # the agentic prompt differs from the interactive commands prompt by
        # the one bullet that names who approves writes and command runs.
        interactive = system_prompt(commands=True).split("\n")
        agentic = system_prompt(agentic=True, commands=True).split("\n")
        self.assertEqual(len(interactive), len(agentic))
        differing = [i for i, (a, b) in enumerate(zip(interactive, agentic)) if a != b]
        self.assertEqual(differing, [interactive.index(USER_COMMAND_APPROVAL_RULE)])
        self.assertEqual(agentic[differing[0]], AGENTIC_COMMAND_APPROVAL_RULE)
        # The agentic command rule is the one a command-enabled run sends.
        self.assertIn(AGENTIC_COMMAND_APPROVAL_RULE, agentic)
        self.assertNotIn(USER_COMMAND_APPROVAL_RULE, agentic)

    def test_the_rules_are_single_bullet_lines(self) -> None:
        # Each spliced rule is exactly one line of the "Rules of the workspace"
        # section: a bullet with no line break, or the assembly would misalign.
        for rule in (
            USER_APPROVAL_RULE,
            AGENTIC_APPROVAL_RULE,
            USER_COMMAND_APPROVAL_RULE,
            AGENTIC_COMMAND_APPROVAL_RULE,
        ):
            with self.subTest(rule=rule):
                self.assertTrue(rule.startswith("- "))
                self.assertNotIn("\n", rule)

    def test_commands_adds_the_run_command_bullet_and_rules(self) -> None:
        # The tool bullet, statelessness rule, verify bullet and reply rule all
        # join only when commands are enabled, and the no-commands prompt never
        # names run_command at all (the opener says "run commands", with a
        # space — a different string).
        self.assertNotIn(COMMAND_TOOL_BULLET, SYSTEM_PROMPT)
        self.assertNotIn("run_command", SYSTEM_PROMPT)
        for shape in (system_prompt(commands=True), system_prompt(agentic=True, commands=True)):
            with self.subTest(prompt=shape[:60]):
                self.assertIn(COMMAND_TOOL_BULLET, shape)
                self.assertIn("run_command", shape)

    def test_screenshot_adds_its_bullet_only_when_enabled(self) -> None:
        # The screenshot bullet joins only when screen capture is enabled, on
        # its own flag — a commands run does not name it, and a capture run may
        # name it with or without commands (the user can launch the program
        # themselves; watching is not an execution channel).
        self.assertNotIn(SCREENSHOT_TOOL_BULLET, SYSTEM_PROMPT)
        self.assertNotIn("screenshot", SYSTEM_PROMPT)
        for shape in (system_prompt(commands=True), system_prompt(agentic=True, commands=True)):
            with self.subTest(prompt=shape[:60]):
                self.assertNotIn("screenshot", shape)
        for shape in (
            system_prompt(screenshot=True),
            system_prompt(agentic=True, screenshot=True),
            system_prompt(commands=True, screenshot=True),
            system_prompt(agentic=True, commands=True, screenshot=True),
        ):
            with self.subTest(prompt=shape[:60]):
                self.assertIn(SCREENSHOT_TOOL_BULLET, shape)

    def test_the_git_rule_joins_only_the_agentic_commands_prompt(self) -> None:
        # Agentic mode is where the model learns its git contract: own
        # branches, never main. The interactive commands prompt stays silent
        # about it (its refusals teach it), and a no-commands run has no git
        # channel to describe.
        self.assertIn(_AGENTIC_GIT_RULE, system_prompt(agentic=True, commands=True))
        self.assertNotIn(_AGENTIC_GIT_RULE, system_prompt(commands=True))
        self.assertNotIn(_AGENTIC_GIT_RULE, SYSTEM_PROMPT)
        self.assertNotIn(_AGENTIC_GIT_RULE, system_prompt(agentic=True))

    def test_the_progress_memory_rule_joins_the_commands_prompts(self) -> None:
        # Long tasks are remembered in files: both commands-enabled shapes
        # carry the convention identically (which is what keeps the pair-pins
        # above at one differing line), and a run without commands is prompted
        # exactly as loom was.
        self.assertIn(_PROGRESS_MEMORY_RULE, system_prompt(commands=True))
        self.assertIn(_PROGRESS_MEMORY_RULE, system_prompt(agentic=True, commands=True))
        self.assertNotIn(_PROGRESS_MEMORY_RULE, SYSTEM_PROMPT)
        self.assertNotIn(_PROGRESS_MEMORY_RULE, system_prompt(agentic=True))

    def test_the_resume_frames_travel_in_messages_not_in_the_prompt(self) -> None:
        # /continue-plan and --drive prepend their frame to a message; the
        # system prompt stays a description of the session's capabilities.
        for text in (DRIVE_NOTE, continue_plan_note(True), continue_plan_note(False)):
            self.assertNotIn(text, SYSTEM_PROMPT)

    def test_the_one_line_diff_holds_through_the_screenshot_flag(self) -> None:
        # The screenshot flag only inserts a tool bullet; with it held in place
        # (same screenshot setting), agentic still differs from interactive by
        # the rule line alone — the bullet is part of both prompts then.
        for screenshot in (False, True):
            interactive = system_prompt(commands=True, screenshot=screenshot).split("\n")
            agentic = system_prompt(agentic=True, commands=True, screenshot=screenshot).split("\n")
            self.assertEqual(len(interactive), len(agentic))
            differing = [i for i, (a, b) in enumerate(zip(interactive, agentic)) if a != b]
            self.assertEqual(differing, [interactive.index(USER_COMMAND_APPROVAL_RULE)])

    def test_the_notes_name_screenshot_only_when_offered(self) -> None:
        # The disabling notes name the tools the run actually has: a session
        # without capture neither offers it at dispatch nor mentions it here.
        for note in (read_only_note, plan_note, plan_feedback_note):
            for commands in (False, True):
                for screenshot in (False, True):
                    with self.subTest(note=note.__name__, commands=commands, screenshot=screenshot):
                        text = note(commands, screenshot)
                        self.assertEqual(("screenshot" in text), screenshot)
                        self.assertTrue(text.startswith("["))

    def test_every_prompt_shape_and_note_assembles(self) -> None:
        # The assembler joins tuples; a list slipped into a splice crashed
        # loom.py at import (tuple + list is a TypeError and
        # SYSTEM_PROMPT = system_prompt() runs at module level), so this pins
        # every shape and note as the smoke test that catches such a slip at
        # test time rather than at first launch.
        for agentic in (False, True):
            for commands in (False, True):
                for screenshot in (False, True):
                    with self.subTest(agentic=agentic, commands=commands, screenshot=screenshot):
                        prompt = system_prompt(agentic=agentic, commands=commands, screenshot=screenshot)
                        self.assertTrue(prompt.startswith("You are a coding assistant"))
                        self.assertIn("## The tools", prompt)
                        self.assertIn("## Rules of the workspace", prompt)
                        self.assertIn("## Working method", prompt)
                        self.assertIn("## Replies", prompt)
        for note in (read_only_note, plan_note, plan_feedback_note):
            with self.subTest(note=note.__name__):
                self.assertTrue(note(False).startswith("["))
                self.assertTrue(note(True).startswith("["))


class AgentPromptTest(unittest.TestCase):
    """request_body() and compact_body() send the agent's own system prompt."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def make_agent(self, **overrides) -> Agent:
        kwargs = {
            # client is unused by request_body()/compact_body().
            "client": None,
            "workspace": make_workspace(self.root),
            "model": "test-model",
        }
        kwargs.update(overrides)
        return Agent(**kwargs)

    def test_the_default_prompt_is_the_shared_one(self) -> None:
        # A run without --agentic creates no Agent(system_prompt=...), so this is
        # the exact body loom has always sent. The empty prefix and tail are the
        # keep_recent=0 shape: the whole history summarized, nothing kept.
        agent = self.make_agent()
        self.assertEqual(agent.request_body()["system"], SYSTEM_PROMPT)
        self.assertEqual(agent.compact_body("note", [], [])["system"], SYSTEM_PROMPT)

    def test_the_agentic_prompt_is_used_when_given(self) -> None:
        # Both prompt-carrying bodies share the agent's system_prompt, so a
        # compact inside an agentic session describes the agentic run too.
        agent = self.make_agent(system_prompt=system_prompt(agentic=True, commands=True))
        expected = system_prompt(agentic=True, commands=True)
        self.assertEqual(agent.request_body()["system"], expected)
        self.assertEqual(agent.compact_body("note", [], [])["system"], expected)


class AgenticApprovalTest(unittest.TestCase):
    """make_approver(auto_approve=True) is the approver --agentic (and --yes) wires."""

    def test_every_write_is_approved_without_asking(self) -> None:
        approver = make_approver(auto_approve=True)
        with redirect_stdout(io.StringIO()) as out, mock.patch("builtins.input") as never:
            self.assertTrue(approver("a message", ["| a diff line"]))
            self.assertTrue(
                approver("a risky message", [], "note: this file may be executed when you run builds or tests")
            )
        self.assertFalse(never.called)
        self.assertIn("[auto-approved]", out.getvalue())
        self.assertIn("may be executed", out.getvalue())

    def test_every_command_run_is_approved_without_asking(self) -> None:
        approver = make_approver(auto_approve=True)
        with redirect_stdout(io.StringIO()) as out, mock.patch("builtins.input") as never:
            self.assertTrue(
                approver(
                    "Model wants to run a shell command (2s timeout): python tests.py",
                    [],
                    None,
                    ask="Run this command? [Y/n] ",
                )
            )
        self.assertFalse(never.called)
        self.assertIn("[auto-approved]", out.getvalue())
        self.assertIn("python tests.py", out.getvalue())


class AutoContinueTest(WorkspaceTest):
    """The agentic auto-continue: a cut-off reply resumes inside the same turn.

    The canned shape mirrors the API: a response cut off by the output limit
    carries stop_reason "max_tokens" (and the harness drops its incomplete
    tool calls from the history before continuing).
    """

    def make_agent(self, responses: list, **kwargs) -> Agent:
        return Agent(FakeClient(responses), self.ws, model="test-model", **kwargs)

    def test_a_cut_off_reply_resumes_automatically(self) -> None:
        agent = self.make_agent(
            [
                {"content": [{"type": "text", "text": "half an answer"}], "stop_reason": "max_tokens"},
                {"content": [{"type": "text", "text": "the rest of it"}], "stop_reason": "end_turn"},
            ],
            agentic=True,
        )
        with redirect_stdout(io.StringIO()) as out:
            agent.send("do the thing")
        self.assertEqual([m["role"] for m in agent.messages], ["user", "assistant", "user", "assistant"])
        self.assertEqual(agent.messages[1]["content"], [{"type": "text", "text": "half an answer"}])
        # The continued message is exactly what typing /continue would send.
        self.assertEqual(agent.messages[2]["content"], CONTINUE_MESSAGE)
        self.assertEqual(agent.messages[3]["content"][0]["text"], "the rest of it")
        self.assertIn("[continuing automatically (1/10)]", out.getvalue())

    def test_a_cut_off_tool_call_is_dropped_and_still_resumes(self) -> None:
        agent = self.make_agent(
            [
                {
                    "content": [
                        {"type": "thinking", "thinking": "starting"},
                        {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "a.txt"}},
                    ],
                    "stop_reason": "max_tokens",
                },
                {"content": [{"type": "text", "text": "done"}], "stop_reason": "end_turn"},
            ],
            agentic=True,
        )
        agent.send("go")
        # The incomplete call was dropped from the history; the rest was kept
        # and the continue still fired.
        self.assertEqual(agent.messages[1]["content"], [{"type": "thinking", "thinking": "starting"}])
        self.assertEqual(agent.messages[2]["content"], CONTINUE_MESSAGE)
        self.assertEqual(agent.messages[3]["content"][0]["text"], "done")

    def test_without_agentic_a_cut_off_reply_waits_for_the_user(self) -> None:
        client = FakeClient(
            [
                {"content": [{"type": "text", "text": "half"}], "stop_reason": "max_tokens"},
                {"content": [{"type": "text", "text": "the rest"}], "stop_reason": "end_turn"},
            ]
        )
        agent = Agent(client, self.ws, model="test-model")
        agent.send("do the thing")
        # The turn ended at the cut-off: no continue message was appended and
        # the second response was never called for.
        self.assertEqual([m["role"] for m in agent.messages], ["user", "assistant"])
        self.assertEqual(len(client.bodies), 1)

    def test_the_auto_continue_cap_stops_the_loop(self) -> None:
        cut = {"content": [{"type": "text", "text": "more"}], "stop_reason": "max_tokens"}
        client = FakeClient(
            [
                dict(cut),
                dict(cut),
                dict(cut),
                {"content": [{"type": "text", "text": "x"}], "stop_reason": "end_turn"},
            ]
        )
        agent = Agent(client, self.ws, model="test-model", agentic=True)
        with redirect_stdout(io.StringIO()) as out, mock.patch("core.agent.MAX_AUTO_CONTINUES", 2):
            agent.send("go")
        # Two automatic continues, then the third cut-off ends the turn; the
        # fourth canned response is left unconsumed.
        self.assertEqual(len(client.bodies), 3)
        self.assertEqual(
            [m["role"] for m in agent.messages],
            ["user", "assistant", "user", "assistant", "user", "assistant"],
        )
        self.assertEqual(agent.messages[2]["content"], CONTINUE_MESSAGE)
        self.assertEqual(agent.messages[4]["content"], CONTINUE_MESSAGE)
        self.assertIn("stopped after 2 automatic continues", out.getvalue())


if __name__ == "__main__":
    unittest.main()

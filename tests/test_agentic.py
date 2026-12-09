"""Tests for agentic mode (--agentic): the prompt variant, the auto-approval, and
the auto-continue after a cut-off reply — plus --agentic-long's done-announce
rule, its flag wiring, and the done-and-reset loop (run_agentic_long).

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
import re
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

import tests.util  # noqa: F401  turns colors off, so printed text is plain

from loom import (
    LOG_FILE,
    log_turn_summary,
    main,
    make_approver,
    reply_is_plan_complete,
    run_agentic_long,
)

from api.http_client import APIError
from core.agent import Agent
from core.workspace import ToolError
from core.prompts import (
    AGENTIC_APPROVAL_RULE,
    AGENTIC_COMMAND_APPROVAL_RULE,
    AGENTIC_LONG_CONTINUE_NOTE,
    COMMAND_TOOL_BULLET,
    CONTINUE_MESSAGE,
    DONE_ANNOUNCE_RULE,
    DRIVE_DONE_WORD,
    PLAN_COMPLETE_WORD,
    READ_IMAGE_TOOL_BULLET,
    SCREENSHOT_TOOL_BULLET,
    SCREENSHOT_TOOL_BULLET_IMAGES,
    SYSTEM_PROMPT,
    USER_APPROVAL_RULE,
    USER_COMMAND_APPROVAL_RULE,
    WORKER_SYSTEM_NOTE,
    _AGENTIC_GIT_RULE,
    _DELEGATE_MANDATE_BULLET,
    _DELEGATE_METHOD_BULLET,
    _PROGRESS_MEMORY_RULE,
    continue_plan_note,
    plan_feedback_note,
    plan_note,
    read_only_note,
    system_prompt,
    worker_system_prompt,
)
from core.prompts import DRIVE_NOTE
from core.session import Session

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

    def test_images_add_their_bullet_and_swap_the_screenshot_one(self) -> None:
        # The image-capable run (an Anthropic endpoint): read_image joins the
        # tool list, and a screenshot bullet swaps for the one whose capture
        # arrives as the real image. A text-only run keeps the map bullet and
        # never names read_image.
        self.assertNotIn("read_image", SYSTEM_PROMPT)
        self.assertNotIn(READ_IMAGE_TOOL_BULLET, system_prompt(screenshot=True))
        images = system_prompt(screenshot=True, images=True)
        self.assertIn(READ_IMAGE_TOOL_BULLET, images)
        self.assertIn(SCREENSHOT_TOOL_BULLET_IMAGES, images)
        self.assertNotIn(SCREENSHOT_TOOL_BULLET, images)
        # The bullet joins on its own flag too, like the others: a run without
        # screenshot still names read_image when its endpoint carries images.
        self.assertIn(READ_IMAGE_TOOL_BULLET, system_prompt(images=True))
        # worker_system_prompt follows the run's capability the same way.
        self.assertIn(READ_IMAGE_TOOL_BULLET, worker_system_prompt(images=True))
        self.assertNotIn(READ_IMAGE_TOOL_BULLET, worker_system_prompt())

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


class AgenticLongPromptTest(unittest.TestCase):
    """--agentic-long's prompt is the agentic one plus the DONE announce rule.

    The flag reuses everything --agentic assembles and adds exactly one line —
    DONE_ANNOUNCE_RULE, spliced into the working-method bullets — so the model
    learns the announcement convention (reply_is_done's DONE-as-last-line
    shape) alongside the run it is in.
    """

    def test_the_done_rule_joins_only_when_agentic_long_is_set(self) -> None:
        self.assertIn(DONE_ANNOUNCE_RULE, system_prompt(agentic=True, agentic_long=True))
        self.assertNotIn(DONE_ANNOUNCE_RULE, system_prompt(agentic=True))
        self.assertNotIn(DONE_ANNOUNCE_RULE, SYSTEM_PROMPT)

    def test_the_agentic_long_variant_differs_by_exactly_the_rule_line(self) -> None:
        # The same preservation guarantee the agentic pair-pins carry: with the
        # rule line removed, the --agentic-long prompt is byte-for-byte the
        # agentic one it runs on top of.
        agentic = system_prompt(agentic=True, commands=True)
        long = system_prompt(agentic=True, commands=True, agentic_long=True)
        stripped = "\n".join(line for line in long.split("\n") if line != DONE_ANNOUNCE_RULE)
        self.assertEqual(stripped, agentic)

    def test_the_done_rule_is_a_single_bullet_line(self) -> None:
        # One bullet of the working-method section, like every other spliced
        # rule: no line break, or the assembly would misalign the section.
        self.assertTrue(DONE_ANNOUNCE_RULE.startswith("- "))
        self.assertNotIn("\n", DONE_ANNOUNCE_RULE)
        # ...and it names both words the harness watches for off the reply's
        # last line: DONE (reset and continue) and PLAN_COMPLETE (stop).
        self.assertIn(f" {DRIVE_DONE_WORD} ", f" {DONE_ANNOUNCE_RULE} ")
        self.assertIn(f" {PLAN_COMPLETE_WORD} ", f" {DONE_ANNOUNCE_RULE} ")

    def test_the_reset_and_continue_note_is_not_in_any_prompt(self) -> None:
        # The continue message travels in a message after the /reset, never in
        # the system prompt — the prompt describes the session's capabilities.
        self.assertNotIn(AGENTIC_LONG_CONTINUE_NOTE, system_prompt(agentic=True, agentic_long=True))


class DelegatePromptTest(unittest.TestCase):
    """--delegate's prompt is its counterpart plus the two delegation bullets
    (the mandate and the mechanics), and the worker's prompt is the run's
    assembled (agentic) prompt with the worker-role note in front — the same
    preservation guarantee the other flag pairs carry."""

    def test_the_delegation_bullets_join_only_when_delegate_is_set(self) -> None:
        for bullet in (_DELEGATE_MANDATE_BULLET, _DELEGATE_METHOD_BULLET):
            self.assertIn(bullet, system_prompt(delegate=True))
            self.assertNotIn(bullet, system_prompt())
            self.assertNotIn(bullet, SYSTEM_PROMPT)

    def test_the_delegate_variant_differs_by_exactly_the_bullet_lines(self) -> None:
        base = system_prompt(agentic=True, commands=True)
        delegated = system_prompt(agentic=True, commands=True, delegate=True)
        stripped = "\n".join(
            line
            for line in delegated.split("\n")
            if line not in (_DELEGATE_MANDATE_BULLET, _DELEGATE_METHOD_BULLET)
        )
        self.assertEqual(stripped, base)

    def test_the_delegation_bullets_are_single_lines_naming_the_tool(self) -> None:
        # Bullets of the working-method section, like every other spliced rule:
        # no line break, and they open on the tool they describe.
        self.assertTrue(_DELEGATE_METHOD_BULLET.startswith("- delegate_worker("))
        self.assertNotIn("\n", _DELEGATE_METHOD_BULLET)
        self.assertTrue(_DELEGATE_MANDATE_BULLET.startswith("- delegate_worker is your ONLY"))
        self.assertNotIn("\n", _DELEGATE_MANDATE_BULLET)

    def test_the_mandate_bullet_forbids_self_implementation(self) -> None:
        # The model must not be able to rationalise doing the work itself: the
        # mandate names the forbidden acts and pre-empts the time-saver excuse.
        mandate = system_prompt(delegate=True)
        self.assertIn("Never write, edit or create files yourself", mandate)
        self.assertIn("however much faster doing it yourself would seem", mandate)
        self.assertIn("EVERY implementation task", mandate)

    def test_the_worker_prompt_is_the_run_prompt_with_the_role_note(self) -> None:
        prompt = worker_system_prompt(commands=True)
        self.assertTrue(prompt.startswith(WORKER_SYSTEM_NOTE))
        # The rest is exactly the assembled run prompt — agentic, because a
        # delegated worker runs unattended under its supervisor's --delegate.
        self.assertEqual(prompt[len(WORKER_SYSTEM_NOTE) :], "\n\n" + system_prompt(agentic=True, commands=True))
        self.assertIn(AGENTIC_COMMAND_APPROVAL_RULE, prompt)

    def test_the_worker_note_carries_the_report_contract(self) -> None:
        # The role note tells the worker what its supervisor expects back: the
        # milestone in PROGRESS.md, and the DONE word as the reply's last line.
        self.assertIn("PROGRESS.md", WORKER_SYSTEM_NOTE)
        self.assertIn(f" {DRIVE_DONE_WORD} ", f" {WORKER_SYSTEM_NOTE} ")


class PlanCompleteWordTest(unittest.TestCase):
    """reply_is_plan_complete: PLAN_COMPLETE as the reply's last line, and only
    that — the same forgiving shape reply_is_done uses for DONE."""

    def test_the_word_alone_as_the_last_line_matches(self) -> None:
        for reply in (
            "All done.\nPLAN_COMPLETE",
            "PLAN_COMPLETE",
            "plan_complete",  # case is forgiven, like DONE's
            "PLAN_COMPLETE.",  # trailing punctuation is forgiven
            "the work is finished\n\nPLAN_COMPLETE\n",  # blank tail lines are skipped
        ):
            with self.subTest(reply=reply):
                self.assertTrue(reply_is_plan_complete(reply))

    def test_any_other_ending_does_not(self) -> None:
        for reply in (
            "",
            "PLAN_COMPLETE is a word I know",  # mentioned, not announced
            "All set.\nDONE",  # DONE's meaning, not this word's
            "progress made",
        ):
            with self.subTest(reply=reply):
                self.assertFalse(reply_is_plan_complete(reply))


class AgenticLongFlagTest(unittest.TestCase):
    """main()'s argparse: --agentic-long implies --agentic and refuses its pairs.

    Both refusals happen in parser.error before any config file is read, so
    main() can be driven to them with sys.argv patched and no endpoint present.
    The --talk refusal doubles as the implication's pin: it only fires because
    the implication set args.agentic on the way past.
    """

    def run_main(self, argv: list) -> None:
        with (
            mock.patch("sys.argv", ["loom.py", *argv]),
            mock.patch("loom.style.clear_screen"),
        ):
            main()

    def test_drive_contradicts_agentic_long(self) -> None:
        with (
            self.assertRaises(SystemExit) as caught,
            redirect_stderr(io.StringIO()) as err,
        ):
            self.run_main([".", "--agentic-long", "--drive", "5"])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("drop one of them", err.getvalue())

    def test_talk_contradicts_agentic_long_because_it_implies_agentic(self) -> None:
        # The --agentic/--talk contradiction check sits after the implication,
        # so this error only fires if --agentic-long set args.agentic = True.
        with (
            self.assertRaises(SystemExit) as caught,
            redirect_stderr(io.StringIO()) as err,
        ):
            self.run_main([".", "--agentic-long", "--talk"])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("--agentic is autonomous", err.getvalue())

    def test_hours_without_agentic_long_is_refused(self) -> None:
        # The budget only bounds the --agentic-long loop, so on its own it is
        # a contradiction, refused rather than silently ignored.
        with (
            self.assertRaises(SystemExit) as caught,
            redirect_stderr(io.StringIO()) as err,
        ):
            self.run_main([".", "--hours", "2"])
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("--agentic-long", err.getvalue())

    def test_hours_must_be_a_positive_finite_number(self) -> None:
        for value in ("0", "-1", "inf", "nan"):
            with self.subTest(value=value):
                with (
                    self.assertRaises(SystemExit) as caught,
                    redirect_stderr(io.StringIO()) as err,
                ):
                    self.run_main([".", "--agentic-long", "--hours", value])
                self.assertEqual(caught.exception.code, 2)
                self.assertIn("positive, finite", err.getvalue())


class AgenticLongLoopTest(WorkspaceTest):
    """run_agentic_long: a DONE reply is answered with a /reset and a continue.

    The loop's whole contract: while the newest reply's last non-empty line is
    the DONE word, the conversation is cleared (Session.reset) and a resume
    message is submitted — the continue-plan frame with the saved plan when one
    exists, the bare continue note when nothing was saved — and the next DONE
    is answered the same way. Anything else leaves the session untouched, and
    a failed auto-turn rolls its messages back and drops to the prompt.
    """

    def make(self, responses: list, **kwargs):
        client = FakeClient(responses)
        agent = Agent(client, self.ws, model="test-model", **kwargs)
        return client, agent, Session(agent, "on")

    def done(self, text="All set.") -> dict:
        return {"content": [{"type": "text", "text": f"{text}\nDONE"}], "stop_reason": "end_turn"}

    def complete(self, text="The whole plan is finished.") -> dict:
        return {"content": [{"type": "text", "text": f"{text}\nPLAN_COMPLETE"}], "stop_reason": "end_turn"}

    def plain(self, text="progress made") -> dict:
        return {"content": [{"type": "text", "text": text}], "stop_reason": "end_turn"}

    def test_a_done_reply_triggers_reset_and_continue(self) -> None:
        # With nothing saved to quote (TEMP_DIR patched to an empty directory,
        # so build_resume_message returns None), the fallback continue note is
        # the auto-turn's whole first message, on top of a cleared history.
        client, agent, session = self.make([self.done(), self.plain()], agentic=True)
        with (
            redirect_stdout(io.StringIO()) as out,
            mock.patch("loom.TEMP_DIR", self.root / "no-temp"),
        ):
            agent.send("do the task")
            run_agentic_long(session, mock.Mock(), self.root, commands_enabled=False)
        self.assertEqual(len(client.bodies), 2)
        # The /reset cleared everything: the auto-turn's history is exactly one
        # user turn and its reply — the finished task's messages are gone.
        self.assertEqual([m["role"] for m in agent.messages], ["user", "assistant"])
        self.assertEqual(agent.messages[0]["content"], AGENTIC_LONG_CONTINUE_NOTE)
        self.assertEqual(agent.messages[1]["content"][0]["text"], "progress made")
        self.assertIn("clearing the conversation", out.getvalue())

    def test_a_saved_plan_is_quoted_into_the_continue_message(self) -> None:
        # With a plan saved in .loom-temp/plan.md, the reset's continue message
        # is the continue-plan frame plus that text, so the model can rebuild
        # the task the cleared conversation used to hold.
        plan_dir = self.root / "temp"
        plan_dir.mkdir()
        (plan_dir / "plan.md").write_text("STEP ONE: fix the bug.", encoding="utf-8")
        client, agent, session = self.make([self.done(), self.plain()], agentic=True)
        with redirect_stdout(io.StringIO()), mock.patch("loom.TEMP_DIR", plan_dir):
            agent.send("do the task")
            run_agentic_long(session, mock.Mock(), self.root, commands_enabled=False)
        message = agent.messages[0]["content"]
        self.assertTrue(message.startswith("[Continue plan"))
        self.assertIn("STEP ONE: fix the bug.", message)
        self.assertNotIn(AGENTIC_LONG_CONTINUE_NOTE, message)

    def test_every_further_done_is_answered_the_same_way(self) -> None:
        # Two DONE replies in a row: two resets, two auto-turns; the third
        # reply (no DONE) ends the loop, and its messages stay in place.
        client, agent, session = self.make(
            [self.done("first"), self.done("second"), self.plain()], agentic=True
        )
        with redirect_stdout(io.StringIO()), mock.patch("loom.TEMP_DIR", self.root / "no-temp"):
            agent.send("do the task")
            run_agentic_long(session, mock.Mock(), self.root, commands_enabled=False)
        self.assertEqual(len(client.bodies), 3)
        self.assertEqual([m["role"] for m in agent.messages], ["user", "assistant"])
        self.assertEqual(agent.messages[1]["content"][0]["text"], "progress made")

    def test_a_reply_without_done_leaves_the_session_untouched(self) -> None:
        client, agent, session = self.make([self.plain()], agentic=True)
        with redirect_stdout(io.StringIO()), mock.patch("loom.TEMP_DIR", self.root / "no-temp"):
            agent.send("do the task")
            before = list(agent.messages)
            run_agentic_long(session, mock.Mock(), self.root, commands_enabled=False)
        self.assertEqual(agent.messages, before)
        self.assertEqual(len(client.bodies), 1)

    def test_a_failed_auto_turn_rolls_back_and_stops(self) -> None:
        # The auto-turn's API failure rolls its messages back (the reset
        # already cleared the history, so the rollback empties it) and ends the
        # loop without consuming further responses.
        client, agent, session = self.make(
            [self.done(), APIError(429, "rate limited")], agentic=True
        )
        with redirect_stdout(io.StringIO()) as out, mock.patch("loom.TEMP_DIR", self.root / "no-temp"):
            agent.send("do the task")
            run_agentic_long(session, mock.Mock(), self.root, commands_enabled=False)
        self.assertEqual(agent.messages, [])
        self.assertEqual(len(client.bodies), 2)
        self.assertIn("rate limited", out.getvalue())

    def test_a_spent_hours_budget_ends_at_the_next_done(self) -> None:
        # The deadline already passed when the loop looks at the DONE: the
        # announcement is left unanswered — no reset, no continue — the
        # history the run left is intact, and the canned reply is never sent.
        client, agent, session = self.make([self.done(), self.plain()], agentic=True)
        with redirect_stdout(io.StringIO()) as out, mock.patch("loom.TEMP_DIR", self.root / "no-temp"):
            agent.send("do the task")
            before = list(agent.messages)
            run_agentic_long(
                session, mock.Mock(), self.root, commands_enabled=False, deadline=time.monotonic() - 1
            )
        self.assertEqual(agent.messages, before)
        self.assertEqual(len(client.bodies), 1)
        self.assertEqual(agent.messages[-1]["content"][0]["text"], "All set.\nDONE")
        self.assertIn("budget spent", out.getvalue())

    def test_an_unspent_hours_budget_continues_as_usual(self) -> None:
        # A deadline still in the future answers the DONE exactly like the
        # unbudgeted loop: reset, then the continue message on a cleared
        # history.
        client, agent, session = self.make([self.done(), self.plain()], agentic=True)
        with redirect_stdout(io.StringIO()), mock.patch("loom.TEMP_DIR", self.root / "no-temp"):
            agent.send("do the task")
            run_agentic_long(
                session, mock.Mock(), self.root, commands_enabled=False, deadline=time.monotonic() + 3600
            )
        self.assertEqual(len(client.bodies), 2)
        self.assertEqual([m["role"] for m in agent.messages], ["user", "assistant"])
        self.assertEqual(agent.messages[0]["content"], AGENTIC_LONG_CONTINUE_NOTE)

    def test_plan_complete_stops_the_run_without_resetting(self) -> None:
        # The model's own finish signal: the loop returns without a /reset or a
        # continue — the history the turn left is intact and no further request
        # is made.
        client, agent, session = self.make([self.complete()], agentic=True)
        with redirect_stdout(io.StringIO()) as out, mock.patch("loom.TEMP_DIR", self.root / "no-temp"):
            agent.send("do the task")
            before = list(agent.messages)
            run_agentic_long(session, mock.Mock(), self.root, commands_enabled=False)
        self.assertEqual(agent.messages, before)
        self.assertEqual(len(client.bodies), 1)
        self.assertIn("the whole plan complete", out.getvalue())

    def test_done_continues_then_plan_complete_stops(self) -> None:
        # The two words keep their separate meanings in one run: the first DONE
        # costs one reset-and-continue, and the PLAN_COMPLETE reply that
        # follows ends the loop with that turn's history in place.
        client, agent, session = self.make([self.done("stretch done"), self.complete()], agentic=True)
        with redirect_stdout(io.StringIO()) as out, mock.patch("loom.TEMP_DIR", self.root / "no-temp"):
            agent.send("do the task")
            run_agentic_long(session, mock.Mock(), self.root, commands_enabled=False)
        self.assertEqual(len(client.bodies), 3)
        self.assertEqual([m["role"] for m in agent.messages], ["user", "assistant"])
        self.assertEqual(
            agent.messages[1]["content"][0]["text"], "The whole plan is finished.\nPLAN_COMPLETE"
        )
        self.assertIn("clearing the conversation", out.getvalue())
        self.assertIn("the whole plan complete", out.getvalue())

    def test_plan_complete_is_checked_before_the_budget(self) -> None:
        # The completion check leads the loop: with the budget spent too, the
        # completion note is the one printed and the budget note never is.
        client, agent, session = self.make([self.complete()], agentic=True)
        with redirect_stdout(io.StringIO()) as out, mock.patch("loom.TEMP_DIR", self.root / "no-temp"):
            agent.send("do the task")
            run_agentic_long(
                session, mock.Mock(), self.root, commands_enabled=False, deadline=time.monotonic() - 1
            )
        self.assertIn("the whole plan complete", out.getvalue())
        self.assertNotIn("budget spent", out.getvalue())


class LogTest(WorkspaceTest):
    """--agentic-long's turn log: .loom-temp/log.txt, timestamped, never fatal.

    The log is the user's record of what each completed turn ended with —
    appended after every successful turn (the prompt loop's and each
    auto-continue's), so it outlives the loop's /reset, and it is blocked from
    the model like the paste buffer.
    """

    def make(self, responses: list, **kwargs):
        client = FakeClient(responses)
        return client, Agent(client, self.ws, model="test-model", **kwargs)

    def text_reply(self, text: str) -> dict:
        return {"content": [{"type": "text", "text": text}], "stop_reason": "end_turn"}

    def test_a_turn_summary_is_logged_under_a_timestamp(self) -> None:
        # The entry is the reply's text under a local-time stamp line; the
        # directory is created when it does not exist yet.
        temp = self.root / "temp"
        _, agent = self.make([self.text_reply("Fixed the bug and ran the tests.")])
        with redirect_stdout(io.StringIO()), mock.patch("loom.TEMP_DIR", temp):
            agent.send("go")
            log_turn_summary(agent)
        log = (temp / "log.txt").read_text(encoding="utf-8")
        self.assertRegex(log, r"^\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\]\n")
        self.assertIn("Fixed the bug and ran the tests.", log)

    def test_each_logged_turn_appends_another_entry(self) -> None:
        # Nothing is overwritten: every completed turn adds its own entry.
        temp = self.root / "temp"
        _, agent = self.make([self.text_reply("first turn"), self.text_reply("second turn")])
        with redirect_stdout(io.StringIO()), mock.patch("loom.TEMP_DIR", temp):
            agent.send("one")
            log_turn_summary(agent)
            agent.send("two")
            log_turn_summary(agent)
        log = (temp / "log.txt").read_text(encoding="utf-8")
        self.assertIn("first turn", log)
        self.assertIn("second turn", log)
        # One timestamp line per entry: appends, never overwrites.
        self.assertEqual(len(re.findall(r"^\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\]$", log, re.M)), 2)

    def test_an_empty_reply_logs_nothing(self) -> None:
        # A reply with no text (a cut-off that left only thinking) has no
        # summary worth logging: no entry, no file.
        temp = self.root / "temp"
        _, agent = self.make([{"content": [{"type": "thinking", "thinking": "hmm"}], "stop_reason": "end_turn"}])
        with redirect_stdout(io.StringIO()), mock.patch("loom.TEMP_DIR", temp):
            agent.send("go")
            log_turn_summary(agent)
        self.assertFalse((temp / "log.txt").exists())

    def test_a_failing_log_write_is_reported_not_fatal(self) -> None:
        # The log is for the user, the run is the point: a TEMP_DIR path that
        # cannot be created (an existing file) prints a note and raises nothing.
        blocker = self.root / "blocker"
        blocker.write_text("not a directory", encoding="utf-8")
        _, agent = self.make([self.text_reply("done with it")])
        with redirect_stdout(io.StringIO()) as out, mock.patch("loom.TEMP_DIR", blocker):
            agent.send("go")
            log_turn_summary(agent)  # must not raise
        self.assertIn("could not log the turn summary", out.getvalue())

    def test_the_loop_logs_every_auto_turns_summary(self) -> None:
        # run_agentic_long logs each auto-turn's reply before the next
        # iteration's /reset could clear it; the triggering turn's summary is
        # the prompt loop's job (it is not logged here).
        temp = self.root / "temp"
        client, agent = self.make(
            [self.text_reply("All set.\nDONE"), self.text_reply("progress made")], agentic=True
        )
        session = Session(agent, "on")
        with redirect_stdout(io.StringIO()), mock.patch("loom.TEMP_DIR", temp):
            agent.send("do the task")
            run_agentic_long(session, mock.Mock(), self.root, commands_enabled=False)
        log = (temp / "log.txt").read_text(encoding="utf-8")
        self.assertIn("progress made", log)
        self.assertNotIn("All set.", log)

    def test_the_log_file_is_blocked_from_the_model(self) -> None:
        # The same defense in depth as the paste buffer: a workspace given the
        # log's path as blocked refuses it — the model can neither read nor
        # plant entries in the user's record.
        blocked_ws = make_workspace(self.root, blocked=(self.root / LOG_FILE,))
        with self.assertRaises(ToolError):
            blocked_ws.resolve(LOG_FILE)


if __name__ == "__main__":
    unittest.main()

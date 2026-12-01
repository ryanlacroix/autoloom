"""Tests for the long-task helpers: the continue-plan message builder, the
drive mode's DONE stop word, and the --drive loop itself.

The builder, the saved-plan reader, and the stop word are pure. The drive loop
is the interactive loop's shape with the next message replaced by a fixed one,
so it is tested with the fake client: a reply ending in DONE ends the driving,
an API error or an interrupt rolls the turn's messages back and stops, and a
reply without the word keeps it going to the budget.
"""

import argparse
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

from api.http_client import APIError
from loom import DRIVE_DONE_WORD, build_resume_message, read_saved_plan, reply_is_done, run_drive
from core.agent import Agent
from core.prompts import DRIVE_NOTE, continue_plan_note

from tests.test_agent import FakeClient
from tests.util import WorkspaceTest


ARGS = argparse.Namespace(api_config=None, think="on")


class ReplyIsDoneTest(unittest.TestCase):
    def test_only_the_word_alone_ends_it(self) -> None:
        self.assertTrue(reply_is_done("Everything is committed.\n" + DRIVE_DONE_WORD))
        self.assertTrue(reply_is_done("\n\n" + DRIVE_DONE_WORD.lower() + "\n"))
        self.assertTrue(reply_is_done("PROGRESS.md updated\n" + DRIVE_DONE_WORD + "."))
        self.assertFalse(reply_is_done(""))
        self.assertFalse(reply_is_done("the test run is done"))
        self.assertFalse(reply_is_done("Done is not the goal here"))
        self.assertFalse(reply_is_done("half the work\none more turn needed"))


class SavePlanTest(unittest.TestCase):
    """read_saved_plan: the loom side of the planning flow's plan file."""

    def test_a_missing_or_blank_plan_file_reads_as_none(self) -> None:
        with tempfile.TemporaryDirectory() as scratch:
            with mock.patch("loom.TEMP_DIR", Path(scratch)):
                self.assertIsNone(read_saved_plan())
            (Path(scratch) / "plan.md").write_text("   \n", encoding="utf-8")
            with mock.patch("loom.TEMP_DIR", Path(scratch)):
                self.assertIsNone(read_saved_plan())

    def test_the_saved_plan_text_comes_back(self) -> None:
        with tempfile.TemporaryDirectory() as scratch:
            (Path(scratch) / "plan.md").write_text("Phase 1: the parser\n", encoding="utf-8")
            with mock.patch("loom.TEMP_DIR", Path(scratch)):
                self.assertEqual(read_saved_plan(), "Phase 1: the parser")


class ContinuePlanNoteTest(unittest.TestCase):
    """The resume frame: the git part arrives only with commands enabled."""

    def test_the_git_part_is_conditional(self) -> None:
        self.assertIn("git status", continue_plan_note(True))
        self.assertIn("git log", continue_plan_note(True))
        self.assertNotIn("git", continue_plan_note(False))

    def test_the_plan_text_is_promised_conditionally(self) -> None:
        # A resume can be built from a PROGRESS.md alone (build_resume_message
        # omits the plan section in that case), so the frame must not promise
        # quoted plan text unconditionally.
        self.assertIn("when this message carries one", continue_plan_note(True))
        self.assertIn("when this message carries one", continue_plan_note(False))


class BuildResumeMessageTest(WorkspaceTest):
    def setUp(self) -> None:
        super().setUp()
        self._plan_tmp = tempfile.TemporaryDirectory()
        self.plan_dir = Path(self._plan_tmp.name)

    def tearDown(self) -> None:
        self._plan_tmp.cleanup()
        super().tearDown()

    def message(self, plan_text: str = None, progress: str = None, roadmap: str = None):
        if plan_text:
            (self.plan_dir / "plan.md").write_text(plan_text, encoding="utf-8")
        for name, text in (("PROGRESS.md", progress), ("ROADMAP.md", roadmap)):
            if text:
                (self.root / name).write_text(text, encoding="utf-8")
        with mock.patch("loom.TEMP_DIR", self.plan_dir):
            return build_resume_message(self.root, commands=True, user_text=None, driven=False)

    def test_with_nothing_saved_continues_nothing(self) -> None:
        self.assertIsNone(self.message())

    def test_the_saved_plan_is_quoted_into_the_message(self) -> None:
        message = self.message(plan_text="Phase 1: the parser\nPhase 2: the printer\n")
        self.assertTrue(message.startswith("[Continue plan:"))
        self.assertIn("The saved plan, as it was left:", message)
        self.assertIn("Phase 2: the printer", message)
        self.assertIn("PROGRESS.md", message)  # the durable state is named, not quoted

    def test_progress_files_alone_are_enough_to_continue_from(self) -> None:
        self.assertIsNotNone(self.message(progress="two milestones done"))
        self.assertIsNotNone(self.message(roadmap="phases listed"))
        message = self.message(progress="two milestones done")
        self.assertNotIn("The saved plan, as it was left:", message)  # no plan text, none promised

    def test_the_note_names_git_only_when_commands_are_enabled(self) -> None:
        self.assertIn("git status", self.message(plan_text="the plan"))
        with tempfile.TemporaryDirectory() as bare:
            (Path(bare) / "plan.md").write_text("the plan\n", encoding="utf-8")
            with mock.patch("loom.TEMP_DIR", Path(bare)):
                message = build_resume_message(self.root, commands=False, user_text=None, driven=False)
        self.assertNotIn("git", message)

    def test_instructions_and_the_drive_note_are_appended(self) -> None:
        with mock.patch("loom.TEMP_DIR", self.plan_dir):
            plain = build_resume_message(self.root, True, None, driven=False)
            driven = build_resume_message(self.root, True, None, driven=True)
            with_instructions = build_resume_message(self.root, True, "skip phase 1", driven=False)
        self.assertNotIn(DRIVE_NOTE, plain)
        self.assertTrue(driven.endswith(DRIVE_NOTE))
        self.assertTrue(with_instructions.rstrip().endswith("skip phase 1"))
        # The drive note comes last, after the instructions, so its DONE
        # instruction is the thing the model reads last.
        with mock.patch("loom.TEMP_DIR", self.plan_dir):
            driven_and_aimed = build_resume_message(self.root, True, "only phase 2", driven=True)
        self.assertIn("only phase 2\n\n" + DRIVE_NOTE.strip(), driven_and_aimed)


class DriveLoopTest(WorkspaceTest):
    def agent(self, responses: list) -> Agent:
        client = FakeClient(responses)
        return Agent(client, self.ws, model="m"), client

    def test_a_done_reply_stops_the_driving(self) -> None:
        agent, client = self.agent(
            [
                {"content": [{"type": "text", "text": "first milestone committed"}], "stop_reason": "end_turn"},
                {"content": [{"type": "text", "text": "final commit landed\nDONE"}], "stop_reason": "end_turn"},
                {"content": [{"type": "text", "text": "never asked for"}], "stop_reason": "end_turn"},
            ]
        )
        with redirect_stdout(StringIO()) as out:
            run_drive(agent, "resume", 5, ARGS)
        self.assertEqual(len(client.bodies), 2)  # the third response is never called for
        self.assertIn("[drive: turn 1/5]", out.getvalue())
        self.assertIn("reports completion", out.getvalue())

    def test_the_turn_budget_stops_the_driving(self) -> None:
        reply = {"content": [{"type": "text", "text": "still working"}], "stop_reason": "end_turn"}
        agent, client = self.agent([dict(reply) for _ in range(3)])
        with redirect_stdout(StringIO()) as out:
            run_drive(agent, "resume", 3, ARGS)
        self.assertEqual(len(client.bodies), 3)
        self.assertIn("3 turns reached", out.getvalue())

    def test_an_api_error_stops_the_driving_and_rolls_back(self) -> None:
        agent, client = self.agent([APIError(500, "boom")])
        agent.messages = [{"role": "user", "content": "existing"}]
        with redirect_stdout(StringIO()) as out:
            run_drive(agent, "resume", 5, ARGS)
        self.assertEqual(len(client.bodies), 1)
        self.assertIn("[API error 500", out.getvalue())
        # The failed turn's message left the history again.
        self.assertEqual(agent.messages, [{"role": "user", "content": "existing"}])

    def test_an_interrupt_stops_the_driving_and_rolls_back(self) -> None:
        # KeyboardInterrupt is not an Exception, so the fake client cannot
        # raise it; agent.send itself is patched instead.
        agent = Agent(FakeClient([]), self.ws, model="m")
        with mock.patch.object(agent, "send", side_effect=KeyboardInterrupt):
            with redirect_stdout(StringIO()) as out:
                run_drive(agent, "resume", 5, ARGS)
        self.assertIn("interrupted", out.getvalue())
        self.assertEqual(agent.messages, [])


if __name__ == "__main__":
    unittest.main()

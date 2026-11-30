"""Tests for core.commands.CommandRunner: validation, denial, approval, execution.

The runner is the harness's one command-execution channel, so its tests keep
real shell use minimal: a small set of `python -c` one-liners (shell-neutral,
no quoting beyond the script itself, see py() below) exercise the run path —
exit status, output, timeout, working directory — and everything else, the
validation and the denial filter, is pinned without any process being started
(their calls raise before approval, and the approval-denial test patches
subprocess.run to fail loudly if it is ever reached).
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core.commands import (
    DEFAULT_TIMEOUT_SECONDS,
    MAX_COMMAND_CHARS,
    MAX_OUTPUT_BYTES,
    MAX_TIMEOUT_SECONDS,
    CommandRunner,
    trim_output,
)
from core.workspace import ToolError

from tests.util import approve_all, deny_all, recording_approver


def py(script: str) -> str:
    """A cross-platform command running a tiny Python script once.

    On POSIX sh the line is `python -c "script"`. On Windows the same line
    gets cmd's quote processing, whose old rule strips the first and last
    quote of any quote-initial command (mangling a script holding its own
    quotes); prefixing `cd . & ` moves the line off a quote-first start, so
    no strip applies and the quoted script reaches python whole. The bare
    `python` (no quoted path) is deliberate: it sidesteps every quoting rule
    for executable paths, and the tests are run through that same `python`.
    Scripts here use only single quotes (neither sh, inside the outer double
    quotes, nor cmd treats them specially) and no cmd metacharacters.
    """
    if os.name == "nt":
        return f'cd . & python -c "{script}"'
    return f'python -c "{script}"'


class RunnerTestCase(unittest.TestCase):
    """Base class: one fresh root and a runner over it, per test."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def runner(self) -> CommandRunner:
        return CommandRunner(self.root)

    def run(self, command: str, timeout_seconds: int = 0, approver=approve_all) -> str:
        # The default approver is approving, so the ask passes without a real
        # prompt; tests pinning the ask use a recording/denying approver.
        return self.runner().run(command, timeout_seconds, approver)


class ValidationTest(RunnerTestCase):
    """Input checks, all before any shell or approver is reached."""

    def test_empty_and_blank_commands_are_refused(self) -> None:
        check = recording_approver()
        for command in ("", "   ", "\n", None, 5):
            with self.subTest(command=command):
                with self.assertRaises(ToolError) as cm:
                    self.runner().run(command, 0, check)
                self.assertIn("command must be a non-empty string", str(cm.exception))
        self.assertEqual(check.calls, [])

    def test_a_null_byte_is_refused(self) -> None:
        with self.assertRaises(ToolError) as cm:
            self.run("echo a\x00b", approver=recording_approver(answer=True))
        self.assertIn("null byte", str(cm.exception))

    def test_an_overlong_command_is_refused(self) -> None:
        with self.assertRaises(ToolError) as cm:
            self.run("x" * (MAX_COMMAND_CHARS + 1), approver=recording_approver(answer=True))
        self.assertIn("command is too long", str(cm.exception))


class TimeoutTest(RunnerTestCase):
    def test_zero_or_absent_becomes_the_default(self) -> None:
        self.assertEqual(self.runner()._timeout(0), DEFAULT_TIMEOUT_SECONDS)
        self.assertEqual(self.runner()._timeout(None), DEFAULT_TIMEOUT_SECONDS)

    def test_a_plain_int_within_the_cap_passes_through(self) -> None:
        self.assertEqual(self.runner()._timeout(30), 30)
        self.assertEqual(self.runner()._timeout(MAX_TIMEOUT_SECONDS), MAX_TIMEOUT_SECONDS)

    def test_non_integers_and_the_cap_are_refused(self) -> None:
        for value in (True, False, 2.5, "5", -1, MAX_TIMEOUT_SECONDS + 1):
            with self.subTest(value=value):
                with self.assertRaises(ToolError):
                    self.runner()._timeout(value)


class DenialTest(RunnerTestCase):
    """The best-effort filter: refused commands never reach the approver,
    let alone a shell."""

    def test_denied_paths_are_refused_in_both_slash_spellings(self) -> None:
        check = recording_approver()
        for command in (
            "cat .git/config",
            "cat ../../.git/config",
            'python -c "open(\'.git/config\')"',
            "type config\\ollama_config.json",
            "type CONFIG/ollama_config.json",
            "cat .loom-temp/paste.txt",
        ):
            with self.subTest(command=command):
                with mock.patch("core.commands.subprocess.run", side_effect=AssertionError("must not run")):
                    with self.assertRaises(ToolError) as cm:
                        self.run(command, approver=check)
                self.assertIn("command refused", str(cm.exception))
                self.assertIn("best effort, not a sandbox", str(cm.exception))
        self.assertEqual(check.calls, [])

    def test_an_innocent_command_named_with_those_words_passes_the_filter(self) -> None:
        # The filter matches contiguous path fragments only: a command merely
        # containing these words, with no path spelling, is allowed through.
        self.assertIsNone(self.runner()._denial("git config user.name"))
        self.assertIsNone(self.runner()._denial("python -m unittest discover"))

    def test_a_denied_command_is_not_shown_for_approval(self) -> None:
        # Denial runs before approval, so the user is never asked to approve
        # something the harness will refuse anyway.
        check = recording_approver()
        with self.assertRaises(ToolError):
            self.run("cat .git/config", approver=check)
        self.assertEqual(check.calls, [])


class ApprovalTest(RunnerTestCase):
    """The ask: what the approver is shown, and that a decline runs nothing."""

    def test_a_declined_command_starts_no_process(self) -> None:
        with mock.patch("core.commands.subprocess.run", side_effect=AssertionError("must not run")):
            with self.assertRaises(ToolError) as cm:
                self.run(py("print(1)"), approver=deny_all)
        self.assertIn("the user declined this command", str(cm.exception))

    def test_the_approver_sees_the_command_and_the_ask_line(self) -> None:
        check = recording_approver()
        with self.assertRaises(ToolError):
            self.run(py("print(1)"), 45, approver=check)
        (message, diff_lines, risk_note, ask), = check.calls
        # The message names the timeout and carries the command text.
        self.assertIn("(45s timeout)", message)
        self.assertIn('python -c "print(1)"', message)
        self.assertIn("Model wants to run a shell command", message)
        # No diff, no exec-risk note, and the command question instead of the
        # write question.
        self.assertEqual(diff_lines, ())
        self.assertIsNone(risk_note)
        self.assertEqual(ask, "Run this command? [Y/n] ")

    def test_the_default_timeout_is_named_without_one(self) -> None:
        check = recording_approver()
        with self.assertRaises(ToolError):
            self.run(py("print(1)"), approver=check)
        self.assertIn(f"({DEFAULT_TIMEOUT_SECONDS}s timeout)", check.calls[0][0])


class ExecutionTest(RunnerTestCase):
    """The run path itself, through the platform shell, with real one-shot
    python processes."""

    def test_exit_0_reports_status_and_output(self) -> None:
        result = self.run(py("print(12345)"))
        self.assertTrue(result.startswith("exit status 0 ("))
        self.assertIn("12345", result)

    def test_a_nonzero_exit_status_is_reported_not_raised(self) -> None:
        # A failing test run is information the model iterates on, so the tool
        # result is a normal one, not a failed call.
        result = self.run(py("raise SystemExit(3)"))
        self.assertTrue(result.startswith("exit status 3 ("))

    def test_commands_run_in_the_workspace_root(self) -> None:
        # Statelessness from the other side: the process is placed at the root,
        # so a file written by relative path lands inside the workspace.
        self.run(py("open('marker.txt','w').write('here')"))
        self.assertTrue((self.root / "marker.txt").read_text() == "here")

    def test_a_timeout_kills_the_run_and_returns_its_partial_output(self) -> None:
        # os.write (an fd-level write) is used so the bytes are in the pipe
        # buffer before the kill: plain print() would sit in the block buffer
        # and could be lost with the killed process.
        script = "import os, time;os.write(1,b'before');time.sleep(30)"
        result = self.run(py(script), 2)
        self.assertIn("killed after the 2s timeout", result)
        self.assertIn("before", result)

    def test_line_cap_keeps_head_and_tail_with_a_note(self) -> None:
        script = "import sys;[sys.stdout.write('x'*80+chr(10)) for _ in range(1001)]"
        result = self.run(py(script), 30)
        self.assertIn("(output cut: showing the first 200 and last 200 of 1001 lines)", result)
        self.assertIn("exit status 0", result)


class TrimOutputTest(unittest.TestCase):
    """The output caps, tested as the pure function the run path calls."""

    def test_within_the_caps_returns_the_text_unchanged(self) -> None:
        self.assertEqual(trim_output(""), "")
        self.assertEqual(trim_output("one\ntwo"), "one\ntwo")
        lines = "\n".join(str(n) for n in range(400))
        self.assertEqual(trim_output(lines), lines)

    def test_the_line_cap_keeps_the_first_and_last_halves(self) -> None:
        lines = "\n".join(str(n) for n in range(1001))
        trimmed = trim_output(lines)
        self.assertIn("(output cut: showing the first 200 and last 200 of 1001 lines)", trimmed)
        self.assertTrue(trimmed.startswith("0\n1\n"))
        self.assertTrue(trimmed.endswith("999\n1000"))
        self.assertNotIn("\n400\n", trimmed)

    def test_the_byte_cap_cuts_around_one_enormous_line(self) -> None:
        trimmed = trim_output("y" * (MAX_OUTPUT_BYTES + 4_000))
        self.assertIn("32,000-byte cap", trimmed)
        self.assertLessEqual(len(trimmed.encode("utf-8")), MAX_OUTPUT_BYTES + 200)
        # Both ends survive a single-line cut, so nothing is lost twice over.
        self.assertTrue(trimmed.startswith("y"))
        self.assertIn("y", trimmed[(MAX_OUTPUT_BYTES // 2):])


if __name__ == "__main__":
    unittest.main()

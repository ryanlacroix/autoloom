"""Shared helpers for the tests: temporary workspaces and approval stubs."""

import tempfile
import unittest
from pathlib import Path

import ui.style

from core.commands import CommandRunner
from core.workspace import Workspace

# Several tests assert on painted text (diffs, warnings), and whether colors are
# on depends on the environment: a terminal turns them on, so the same run could
# pass plain and fail wrapped. paint() and friends read this flag on every call,
# so forcing it off makes the whole test process see plain strings.
ui.style.ENABLED = False


def approve_all(message: str, diff_lines: list, risk_note: str | None = None, ask: str | None = None) -> bool:
    """An approver that approves every write and command run it is asked about."""
    return True


def deny_all(message: str, diff_lines: list, risk_note: str | None = None, ask: str | None = None) -> bool:
    """An approver that declines every write and command run."""
    return False


def recording_approver(answer: bool = False):
    """An approver that records each call as (message, diff_lines, risk_note, ask).

    answer False is the useful default: the asker records what it was shown and
    then declines, so a test can pin the prompt it would have seen without the
    action happening (a command with a recorded-but-declined run starts no
    process at all).
    """
    calls: list[tuple[str, tuple, str | None, str | None]] = []

    def check(message: str, diff_lines: list, risk_note: str | None = None, ask: str | None = None) -> bool:
        calls.append((message, tuple(diff_lines), risk_note, ask))
        return answer

    check.calls = calls  # type: ignore[attr-defined]
    return check


def make_workspace(root: Path, **overrides) -> Workspace:
    """A Workspace over a temporary root whose writes are approved.

    Approval goes through this one helper, so the tests stay independent of
    how loom.py wires the interactive prompt.
    """
    kwargs = {"approver": approve_all}
    kwargs.update(overrides)
    return Workspace(root, **kwargs)


def make_command_workspace(root: Path, **overrides) -> Workspace:
    """A Workspace over a temporary root whose writes and command runs are approved,
    with the real CommandRunner wired in (loom.py's --allow-commands shape).

    Tests that must not execute anything stay on paths that refuse before a
    process can start (the denial filter, a declining approver, read-only
    messages) or patch core.commands.subprocess.run.
    """
    kwargs = {"approver": approve_all, "commands": CommandRunner(root)}
    kwargs.update(overrides)
    return Workspace(root, **kwargs)


class WorkspaceTest(unittest.TestCase):
    """Base class for tests that need a fresh workspace on disk."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.ws = make_workspace(self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

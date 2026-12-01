"""Shared helpers for the tests: temporary workspaces and approval stubs."""

import tempfile
import unittest
from pathlib import Path

import ui.style

from core.commands import CommandRunner
from core.screen import Frame, ScreenRunner
from core.workspace import ToolError, Workspace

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


def gray_frame(width: int = 100, height: int = 50, value: int = 128) -> Frame:
    """A one-shade frame for the fake capture: every pixel (value, value, value).

    Rec. 709 luminance of a gray pixel is its value, so value 128 maps to the
    ramp's middle character — one call pins several results at once.
    """
    return (width, height, bytes([value]) * (width * height * 3))


def fake_capture(frame: Frame | None = None, fail: str | None = None):
    """A screen-capture backend for tests: returns a fixed gray frame (or
    `frame` if given), records each window it was asked for, and raises
    ToolError(fail) instead when `fail` is set — every shape the runner can see.
    """
    captured: list = []

    def capture(window):
        captured.append(window)
        if fail:
            raise ToolError(fail)
        return frame if frame is not None else gray_frame()

    capture.recorded = captured  # type: ignore[attr-defined]
    return capture


def make_screen_runner(root: Path, **overrides) -> ScreenRunner:
    """A ScreenRunner over <root>/.shots with the fake capture (loom.py's
    --allow-screenshot shape, backend faked).

    Keyword overrides go to the constructor: frame= and fail= shape the fake
    backend; sleep= pins the wait without sleeping.
    """
    if "capture" in overrides:
        capture = overrides.pop("capture")
    else:
        capture = fake_capture(overrides.pop("frame", None), overrides.pop("fail", None))
    return ScreenRunner(Path(root) / ".shots", capture, **overrides)


def make_screen_workspace(root: Path, **overrides) -> Workspace:
    """A Workspace over a temporary root whose writes, command runs and screen
    captures are approved, with the ScreenRunner wired in (loom.py's
    --allow-screenshot shape, with a fake capture backend)."""
    kwargs = {"approver": approve_all, "screen": make_screen_runner(root)}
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

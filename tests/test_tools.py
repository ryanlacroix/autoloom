"""Tests for core.tools.run_tool: the dispatch allowlist and raw pass-through.

run_tool hands the model's input to the workspace untouched: coercing there
(bool("false") is True) would silently flip a tool's meaning, so the workspace
stays the one place that validates, and only the listed tools dispatch at all —
the six base tools always, run_command only once the workspace was wired
with a runner, and screenshot only once it was wired with a capture — which
are the disabled/enabled gates the tool list mirrors.
"""

import unittest

from core.tools import TOOLS, all_tools, run_tool
from core.workspace import ToolError

from tests.util import WorkspaceTest, make_command_workspace, make_screen_workspace


class RunToolTest(WorkspaceTest):
    def test_only_the_listed_tools_are_dispatched(self) -> None:
        with self.assertRaises(ToolError) as cm:
            run_tool(self.ws, "run_shell", {"path": "."})
        self.assertIn("unknown tool", str(cm.exception))
        with self.assertRaises(ToolError):
            run_tool(self.ws, "", {})
        # run_command dispatches by name, but this Workspace (make_workspace
        # wires no runner) refuses it: without commands enabled there is no
        # execution channel at all, whatever a stray call asks for.
        with self.assertRaises(ToolError) as cm:
            run_tool(self.ws, "run_command", {"command": "echo hi"})
        self.assertIn("command execution is not enabled", str(cm.exception))

    def test_run_command_dispatches_through_a_workspace_with_a_runner(self) -> None:
        ws = make_command_workspace(self.root)
        # A refused command shows the gate is open — the call reached the
        # runner and its denial filter — without any process being started.
        with self.assertRaises(ToolError) as cm:
            run_tool(ws, "run_command", {"command": "cat .git/config"})
        self.assertIn("command refused", str(cm.exception))

    def test_screenshot_refuses_without_a_capturer(self) -> None:
        # make_workspace wires no screen runner: without capture enabled there
        # is no window-watching channel at all, whatever a stray call asks for.
        with self.assertRaises(ToolError) as cm:
            run_tool(self.ws, "screenshot", {})
        self.assertIn("screen capture is not enabled", str(cm.exception))

    def test_screenshot_dispatches_through_a_workspace_with_a_capturer(self) -> None:
        ws = make_screen_workspace(self.root)
        result = run_tool(ws, "screenshot", {"window": "App"})
        # The real capture never runs in tests (the fake backend answers); the
        # dispatch reached the runner and its result names the scope it asked.
        self.assertTrue(result.startswith("window 'App' captured:"))


    def test_missing_arguments_are_validated_by_the_workspace(self) -> None:
        with self.assertRaises(ToolError) as cm:
            run_tool(self.ws, "list_directory", {})
        self.assertIn("path must be a non-empty string", str(cm.exception))
        with self.assertRaises(ToolError):
            run_tool(self.ws, "read_file", {"path": None})

    def test_search_arguments_pass_through_raw(self) -> None:
        # run_tool must not coerce: bool("yes") would silently turn
        # case-insensitivity on, so the workspace refuses the non-boolean.
        (self.root / "a.txt").write_text("alpha\n")
        with self.assertRaises(ToolError) as cm:
            run_tool(self.ws, "search", {"pattern": "alpha", "ignore_case": "yes"})
        self.assertIn("ignore_case must be boolean", str(cm.exception))
        with self.assertRaises(ToolError):
            run_tool(self.ws, "search", {"pattern": "alpha", "max_results": "5"})
        result = run_tool(self.ws, "search", {"pattern": "alpha", "ignore_case": False})
        self.assertEqual(result, "a.txt:1: alpha")


class ToolListTest(unittest.TestCase):
    """all_tools: run_command and screenshot are offered only when enabled."""

    def test_disabled_sessions_offer_no_run_command(self) -> None:
        self.assertEqual(all_tools(False), TOOLS)
        self.assertEqual([tool["name"] for tool in TOOLS],
                         ["list_directory", "read_file", "search", "write_file", "edit_file", "append_file"])

    def test_enabled_sessions_append_run_command(self) -> None:
        tools = all_tools(True)
        self.assertEqual(len(tools), len(TOOLS) + 1)
        self.assertEqual(tools[-1]["name"], "run_command")
        self.assertEqual(TOOLS, all_tools(False))  # the base list is never mutated

    def test_screenshot_appends_only_when_enabled(self) -> None:
        names = lambda tools: [tool["name"] for tool in tools]
        self.assertNotIn("screenshot", names(all_tools(False)))
        self.assertNotIn("screenshot", names(all_tools(True)))  # commands on does not imply capture
        # Capture without commands: a session can watch the screen without
        # running anything (the user launches the program, the model looks).
        self.assertEqual(names(all_tools(False, screenshot=True))[-1], "screenshot")
        self.assertEqual(names(all_tools(True, screenshot=True))[-2:], ["run_command", "screenshot"])
        self.assertEqual(TOOLS, all_tools(False))  # the base list is still never mutated

    def test_delegate_worker_appends_only_when_enabled(self) -> None:
        names = lambda tools: [tool["name"] for tool in tools]
        self.assertNotIn("delegate_worker", names(all_tools(False)))
        self.assertNotIn("delegate_worker", names(all_tools(True)))  # agentic-on does not imply delegation
        self.assertEqual(names(all_tools(False, delegate=True))[-1], "delegate_worker")
        self.assertEqual(
            names(all_tools(True, screenshot=True, delegate=True))[-3:],
            ["run_command", "screenshot", "delegate_worker"],
        )
        self.assertEqual(TOOLS, all_tools(False))  # the base list is still never mutated


if __name__ == "__main__":
    unittest.main()

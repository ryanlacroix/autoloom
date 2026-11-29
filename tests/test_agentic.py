"""Tests for agentic mode (--agentic): the prompt variant and the auto-approval.

Without --agentic nothing changes: Agent's default system prompt is the shared
SYSTEM_PROMPT, and loom.py wires make_approver's interactive path. These tests
pin that the agentic prompt differs from the shared one by exactly the approval
rule, that request_body()/compact_body() send the agent's own prompt, and that
the auto-approving approver approves every write without ever asking (even an
exec-risk write, whose caution note still prints).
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
    SYSTEM_PROMPT,
    USER_APPROVAL_RULE,
    agentic_system_prompt,
)

from tests.util import make_workspace


class AgenticPromptTest(unittest.TestCase):
    """The variant is assembled from the shared prompt with one rule swapped."""

    def test_the_shared_prompt_holds_the_user_rule(self) -> None:
        # Pins the splice: if SYSTEM_PROMPT's bullet is ever reworded without
        # updating the constant, the assembled variant would stop matching and
        # agentic mode would describe the wrong approval policy.
        self.assertIn(USER_APPROVAL_RULE, SYSTEM_PROMPT)

    def test_the_variant_differs_by_exactly_the_rule_line(self) -> None:
        # The preservation guarantee for the prompt: every line but the rule is
        # carried over untouched, so agentic mode rewrites nothing else.
        shared = SYSTEM_PROMPT.split("\n")
        agentic = agentic_system_prompt().split("\n")
        self.assertEqual(len(shared), len(agentic))
        differing = [i for i, (a, b) in enumerate(zip(shared, agentic)) if a != b]
        self.assertEqual(differing, [shared.index(USER_APPROVAL_RULE)])
        self.assertEqual(agentic[differing[0]], AGENTIC_APPROVAL_RULE)

    def test_the_rules_are_single_bullet_lines(self) -> None:
        # Each spliced rule is exactly one line of the "Rules of the workspace"
        # section: a bullet with no line break, or the assembly would misalign.
        for rule in (USER_APPROVAL_RULE, AGENTIC_APPROVAL_RULE):
            with self.subTest(rule=rule):
                self.assertTrue(rule.startswith("- "))
                self.assertNotIn("\n", rule)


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
        # the exact body loom has always sent.
        agent = self.make_agent()
        self.assertEqual(agent.request_body()["system"], SYSTEM_PROMPT)
        self.assertEqual(agent.compact_body("note")["system"], SYSTEM_PROMPT)

    def test_the_agentic_prompt_is_used_when_given(self) -> None:
        # Both prompt-carrying bodies share the agent's system_prompt, so a
        # compact inside an agentic session describes the agentic run too.
        agent = self.make_agent(system_prompt=agentic_system_prompt())
        self.assertEqual(agent.request_body()["system"], agentic_system_prompt())
        self.assertEqual(agent.compact_body("note")["system"], agentic_system_prompt())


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


if __name__ == "__main__":
    unittest.main()

"""Tests for the git guard in core.commands: the runner refuses to move,
publish or delete main, and tells the model how to work instead.

The text rules (push refspecs, branch surgery, tag deletion) are pure parser
work: _git_refusal answers before any approval or shell, so those cases patch
subprocess.run to fail loudly and nothing sneaks through. The on-main rule is
the part that needs real state, so its tests build a repository with real git
(they skip themselves where git is not on PATH) and drive the runner end to
end — proving both the refusals change nothing and the promised branch
workflow (checkout -b, commit there, merge main in) runs.
"""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core.commands import CommandRunner, _chain_segments, _git_invocation
from core.workspace import ToolError

from tests.util import approve_all, deny_all, recording_approver


class PureGuardTest(unittest.TestCase):
    """The text rules: no process runs, approval is never even reached."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.runner = CommandRunner(self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_pushes_targeting_main_are_refused(self) -> None:
        for command in (
            "git push origin main",
            "git push origin refs/heads/main",
            "git push origin HEAD:main",
            "git push origin :main",
            "git push origin :refs/heads/main",
            "git push origin +main",
            "git push origin +refs/heads/main",
            "git push origin main:main",
            "git push origin feature main",
            "git push --delete origin main",
            "git push origin --delete main",
        ):
            with self.subTest(command=command):
                refusal = self.runner._git_refusal(command)
                self.assertIsNotNone(refusal)
                self.assertIn("may not publish main", refusal)

    def test_push_all_forms_are_refused(self) -> None:
        for flag in ("--all", "--branches", "--mirror"):
            with self.subTest(flag=flag):
                refusal = self.runner._git_refusal(f"git push {flag}")
                self.assertIsNotNone(refusal)
                self.assertIn("publishes every local branch", refusal)

    def test_pushes_of_the_model_s_own_branches_pass_the_guard(self) -> None:
        # Refusals name the destination, so pushing main's history to a new
        # branch name is allowed, as is anything not aimed at main.
        for command in (
            "git push origin feature",
            "git push origin feature main-2",
            "git push origin main:feature-publish",
            "git push origin main-2",
            "git push upstream HEAD:develop",
            "git push origin v1.0",
            "git push --force origin feature",  # force-publishing one's own branch is fine
        ):
            with self.subTest(command=command):
                self.assertIsNone(self.runner._git_refusal(command))

    def test_a_bare_push_passes_the_text_rule(self) -> None:
        # A push without refspecs means the current branch: the text rule has
        # nothing to say, and the on-main state check owns it. That check
        # needs real state, so it stands in as unavailable here — the repo
        # tests below exercise its refusing side.
        with mock.patch.object(CommandRunner, "_current_branch", return_value=None):
            self.assertIsNone(self.runner._git_refusal("git push"))
            self.assertIsNone(self.runner._git_refusal("git push origin"))

    def test_branch_surgery_on_main_is_refused(self) -> None:
        for command in (
            "git branch -D main",
            "git branch -d main",
            "git branch --delete main",
            "git branch -f main HEAD",
            "git branch -m main other-name",
            "git branch -M feature main",
            "git branch --move main elsewhere",
            "git branch -d feature main",  # one deletion of many, main included
        ):
            with self.subTest(command=command):
                refusal = self.runner._git_refusal(command)
                self.assertIsNotNone(refusal)
                self.assertIn("delete, rename or force-move main", refusal)

    def test_plain_branch_creation_passes_the_guard(self) -> None:
        # The workflow the guard exists to enable: cut a branch from main.
        for command in (
            "git branch feature",
            "git branch -d feature",
            "git branch feature feature-base",
            "git checkout -b feature",
            "git checkout -b feature main",
            "git switch -c feature",
        ):
            with self.subTest(command=command):
                self.assertIsNone(self.runner._git_refusal(command))

    def test_tag_deletion_naming_main_is_refused_other_tag_work_is_not(self) -> None:
        refusal = self.runner._git_refusal("git tag -d main")
        self.assertIsNotNone(refusal)
        self.assertIn("may not delete a tag named after main", refusal)
        self.assertIsNone(self.runner._git_refusal("git tag -d v1.0"))
        self.assertIsNone(self.runner._git_refusal("git tag v1.0 main"))
        self.assertIsNone(self.runner._git_refusal("git tag --delete v1.0"))

    def test_options_before_the_subcommand_do_not_bind_it(self) -> None:
        for command in (
            "git -C sub push origin main",
            'git -c user.name="x" push origin main',
            "git --no-pager push origin main",
            "git --git-dir=elsewhere push origin main",
            "git --super-prefix sub/ push origin main",
        ):
            with self.subTest(command=command):
                refusal = self.runner._git_refusal(command)
                self.assertIsNotNone(refusal)
                self.assertIn("may not publish main", refusal)

    def test_the_invocation_parser_finds_the_subcommand_past_global_options(self) -> None:
        self.assertEqual(
            _git_invocation(["-C", "sub", "-c", "user.name=x", "push", "origin", "main"]),
            ("push", ["origin", "main"]),
        )
        self.assertEqual(_git_invocation(["--no-pager", "log", "--oneline"]), ("log", ["--oneline"]))
        self.assertEqual(_git_invocation(["--git-dir=x"]), ("", []))

    def test_chained_commands_are_checked_segment_by_segment(self) -> None:
        segments = _chain_segments("echo hi && git push origin main; echo done")
        self.assertEqual([segment[0] if segment else "" for segment in segments], ["echo", "git", "echo"])
        self.assertIsNotNone(self.runner._git_refusal("echo hi && git push origin main"))
        self.assertIsNone(self.runner._git_refusal("git push origin feature && echo done"))

    def test_non_git_commands_are_untouched(self) -> None:
        for command in (
            "python -m pytest",
            "make test",
            "gitk main",
            "echo git push origin main",  # a git word that is not an invocation
        ):
            with self.subTest(command=command):
                self.assertIsNone(self.runner._git_refusal(command))

    def test_the_refusal_precedes_approval_and_the_shell(self) -> None:
        # A refused command is never shown for approval and never reaches a
        # shell: the patch would fail the test if anything ran at all.
        check = recording_approver()
        with mock.patch("core.commands.subprocess.run", side_effect=AssertionError("must not run")):
            with self.assertRaises(ToolError) as cm:
                self.runner.run("git push origin main", 0, check)
        self.assertIn("may not publish main", str(cm.exception))
        self.assertEqual(check.calls, [])

    def test_the_denial_filter_refuses_dot_git_even_for_git_lookalikes(self) -> None:
        # The .git pre-filter runs first, so git plumbing that names .git is
        # still refused; the guard's own text rules never had to fire.
        with mock.patch("core.commands.subprocess.run", side_effect=AssertionError("must not run")):
            with self.assertRaises(ToolError) as cm:
                self.runner.run("git --git-dir=.git push origin main", 0, deny_all)
        self.assertIn("command refused", str(cm.exception))


@unittest.skipUnless(shutil.which("git"), "the on-main rule needs git on PATH")
class RepoGuardTest(unittest.TestCase):
    """The on-main rule, end to end against a real repository the tests build.

    Refused commands must change nothing (the branch, the tip), and the
    promised workflow — cut a branch, commit there, update it from main —
    must run. Only these tests execute real git; they keep to commands that
    touch nothing outside their own temporary repository.
    """

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        init = subprocess.run(
            ["git", "init", "-b", "main"], cwd=str(self.root), capture_output=True, text=True
        )
        if init.returncode != 0:  # git older than 2.28: init, then point HEAD at main
            self._git("init")
            self._git("symbolic-ref", "HEAD", "refs/heads/main")
        self._git("config", "user.email", "guard@example.com")
        self._git("config", "user.name", "Guard Test")
        self._git("commit", "--allow-empty", "-m", "base commit")
        self.runner = CommandRunner(self.root)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _git(self, *args: str) -> str:
        completed = subprocess.run(
            ["git", *args], cwd=str(self.root), check=True, capture_output=True, text=True
        )
        return completed.stdout

    def branch(self) -> str:
        return self._git("rev-parse", "--abbrev-ref", "HEAD").strip()

    def tip(self) -> str:
        return self._git("rev-parse", "HEAD").strip()

    def test_a_commit_on_main_is_refused_and_changes_nothing(self) -> None:
        before = self.tip()
        with self.assertRaises(ToolError) as cm:
            self.runner.run("git commit --allow-empty -m on-main", 0, approve_all)
        self.assertIn("git commit would move main", str(cm.exception))
        self.assertIn("checkout -b", str(cm.exception))
        self.assertEqual(self.tip(), before)
        self.assertEqual(self.branch(), "main")

    def test_the_rebase_reset_and_merge_forms_are_refused_on_main(self) -> None:
        for command in (
            "git rebase feature",
            "git reset --hard HEAD~1",
            "git merge feature --no-edit",
            "git cherry-pick main~1",
            "git pull origin feature",
        ):
            with self.subTest(command=command):
                before = self.tip()
                with self.assertRaises(ToolError) as cm:
                    self.runner.run(command, 0, approve_all)
                self.assertIn("would move main", str(cm.exception))
                self.assertEqual(self.tip(), before)

    def test_recovery_options_move_nothing_and_run(self) -> None:
        # --abort restores the pre-command state rather than moving refs, so
        # the guard stands down for it; without a rebase in progress git
        # simply answers with its own error.
        result = self.runner.run("git rebase --abort", 0, approve_all)
        self.assertIn("exit status", result)

    def test_a_bare_push_on_main_is_refused_without_running(self) -> None:
        # A push without refspecs publishes the current branch — main — so the
        # state check refuses it before a shell; no remote is even needed.
        check = recording_approver()
        with self.assertRaises(ToolError) as cm:
            self.runner.run("git push", 0, check)
        self.assertIn("would move main", str(cm.exception))
        self.assertEqual(check.calls, [])

    def test_a_push_of_an_own_branch_by_name_is_allowed_on_main(self) -> None:
        # The explicit non-main refspec is exactly what the guard exists to
        # leave alone; with no remote configured git itself answers with its
        # own error, which is the informative failed result, not a refusal.
        result = self.runner.run("git push origin feature", 0, approve_all)
        self.assertTrue(result.startswith("exit status"))

    def test_deleting_main_is_refused(self) -> None:
        with self.assertRaises(ToolError) as cm:
            self.runner.run("git branch -D main", 0, approve_all)
        self.assertIn("delete, rename or force-move main", str(cm.exception))
        self.assertEqual(self.branch(), "main")

    def test_the_promised_workflow_runs_on_its_own_branch(self) -> None:
        # Create a branch from main, commit there, and come back: the text of
        # the agentic git rule, demonstrated.
        result = self.runner.run("git checkout -b feature", 0, approve_all)
        self.assertTrue(result.startswith("exit status 0"))
        self.assertEqual(self.branch(), "feature")
        result = self.runner.run("git commit --allow-empty -m on-feature", 0, approve_all)
        self.assertTrue(result.startswith("exit status 0"))
        main_tip = self._git("rev-parse", "main").strip()
        self.assertNotEqual(self.tip(), main_tip)
        # An update from main into the feature branch is the workflow, not the
        # violation: the merge runs, and main's tip never moved.
        result = self.runner.run("git merge main --no-edit", 0, approve_all)
        self.assertTrue(result.startswith("exit status 0"))
        self.assertEqual(self.branch(), "feature")
        self.assertEqual(self._git("rev-parse", "main").strip(), main_tip)
        # Switching back to look at main is read-only work too.
        result = self.runner.run("git checkout main", 0, approve_all)
        self.assertTrue(result.startswith("exit status 0"))
        self.assertEqual(self.branch(), "main")

    def test_read_only_git_always_runs(self) -> None:
        for command in (
            "git status",
            "git log --oneline -1",
            "git branch --show-current",
            "git diff",
            "git rev-parse --abbrev-ref HEAD",
        ):
            with self.subTest(command=command):
                result = self.runner.run(command, 0, approve_all)
                self.assertTrue(result.startswith("exit status 0"))

    def test_the_guard_learns_renamed_main_branches(self) -> None:
        # --main-branch widens or replaces the protected pair: a repo checked
        # out on a branch named develop is guarded the same way as main.
        self.runner.run("git checkout -b develop", 0, approve_all)
        guarded = CommandRunner(self.root, main_branches=("develop",))
        before = self.tip()
        with self.assertRaises(ToolError) as cm:
            guarded.run("git commit --allow-empty -m x", 0, approve_all)
        self.assertIn("would move main", str(cm.exception))
        self.assertEqual(self.tip(), before)
        # The default pair no longer applies when it was replaced: a commit on
        # develop is exactly the branch-local work main itself refuses.
        self.runner.run("git commit --allow-empty -m on-develop", 0, approve_all)
        self.assertNotEqual(self.tip(), before)


if __name__ == "__main__":
    unittest.main()

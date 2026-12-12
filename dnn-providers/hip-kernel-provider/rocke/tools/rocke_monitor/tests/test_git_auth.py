# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""git's login to GitHub (rkmon_lib/git_auth.py): the monitor's own git reads GitHub with the read login, through gh's
credential helper given in the environment alone, for GitHub's addresses alone, and with a clone address that is not
GitHub's not at all; PR code never gets it (worker/pr_env.py, docker/rk_prcode.py), the jobs and the session do; and
git's words for a login GitHub did not take are read in one place, whose fix names the read login (provision's clone,
gitops' errors)."""

import contextlib
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "worker"))
sys.path.insert(0, str(ROOT / "docker"))

import pr_env  # noqa: E402
import rk_prcode  # noqa: E402

from rkmon_lib import (  # noqa: E402
    gh,
    git_auth,
    gitops,
    provision,
    secrets_registry,
    writer,
)

CFG = {"repo": "acme/widgets"}
READ = "/secrets/gh-read"
SETTINGS = ("gh", {"GH_CONFIG_DIR": READ})
ADDRESS = f"{git_auth.URL}/acme/widgets.git/"  # as git names it in its errors


def credential_keys(env: dict) -> list:
    """The credential settings ENV gives git, in order."""
    n = int(env.get("GIT_CONFIG_COUNT") or 0)
    return [
        env[f"GIT_CONFIG_KEY_{i}"]
        for i in range(n)
        if env[f"GIT_CONFIG_KEY_{i}"].startswith("credential")
    ]


class TestSettings(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(gh, "settings", return_value=SETTINGS)
        p.start()
        self.addCleanup(p.stop)

    def test_github_gets_gh_with_the_read_login_after_an_empty_helper(self):
        env = git_auth.env(CFG, {})
        self.assertEqual(env["GIT_CONFIG_COUNT"], "2")
        self.assertEqual(
            [env["GIT_CONFIG_KEY_0"], env["GIT_CONFIG_KEY_1"]],
            [f"credential.{git_auth.URL}.helper"] * 2,
        )
        self.assertEqual(env["GIT_CONFIG_VALUE_0"], "")
        helper = env["GIT_CONFIG_VALUE_1"]
        self.assertTrue(helper.startswith("!"))
        self.assertIn(f"GH_CONFIG_DIR={READ} exec gh auth git-credential", helper)
        for name in gh.TOKEN_VARS:  # gh reads none of them before the folder's login
            self.assertIn(name, helper.split(";")[0])

    def test_gh_s_own_folder_when_no_folder_is_set(self):
        self.assertIn("unset GH_CONFIG_DIR;", git_auth.helper("gh", ""))

    def test_a_clone_address_that_is_not_github_s_gets_nothing(self):
        for given in (
            "https://mirror.example.com/acme/widgets.git",
            "/srv/widgets.git",
            "https://github.com.example/x",
        ):
            with self.subTest(clone_url=given):
                self.assertEqual(git_auth.env(dict(CFG, clone_url=given), {}), {})

    def test_the_settings_already_there_are_kept_and_the_helper_given_once(self):
        base = {
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "safe.directory",
            "GIT_CONFIG_VALUE_0": "/w/repo",
        }
        once = git_auth.env(CFG, base)
        self.assertEqual(once["GIT_CONFIG_COUNT"], "3")
        self.assertEqual(
            (once["GIT_CONFIG_KEY_0"], once["GIT_CONFIG_VALUE_0"]),
            ("safe.directory", "/w/repo"),
        )
        self.assertEqual(
            git_auth.env(CFG, {**base, **once}), once
        )  # given again: the same

    def test_configure_sets_and_takes_out_only_its_own(self):
        e = {
            "PATH": "/bin",
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "a.b",
            "GIT_CONFIG_VALUE_0": "c",
        }
        git_auth.configure(CFG, e)
        self.assertEqual(credential_keys(e), [git_auth.KEY] * 2)
        git_auth.configure(CFG, e)
        self.assertEqual(e["GIT_CONFIG_COUNT"], "3")
        git_auth.configure({}, e)
        self.assertEqual(
            e,
            {
                "PATH": "/bin",
                "GIT_CONFIG_COUNT": "1",
                "GIT_CONFIG_KEY_0": "a.b",
                "GIT_CONFIG_VALUE_0": "c",
            },
        )
        e = {"PATH": "/bin"}
        git_auth.configure(CFG, e)
        git_auth.configure({}, e)
        self.assertEqual(e, {"PATH": "/bin"})

    def test_git_never_prompts_for_a_login_it_cannot_get(self):
        self.assertEqual(git_auth.env(CFG, {})["GIT_TERMINAL_PROMPT"], "0")
        self.assertEqual(git_auth.env(dict(CFG, clone_url="/srv/widgets.git"), {}), {})
        for before in ({}, {"GIT_TERMINAL_PROMPT": "1"}):
            with self.subTest(before=before):
                e = {"PATH": "/bin", **before}
                git_auth.configure(CFG, e)
                self.assertEqual(e["GIT_TERMINAL_PROMPT"], "0")
                git_auth.configure(CFG, e)
                git_auth.configure({}, e)
                self.assertEqual(e, {"PATH": "/bin", **before})

    def test_the_write_broker_s_git_gets_no_login(self):
        """In the write broker gh's folder is the write login's (gh.login_dirs): rk's git there gets no helper, from
        configure or from rk's own start (rkmon.main)."""
        e = {"PATH": "/bin", gh.BROKERED: "1"}
        self.assertEqual(git_auth.entries(CFG, e), [])
        git_auth.configure(CFG, e)
        self.assertEqual(e, {"PATH": "/bin", gh.BROKERED: "1"})
        import rkmon

        seen = []
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.dict(os.environ, {gh.BROKERED: "1"}))
            stack.enter_context(
                mock.patch.object(rkmon, "load_config", return_value=CFG)
            )
            for name in ("load", "folders"):
                stack.enter_context(
                    mock.patch.object(rkmon.config, name, return_value=CFG)
                )
            stack.enter_context(mock.patch.object(writer, "routed", return_value=None))
            stack.enter_context(mock.patch.object(gh, "configure"))
            stack.enter_context(
                mock.patch.object(
                    rkmon,
                    "run_command",
                    side_effect=lambda *a: seen.append(credential_keys(os.environ)),
                )
            )
            rkmon.main(["status"])
        self.assertEqual(seen, [[]])

    def test_configure_with_a_configuration_it_cannot_read_gives_nothing(self):
        e = {"PATH": "/bin"}
        with mock.patch.object(gh, "settings", side_effect=RuntimeError("no folders")):
            git_auth.configure(CFG, e)
        self.assertEqual(e, {"PATH": "/bin"})


class TestWhoGetsIt(unittest.TestCase):
    """The jobs and the session get it; PR code, in a runner's slot or on a host, never does."""

    def setUp(self):
        p = mock.patch.object(gh, "settings", return_value=SETTINGS)
        p.start()
        self.addCleanup(p.stop)
        self.given = {"PATH": "/bin", "LANG": "C", **git_auth.env(CFG, {})}

    def test_a_job_keeps_it(self):
        self.assertEqual(credential_keys(gh.job_env(self.given)), [git_auth.KEY] * 2)

    def test_pr_code_never_gets_it(self):
        self.assertEqual(credential_keys(pr_env.allowed(self.given)), [])
        self.assertEqual(credential_keys(pr_env.host(self.given)), [])
        for safe in ((), ("/w/wt7m",)):
            with self.subTest(safe=safe):
                env = rk_prcode.job_env(self.given, "/s/rkpr1", "rkpr1", list(safe))
                self.assertEqual(credential_keys(env), [])
                self.assertFalse([v for k, v in env.items() if "git-credential" in v])

    def test_the_session_gets_it_beside_the_read_login(self):
        from rkmon_lib import orchestrator

        env = orchestrator.logins_env(CFG)
        self.assertEqual(env["GH_CONFIG_DIR"], READ)
        self.assertEqual(credential_keys(env), [git_auth.KEY] * 2)


FAKE_GH = """#!/bin/sh
cat > /dev/null
{ echo "args=$*"; echo "dir=${GH_CONFIG_DIR:-}"; echo "token=${GH_TOKEN:-none}"; } > "$(dirname "$0")/called"
printf 'username=x-access-token\\npassword=the-read-token\\n'
"""


@unittest.skipUnless(shutil.which("git"), "no git")
class TestGitAsksGh(unittest.TestCase):
    """git itself, with the settings: GitHub's addresses are answered by gh with the read login's folder, any other
    by no one, and a helper git's own settings name is not asked for GitHub's."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = pathlib.Path(tmp.name)
        self.gh = self.d / "gh"
        self.gh.write_text(FAKE_GH)
        self.gh.chmod(0o755)
        (self.d / ".gitconfig").write_text(
            '[credential]\n\thelper = "!f() { echo username=u; echo password=from-global; }; f"\n'
        )
        with mock.patch.object(
            gh,
            "settings",
            return_value=(str(self.gh), {"GH_CONFIG_DIR": str(self.d / "read")}),
        ):
            settings = git_auth.env(CFG, {})
        self.env = {
            "PATH": os.environ["PATH"],
            "HOME": str(self.d),
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_TERMINAL_PROMPT": "0",
            "GH_TOKEN": "a-token-that-must-not-be-read",
            **settings,
        }

    def fill(self, host: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", "credential", "fill"],
            input=f"protocol=https\nhost={host}\npath=acme/widgets.git\n\n",
            env=self.env,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_github_is_answered_by_gh_with_the_read_login(self):
        p = self.fill("github.com")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("password=the-read-token", p.stdout)
        called = (self.d / "called").read_text().splitlines()
        self.assertEqual(
            called,
            ["args=auth git-credential get", f"dir={self.d / 'read'}", "token=none"],
        )

    def test_another_host_gets_the_settings_of_git_s_own_files_only(self):
        p = self.fill("example.com")
        self.assertIn("password=from-global", p.stdout)
        self.assertFalse((self.d / "called").exists())


class TestFailure(unittest.TestCase):
    def test_git_s_words_for_a_login_github_did_not_take(self):
        none, refused, sso, unseen = git_auth.CAUSES
        cases = {
            f"fatal: could not read Username for '{git_auth.URL}': terminal prompts disabled": none,
            f"remote: Invalid username or token.\nfatal: Authentication failed for '{ADDRESS}'": refused,
            f"fatal: unable to access '{ADDRESS}': The requested URL returned error: 403": sso,
            "remote: The 'acme' organization has enabled or enforced SAML SSO.": sso,
            f"remote: Repository not found.\nfatal: repository '{ADDRESS}' not found": unseen,
        }
        for text, cause in cases.items():
            with self.subTest(text=text):
                self.assertIs(git_auth.failure(text), cause)

    def test_other_failures_are_no_login_s(self):
        for text in (
            "fatal: Remote branch develop not found in upstream origin",
            "error: object abc is missing",
            "",
        ):
            with self.subTest(text=text):
                self.assertIsNone(git_auth.failure(text))

    def test_every_fix_names_the_read_login(self):
        (read,) = [
            n for n, side in secrets_registry.GH_SIDES.items() if side == gh.READ
        ]
        for cause in git_auth.CAUSES:
            with self.subTest(words=cause.words):
                self.assertIn(read, str(cause.fix("acme/widgets", {})))

    def test_provision_s_clone_names_the_read_login_not_the_repository_s_name(self):
        said = "git clone failed: fatal: could not read Username for 'https://github.com': terminal prompts disabled"
        with mock.patch.object(provision.deploy, "run", side_effect=RuntimeError(said)):
            with self.assertRaises(provision._Failed) as got:
                provision._run(
                    "clone",
                    "x not cloned",
                    [],
                    (provision.NO_REPOSITORY, provision.NO_BASE_BRANCH),
                    github="acme/widgets",
                )
        self.assertIn(git_auth.CAUSES[0].words, got.exception.row.found)
        self.assertIn("github_read", str(got.exception.row.fix))

    def test_gitops_says_which_login_failure_it_is(self):
        fake = subprocess.CompletedProcess(
            [], 128, "", "fatal: could not read Username for 'https://github.com'"
        )
        with mock.patch.object(gitops.subprocess, "run", return_value=fake):
            with self.assertRaises(gitops.GitError) as got:
                gitops.git("/nowhere", "rev-parse", "HEAD")
        self.assertIn(git_auth.CAUSES[0].words, str(got.exception))

    def test_gitops_names_no_login_of_github_s_for_another_address(self):
        said = "fatal: could not read Username for 'https://mirror.example.com': terminal prompts disabled"
        fake = subprocess.CompletedProcess([], 128, "", said)
        with mock.patch.object(gitops.subprocess, "run", return_value=fake):
            with self.assertRaises(gitops.GitError) as got:
                gitops.git("/nowhere", "fetch", "origin")
        self.assertNotIn(git_auth.NO_LOGIN.words, str(got.exception))
        self.assertIn(said, str(got.exception))

    def test_provision_s_words_for_no_repository_are_git_auth_s(self):
        for text in (
            f"fatal: repository '{ADDRESS}' not found",
            "fatal: could not read Username for 'https://mirror.example.com': terminal prompts disabled",
            "fatal: repository '/srv/widgets.git' does not exist",
            "fatal: '/srv/w' does not appear to be a git repository",
        ):
            with self.subTest(text=text):
                self.assertTrue(provision.NO_REPOSITORY.pattern.search(text))


if __name__ == "__main__":
    unittest.main()

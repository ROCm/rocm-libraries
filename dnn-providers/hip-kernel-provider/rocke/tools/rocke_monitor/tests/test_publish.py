# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
import atexit
import hashlib
import json
import os
import pathlib
import shlex
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from rkmon_lib import derived, host_guard, host_keys, one_time_move, publish

_fd, KEY = tempfile.mkstemp(
    prefix="rkmon_test_key_"
)  # the key must be set (a file that is not blank) for the team dashboard to be set up
os.write(_fd, b"not a real key\n")
os.close(_fd)
atexit.register(os.unlink, KEY)
LINE = "web.example ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIExamplePublicKeyNotReal0000000000000000"
# This deployment's mark (host_guard), and another deployment's.
MARK, OTHER = "0123456789abcdef" * 2, "fedcba9876543210" * 2
CFG = {
    "features": {"dashboards": {"team": {"enabled": True, "mode": "live"}}},
    "publish": {
        "html": {
            "host": "web.example",
            "user": "op",
            "key": KEY,
            "dest": "site/dash/index.html",
            "host_keys": [LINE],  # the web host's own key, recorded: ssh reaches it
            "mark": MARK,
        }
    },
}
# The older monitor's page, as PROOF names it (publish.keep_proof): CFG's page, on CFG's web host and login.
OLDER = {"host": "web.example", "user": "op", "dest": "site/dash/index.html"}
# What the push says when the file at the page's place is not this deployment's page, for what it found there.
THEIRS = (
    "site/dash/index.html on web.example is not this deployment's page ({}), so nothing was written "
    "there"
)


def with_html(**html) -> dict:
    """CFG with HTML over its publish.html."""
    return dict(CFG, publish={"html": dict(CFG["publish"]["html"], **html)})


class Done:
    def __init__(self, rc, err=""):
        self.returncode, self.stderr, self.stdout = rc, err, ""


def a_page(test, text: str = "<p>the page</p>") -> str:
    """A written page, the published copy in a state folder of its own that TEST removes: its path."""
    d = tempfile.TemporaryDirectory()
    test.addCleanup(d.cleanup)
    page = pathlib.Path(d.name) / "published.html"
    page.write_text(text, encoding="utf-8")
    return str(page)


class PublishTest(unittest.TestCase):
    def test_nothing_configured_pushes_nothing(self):
        calls = []
        self.assertIsNone(
            publish.html({}, "/w/x.html", run=lambda *a, **k: calls.append(a))
        )
        self.assertEqual(calls, [])

    def test_the_page_goes_to_the_configured_host_in_one_ssh_command_over_the_named_key(
        self,
    ):
        """One ssh command over the key, the page on its standard input: PUSH_SCRIPT with the destination, this
        deployment's tag, the start of any deployment's tag, the digests that prove a page this deployment's, and
        whether the older monitor's page there is its to take over (PushTest runs PUSH_SCRIPT itself).
        """
        seen = {}

        def run(cmd, **kw):
            seen["cmd"], seen["kw"] = cmd, kw
            return Done(0)

        self.assertIsNone(publish.html(CFG, a_page(self), run=run))
        cmd = seen["cmd"]
        self.assertEqual(cmd[:-2], publish.ssh_argv(CFG))
        self.assertEqual(cmd[:3], ["ssh", "-i", KEY])
        self.assertIn("BatchMode=yes", cmd)
        self.assertEqual(cmd[-2], "op@web.example")
        self.assertEqual(
            shlex.split(cmd[-1]),
            [
                "sh",
                "-c",
                publish.PUSH_SCRIPT,
                "sh",
                "site/dash/index.html",
                host_guard.page_tag(MARK),
                host_guard.PAGE_TAG_START,
                "",
                "no",
            ],
        )
        self.assertEqual(seen["kw"]["input"], b"<p>the page</p>")
        self.assertTrue(seen["kw"]["timeout"] <= 60)

    def test_a_push_or_a_read_waits_for_the_web_host_s_own_key_to_be_recorded(self):
        """While the state records no key of the web host, the only keys ssh trusts it by, a push of the page and a
        read of the requests file are refused before ssh or rsync runs, in plain words with the command that records
        one, through the check the remote GPU tests' ssh asks too (host_keys.unrecorded).
        """
        from rkmon_lib import host_keys

        ran = []
        cfg = with_html(host_keys=[], requests="site-requests.jsonl")
        with mock.patch.dict(os.environ, {"RKMON_WRAPPER": "./rkmon"}):
            why = f"the web host's own key is not recorded: {host_keys.record_fix()}"
            self.assertEqual(
                publish.html(cfg, a_page(self), run=lambda *a, **k: ran.append(a)), why
            )
            self.assertEqual(
                publish.read_requests(cfg, run=lambda *a, **k: ran.append(a)),
                ("", why),
            )
            self.assertEqual(host_keys.unrecorded(cfg, host_keys.WEB), why)
            self.assertEqual(host_keys.unrecorded(CFG, host_keys.WEB), "")
        self.assertEqual(ran, [])  # neither ssh nor rsync ran

    def test_a_failed_push_returns_its_last_error_line_and_never_raises(self):
        page = a_page(self)
        self.assertEqual(
            publish.html(
                CFG,
                page,
                run=lambda *a, **k: Done(255, "warn\nssh: timed out\n"),
            ),
            "ssh: timed out",
        )

        def boom(*a, **k):
            raise subprocess.TimeoutExpired("ssh", 45)

        self.assertTrue(publish.html(CFG, page, run=boom).startswith("TimeoutExpired"))
        self.assertFalse(
            (pathlib.Path(page).parent / publish.PUSHED).exists()
        )  # no push recorded
        self.assertTrue(
            publish.html(CFG, "/w/x.html", run=boom).startswith("FileNotFoundError")
        )  # no page to push

    def test_nothing_is_published_in_mirror_mode_or_while_stopped(self):
        """A mirror would overwrite the live monitor's team page, and a stopped monitor sends nothing out: the page is
        not pushed, the reason is said, and each change of the outcome is one journal line.
        """
        import pathlib
        from unittest import mock

        from rkmon_lib.store import Store, empty_state

        with tempfile.TemporaryDirectory() as d:
            store = Store(pathlib.Path(d))
            st = empty_state()
            pushed = []
            cfg = dict(
                CFG,
                features={"dashboards": {"team": {"enabled": True, "mode": "live"}}},
            )
            with mock.patch.object(
                publish, "html", lambda c, path: pushed.append(path)
            ):
                why = publish.team(
                    dict(cfg, mirror={"enabled": True}), st, store, "/w/x.html"
                )
                self.assertIn("this monitor is a mirror (config mirror.enabled)", why)
                st["stopped"] = {"at": "2026-01-01T00:00:00Z", "how": "stop"}
                self.assertIn("stopped", publish.team(cfg, st, store, "/w/x.html"))
                self.assertIn("stopped", publish.team(cfg, st, store, "/w/x.html"))
                self.assertEqual(pushed, [])
                st.pop("stopped")
                self.assertIsNone(publish.team(cfg, st, store, "/w/x.html"))
                self.assertIsNone(publish.team(cfg, st, store, "/w/x.html"))
                self.assertEqual(pushed, ["/w/x.html"] * 2)
                self.assertIsNone(
                    publish.team(dict(cfg, features={}), st, store, "/w/x.html")
                )  # off: nothing to say
            lines = [
                ln
                for ln in store.journal_path.read_text().splitlines()
                if " publish " in ln
            ]
            self.assertEqual(
                len(lines), 3, lines
            )  # mirror, stopped, published: once each
            self.assertTrue(lines[-1].endswith("team dashboard published"))

    def test_in_prototype_and_in_standby_the_page_is_kept_and_not_pushed(self):
        """While the team dashboard does not send, the page made after every tick is kept as the one unsent
        page item, replaced at each tick, and nothing is written to the web host; the journal says so once per change,
        in the gate's line when the page item is new, else in publish's. Once standby ends, the page goes, and no unsent
        item is sent."""
        import pathlib
        from unittest import mock

        from rkmon_lib import state_store
        from rkmon_lib.store import Store, empty_state

        with tempfile.TemporaryDirectory() as d:
            store = Store(pathlib.Path(d) / "state")
            home = pathlib.Path(d) / "home"
            st = empty_state()
            pushed = []
            proto = dict(
                CFG,
                features={
                    "dashboards": {"team": {"enabled": True, "mode": "prototype"}}
                },
            )
            with mock.patch.object(
                publish, "html", lambda c, path: pushed.append(path)
            ), mock.patch.dict(os.environ, {"RKMON_HOME": str(home)}):
                for _tick in range(2):
                    self.assertIsNone(publish.team(proto, st, store, "/w/x.html"))
                (page,) = state_store.unsent_items(store.dir)
                self.assertEqual(
                    (
                        page["type"],
                        page["for"],
                        page["file"],
                        page["content"],
                        page["why"],
                    ),
                    (
                        state_store.PAGE,
                        "the team dashboard's web host",
                        "/w/x.html",
                        "",
                        state_store.PROTOTYPE,
                    ),
                )
                state_store.set(home, "standby.on", True)
                self.assertIsNone(publish.team(CFG, st, store, "/w/x.html"))
                self.assertEqual(
                    [
                        (i["type"], i["why"])
                        for i in state_store.unsent_items(store.dir)
                    ],
                    [(state_store.PAGE, state_store.STANDBY)],
                )
                self.assertEqual(
                    len(state_store.unsent_path(store.dir).read_text().splitlines()), 1
                )  # one page item, replaced
                self.assertEqual(pushed, [])
                state_store.set(home, "standby.on", False)
                self.assertIsNone(publish.team(CFG, st, store, "/w/x.html"))
                self.assertEqual(pushed, ["/w/x.html"])
                # Back to prototype, live, and prototype again: the second time, the page item kept is the same one.
                for cfg in (proto, CFG, proto):
                    self.assertIsNone(publish.team(cfg, st, store, "/w/x.html"))
                self.assertEqual(pushed, ["/w/x.html"] * 2)
            journal = [  # (kind, text)
                ln.split(None, 2)[1:]
                for ln in store.journal_path.read_text().splitlines()
            ]
            self.assertEqual(
                [text for kind, text in journal if kind == "unsent"],
                [
                    "page push for the team dashboard's web host: not sent (the team dashboard in prototype)",
                    "page push for the team dashboard's web host: not sent (the monitor in standby)",
                    "page push for the team dashboard's web host: not sent (the team dashboard in prototype)",
                ],
            )
            published = [text for kind, text in journal if kind == "publish"]
            # Kept as a new page item, the page has the gate's line alone; kept as the same item again, publish's.
            self.assertEqual(published[:2], ["team dashboard published"] * 2)
            self.assertEqual(len(published), 3, published)
            self.assertTrue(
                published[2].startswith(
                    "team dashboard not published: UNSENT: the team dashboard's page for the team dashboard's web "
                    "host, kept as an unsent item: features.dashboards.team.mode is prototype"
                ),
                published,
            )

    def test_a_page_the_push_left_unwritten_is_kept_as_the_unsent_page_item_and_said_once(
        self,
    ):
        """When the file at the page's place is not this deployment's page (NotOurs), `team` keeps the page as the
        unsent page item, its why state_store.IN_THE_WAY and its reason what the push found there, and returns no
        reason; the journal says so once per change of the outcome, in the gate's line while the item is new.
        `refusal` gives the reason while that is the last outcome, and nothing once the page goes out again.
        """
        from rkmon_lib import state_store
        from rkmon_lib.store import Store, empty_state

        theirs = THEIRS.format("it has no mark of this deployment")
        with tempfile.TemporaryDirectory() as d:
            store = Store(pathlib.Path(d) / "state")
            st = empty_state()
            page = str(store.dir / "published.html")
            answers = [publish.NotOurs(theirs), publish.NotOurs(theirs), None]
            self.assertEqual(publish.refusal(store.dir), "")
            with mock.patch.object(publish, "html", lambda c, path: answers.pop(0)):
                for _tick in range(2):
                    self.assertIsNone(publish.team(CFG, st, store, page))
                (item,) = state_store.unsent_items(store.dir)
                self.assertEqual(
                    {k: v for k, v in item.items() if k != "at"},
                    {
                        "type": state_store.PAGE,
                        "for": publish.PAGE_FOR,
                        "content": "",
                        "file": page,
                        "feature": "dashboards.team",
                        "why": state_store.IN_THE_WAY,
                        "reason": theirs,
                    },
                )
                self.assertEqual(publish.refusal(store.dir), theirs)
                self.assertIsNone(publish.team(CFG, st, store, page))
                self.assertEqual(publish.refusal(store.dir), "")
            journal = [
                ln.split(None, 2)[1:]
                for ln in store.journal_path.read_text().splitlines()
            ]
            self.assertEqual(
                [line for line in journal if line[0] in ("unsent", "publish")],
                [
                    [
                        "unsent",
                        f"page push for the team dashboard's web host: not sent ({theirs})",
                    ],
                    ["publish", "team dashboard published"],
                ],
            )

    def test_served_here_the_page_is_served_in_prototype(self):
        """Served by this monitor, the page leaves no machine: it is made and served in prototype as in live, and kept
        as no unsent item."""
        import pathlib

        from rkmon_lib import state_store
        from rkmon_lib.store import Store, empty_state

        with tempfile.TemporaryDirectory() as d:
            store = Store(pathlib.Path(d) / "state")
            page = store.dir / "published.html"
            page.write_text("<html>the page</html>", encoding="utf-8")
            cfg = {
                "features": {
                    "dashboards": {"team": {"enabled": True, "mode": "prototype"}}
                },
                "team_dashboard": {"mode": "serve"},
            }
            self.assertIsNone(publish.team(cfg, empty_state(), store, str(page)))
            self.assertEqual(
                (publish.site_dir(store.dir) / "index.html").read_text(
                    encoding="utf-8"
                ),
                "<html>the page</html>",
            )
            self.assertEqual(state_store.unsent_items(store.dir), [])

    def test_served_here_the_page_and_the_outcome_are_written_whole(self):
        """Served by this monitor, the page is written whole at 644 and the publish outcome at the state's shared mode,
        whatever the umask, with nothing left beside either."""
        from rkmon_lib import paths
        from rkmon_lib.store import Store, empty_state

        umask = os.umask(0o077)
        self.addCleanup(os.umask, umask)
        with tempfile.TemporaryDirectory() as d:
            store = Store(pathlib.Path(d) / "state")
            page = store.dir / "published.html"
            page.write_text("<html>the page</html>", encoding="utf-8")
            cfg = {
                "features": {"dashboards": {"team": {"enabled": True, "mode": "live"}}},
                "team_dashboard": {"mode": "serve"},
            }
            self.assertIsNone(publish.team(cfg, empty_state(), store, str(page)))
            site = publish.site_dir(store.dir)
            self.assertEqual([p.name for p in site.iterdir()], ["index.html"])
            self.assertEqual(stat.S_IMODE((site / "index.html").stat().st_mode), 0o644)
            outcome = store.dir / publish.STATUS
            self.assertEqual(outcome.read_text(encoding="utf-8"), "published\n")
            self.assertEqual(
                stat.S_IMODE(outcome.stat().st_mode),
                paths.worker_module("perms").SHARED_FILE_MODE,
            )
            self.assertEqual(
                sorted(p.name for p in store.dir.iterdir() if p.is_file()),
                sorted([page.name, outcome.name, store.journal_path.name]),
            )  # files only: the store makes folders of its own

    def test_priority_requests_are_read_back_over_the_same_key(self):
        """Other teams' requests from the published page wait for the operator's OK."""
        cfg = {
            "features": {"dashboards": {"team": {"enabled": True, "mode": "live"}}},
            "publish": {
                "html": dict(
                    CFG["publish"]["html"],
                    requests="rocke-monitor/requests/priority_requests.jsonl",
                )
            },
        }
        seen = {}

        def run(cmd, **kw):
            seen["cmd"] = cmd
            return Done(0)

        self.assertIsNone(publish.pull_requests(cfg, "/w/r.jsonl", run=run))
        self.assertEqual(
            seen["cmd"][-2:],
            [
                "op@web.example:rocke-monitor/requests/priority_requests.jsonl",
                "/w/r.jsonl",
            ],
        )
        self.assertIn("BatchMode=yes", seen["cmd"][seen["cmd"].index("-e") + 1])
        # Nobody has asked yet: no file there, and no error.
        missing = (
            'rsync: [sender] link_stat "/home/op/rocke-monitor/requests/priority_requests.jsonl" failed: '
            "No such file or directory (2)\nrsync error: some files/attrs were not transferred (see previous errors) "
            "(code 23)"
        )
        self.assertIsNone(
            publish.pull_requests(
                cfg, "/w/r.jsonl", run=lambda *a, **k: Done(23, missing)
            )
        )
        # A missing key is an error, though its message says "No such file or directory" too.
        nokey = "Warning: Identity file /k not accessible: No such file or directory.\nPermission denied (publickey)."
        self.assertEqual(
            publish.pull_requests(
                cfg, "/w/r.jsonl", run=lambda *a, **k: Done(255, nokey)
            ),
            "Permission denied (publickey).",
        )
        calls = []  # not configured: nothing read
        self.assertIsNone(
            publish.pull_requests(
                CFG, "/w/r.jsonl", run=lambda *a, **k: calls.append(a)
            )
        )
        # In prototype the page is not on the web host: its requests file is not read (they are taken in where the
        # page is served).
        proto = dict(
            cfg,
            features={"dashboards": {"team": {"enabled": True, "mode": "prototype"}}},
        )
        self.assertIsNone(
            publish.pull_requests(
                proto, "/w/r.jsonl", run=lambda *a, **k: calls.append(a)
            )
        )
        self.assertEqual(calls, [])

    def test_a_broken_pipe_names_the_cause_printed_before_it(self):
        """A broken pipe names the cause rsync printed before it, never only "rsync: [Receiver] write error: Broken
        pipe (32)"."""
        cfg = {
            "features": {"dashboards": {"team": {"enabled": True, "mode": "live"}}},
            "publish": {
                "html": dict(
                    CFG["publish"]["html"],
                    requests="rocke-monitor/requests/priority_requests.jsonl",
                )
            },
        }
        pipe = "rsync: [Receiver] write error: Broken pipe (32)"
        err = f"rrsync error: sending files is disabled\n{pipe}\n"
        self.assertEqual(
            publish.pull_requests(cfg, "/w/r.jsonl", run=lambda *a, **k: Done(12, err)),
            f"rrsync error: sending files is disabled ({pipe})",
        )
        self.assertEqual(
            publish.pull_requests(
                cfg, "/w/r.jsonl", run=lambda *a, **k: Done(12, pipe)
            ),
            pipe,
        )


class WebHost:
    """The team dashboard's web host, faked with no network: each ssh command runs as sshd hands it to the login's
    shell, `sh -c` in the login's home HOME (a temporary folder), the page on its standard input. Each command is in
    `calls`."""

    def __init__(self, home: pathlib.Path):
        self.home, self.calls = home, []

    def __call__(self, cmd, input=None, capture_output=False, timeout=None, **kw):
        if cmd[0] != "ssh":
            raise AssertionError(cmd)
        self.calls.append(cmd)
        return subprocess.run(
            ["sh", "-c", cmd[-1]],
            cwd=self.home,
            input=input,
            capture_output=True,
            timeout=timeout,
        )


class PushTest(unittest.TestCase):
    """The push writes the page where nothing is, or over this deployment's page alone: PUSH_SCRIPT, run here by sh
    as the web host's login runs it. Any other file at the page's place stays as it is, and the push says what it
    found there (NotOurs). Nothing on the web host is ever removed."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = pathlib.Path(tmp.name)
        self.state = (
            d / "state"
        )  # the monitor's state folder: the published copy and the push's records
        self.state.mkdir()
        self.page = self.state / "published.html"
        self.page.write_text(
            f"<head>{host_guard.page_tag(MARK)}</head><p>the page</p>", encoding="utf-8"
        )
        self.home = d / "web-home"  # the web host login's home
        (self.home / "site" / "dash").mkdir(parents=True)
        self.dest = self.home / "site" / "dash" / "index.html"
        self.web = WebHost(self.home)

    def push(self, cfg=CFG):
        return publish.push_page(
            cfg, str(self.page), run=self.web, state_dir=self.state
        )

    def there(self) -> dict:
        """Everything under the login's home: each path, and a file's bytes and mode (a link's target, a folder's
        None)."""
        out = {}
        for p in sorted(self.home.rglob("*")):
            key = str(p.relative_to(self.home))
            if p.is_symlink():
                out[key] = ("link", os.readlink(p))
            elif p.is_file():
                out[key] = (p.read_bytes(), stat.S_IMODE(p.stat().st_mode))
            else:
                out[key] = None
        return out

    def proof(self, **fields) -> None:
        """PROOF in the state folder, as keep_proof writes it: FIELDS over none."""
        from rkmon_lib import state_store

        state_store.write_file(
            self.state / publish.PROOF,
            dict({"earlier": "", "older_page": None}, **fields),
        )

    def grants(self) -> list:
        """GRANT of each push so far, as PUSH_SCRIPT gets it ("yes" or "no")."""
        return [shlex.split(cmd[-1])[8] for cmd in self.web.calls]

    def test_where_nothing_is_the_page_is_written_whole_at_644(self):
        umask = os.umask(0o077)
        self.addCleanup(os.umask, umask)
        self.assertIsNone(self.push())
        self.assertEqual(self.dest.read_bytes(), self.page.read_bytes())
        self.assertEqual(stat.S_IMODE(self.dest.stat().st_mode), 0o644)
        self.assertEqual(
            [p.name for p in self.dest.parent.iterdir()], ["index.html"]
        )  # nothing left beside it
        self.assertEqual(
            (self.state / publish.PUSHED).read_text(),
            hashlib.sha256(self.page.read_bytes()).hexdigest() + "\n",
        )
        (cmd,) = self.web.calls
        self.assertEqual(cmd[:-1], [*publish.ssh_argv(CFG), "op@web.example"])

    def test_this_deployment_s_page_is_written_over(self):
        """A file there that carries this deployment's mark is its page; so is one whose bytes are those of the page
        it last pushed (PUSHED), the mark or none."""
        self.dest.write_text(
            f"<head>{host_guard.page_tag(MARK)}</head><p>an earlier page</p>"
        )
        self.assertIsNone(self.push())
        self.assertEqual(self.dest.read_bytes(), self.page.read_bytes())
        unmarked = with_html(mark="")
        for text in ("<p>a page without the mark</p>", "<p>the next page</p>"):
            self.page.write_text(text)
            self.assertIsNone(self.push(unmarked))
            self.assertEqual(self.dest.read_text(), text)
        self.assertEqual([p.name for p in self.dest.parent.iterdir()], ["index.html"])

    def test_any_other_file_stays_as_it_is(self):
        """A file with no mark of this deployment, another deployment's page, a link or a folder at the page's place:
        nothing is written there or beside it, nothing is removed and no record is kept; the push says what it found,
        and the writer exits NOT_OURS for it."""
        (self.home / "elsewhere.html").write_text("<p>a page elsewhere</p>")
        cases = (
            (
                lambda: self.dest.write_text("<p>their page</p>"),
                "it has no mark of this deployment",
            ),
            (
                lambda: self.dest.write_text(
                    f"<head>{host_guard.page_tag(OTHER)}</head><p>their page</p>"
                ),
                "it carries the mark of another deployment",
            ),
            (
                lambda: self.dest.symlink_to(self.home / "elsewhere.html"),
                "it is a symbolic link",
            ),
            (
                lambda: self.dest.symlink_to(self.home / "nothing-here.html"),
                "it is a symbolic link",
            ),
            (lambda: self.dest.mkdir(), "it is not a file"),
        )
        for make, found in cases:
            with self.subTest(found=found):
                make()
                before = self.there()
                why = self.push()
                self.assertIsInstance(why, publish.NotOurs)
                self.assertEqual(why, THEIRS.format(found))
                self.assertEqual(self.there(), before)
                self.assertFalse((self.state / publish.PUSHED).exists())
                (
                    self.dest.rmdir
                    if self.dest.is_dir() and not self.dest.is_symlink()
                    else self.dest.unlink
                )()

    def test_the_older_monitor_s_page_is_taken_over_with_the_first_push_alone(self):
        """The page the moved config.json named (PROOF's older_page: its web host, in any case, login and place) is
        this deployment's to write over with its first push, when it is this page and carries no mark; once a push has
        succeeded, PROOF names it no longer.
        """
        self.dest.write_text("<p>the older monitor's page</p>")
        self.proof(older_page=dict(OLDER, host="WEB.example"))
        self.assertIsNone(self.push())
        self.assertEqual(self.dest.read_bytes(), self.page.read_bytes())
        self.assertEqual(
            json.loads((self.state / publish.PROOF).read_text()),
            {"earlier": "", "older_page": None},
        )
        self.dest.write_text("<p>a page someone put there since</p>")
        self.assertIsInstance(self.push(), publish.NotOurs)
        self.assertEqual(self.dest.read_text(), "<p>a page someone put there since</p>")
        self.assertEqual(self.grants(), ["yes", "no"])

    def test_a_marked_file_at_the_older_monitor_s_place_stays(self):
        """The older monitor's page is granted while it carries no mark: a file there with another deployment's mark
        stays as it is, nothing is recorded, and PROOF names the place still."""
        self.proof(older_page=OLDER)
        self.dest.write_text(
            f"<head>{host_guard.page_tag(OTHER)}</head><p>their page</p>"
        )
        before = self.there()
        why = self.push()
        self.assertIsInstance(why, publish.NotOurs)
        self.assertEqual(
            why, THEIRS.format("it carries the mark of another deployment")
        )
        self.assertEqual(self.there(), before)
        self.assertFalse((self.state / publish.PUSHED).exists())
        self.assertEqual(self.grants(), ["yes"])
        self.assertEqual(
            publish._proof(self.state)["older_page"], publish.Page(**OLDER)
        )

    @unittest.skipIf(os.geteuid() == 0, "root reads every file")
    def test_a_file_the_login_cannot_read_at_the_older_monitor_s_place_stays(self):
        """Whether a file carries a mark is known only when the login reads it: one it cannot read is never granted."""
        self.proof(older_page=OLDER)
        self.dest.write_text("<p>a page the login cannot read</p>")
        self.dest.chmod(0)
        try:
            why = self.push()
        finally:
            self.dest.chmod(0o644)
        self.assertEqual(why, THEIRS.format("it has no mark of this deployment"))
        self.assertEqual(self.dest.read_text(), "<p>a page the login cannot read</p>")
        self.assertFalse((self.state / publish.PUSHED).exists())

    def test_the_older_monitor_s_place_on_another_web_host_or_login_is_not_granted(
        self,
    ):
        """PROOF's older_page grants the page at its place on the web host and login it names alone: the same place on
        another web host, or as another login, stays as it is; so does it for an older_page that names the place
        alone."""
        self.dest.write_text("<p>a page with no mark</p>")
        before = self.there()
        for older in (
            dict(OLDER, host="other.example"),
            dict(OLDER, user="someone"),
            OLDER["dest"],
        ):
            with self.subTest(older=older):
                self.proof(older_page=older)
                why = self.push()
                self.assertEqual(
                    why, THEIRS.format("it has no mark of this deployment")
                )
                self.assertEqual(self.there(), before)
                self.assertFalse((self.state / publish.PUSHED).exists())
        self.assertEqual(self.grants(), ["no"] * 3)

    def test_the_site_folder_s_page_pushed_without_the_mark_is_written_over_and_the_older_page_never(
        self,
    ):
        """A deployment moved from an older install, whose earlier code pushed the page without the mark to the site
        folder's own page (site/index.html, at the root of the port), while the older monitor's page (one folder down,
        the moved config.json's publish.html.dest) now holds a forward page its operator put there: after the update,
        the push writes over the site folder's page, proven by the copy the earlier code last wrote (PROOF's earlier,
        kept before this code first writes the copy), and never writes, or removes, the forward page.
        """
        cfg = with_html(dest="site/index.html")
        earlier = b"<p>the page as the earlier code wrote it</p>"
        self.page.write_bytes(earlier)
        site_page = self.home / "site" / "index.html"
        site_page.write_bytes(earlier)  # the earlier code's last push
        forward = "<p>the team dashboard moved one folder up</p>"
        self.dest.write_text(forward)
        with mock.patch.object(
            one_time_move, "older_page", lambda home: publish.Page(**OLDER)
        ):
            publish.keep_proof(cfg, self.page)
        for tick in range(2):
            self.page.write_text(f"<head>{host_guard.page_tag(MARK)}</head>{tick}")
            self.assertIsNone(self.push(cfg))
            self.assertEqual(site_page.read_bytes(), self.page.read_bytes())
        self.assertEqual(self.dest.read_text(), forward)
        self.assertEqual(
            [shlex.split(cmd[-1])[4] for cmd in self.web.calls], ["site/index.html"] * 2
        )
        self.assertIsNone(publish._proof(self.state)["older_page"])

    def test_a_failed_push_keeps_no_record(self):
        self.proof(older_page=OLDER)
        (
            self.home / "site" / "dash"
        ).rmdir()  # no site folder: the page cannot be written beside its place
        why = self.push()
        self.assertTrue(why and not isinstance(why, publish.NotOurs), why)
        self.assertFalse((self.state / publish.PUSHED).exists())
        self.assertEqual(
            publish._proof(self.state)["older_page"], publish.Page(**OLDER)
        )


class ProofTest(unittest.TestCase):
    """What proves a file at the page's place this deployment's page, kept in the state folder beside the published
    copy (publish.keep_proof), once, before this code first writes the copy over, while the page goes to a web host.
    """

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.state = pathlib.Path(tmp.name) / "state"
        self.state.mkdir()
        self.pub = self.state / "published.html"

    def kept(self) -> dict:
        return json.loads((self.state / publish.PROOF).read_text())

    def test_the_earlier_copy_and_the_older_monitor_s_page_are_kept_once(self):
        self.pub.write_text("<p>the copy the earlier code wrote</p>")
        earlier = hashlib.sha256(b"<p>the copy the earlier code wrote</p>").hexdigest()
        older = dict(OLDER, dest="site/older/index.html")
        with mock.patch.object(
            one_time_move, "older_page", lambda home: publish.Page(**older)
        ):
            publish.keep_proof(CFG, self.pub)
            self.assertEqual(self.kept(), {"earlier": earlier, "older_page": older})
            self.pub.write_text("<p>a copy made since, never pushed</p>")
            publish.keep_proof(CFG, self.pub)
        self.assertEqual(self.kept()["earlier"], earlier)

    def test_a_deployment_with_no_earlier_copy_proves_none(self):
        with mock.patch.object(one_time_move, "older_page", lambda home: None):
            publish.keep_proof(CFG, self.pub)
        self.assertEqual(self.kept(), {"earlier": "", "older_page": None})

    def test_nothing_is_kept_once_a_push_is_recorded_or_while_the_page_goes_to_no_web_host(
        self,
    ):
        self.pub.write_text("<p>a copy</p>")
        for cfg in (
            dict(CFG, team_dashboard={"mode": "serve"}),
            dict(CFG, features={}),
            with_html(host=""),
        ):
            publish.keep_proof(cfg, self.pub)
        self.assertFalse((self.state / publish.PROOF).exists())
        (self.state / publish.PUSHED).write_text("0" * 64 + "\n")
        publish.keep_proof(CFG, self.pub)
        self.assertFalse((self.state / publish.PROOF).exists())


class MarkTest(unittest.TestCase):
    """The mark the published copy carries (publish.page_mark): the configuration's; made the first time the page goes
    out, never while it is held."""

    def test_made_once_the_first_time_the_page_goes_out(self):
        from rkmon_lib import registry, state_store

        unmarked = with_html(mark="")
        proto = dict(
            unmarked,
            features={"dashboards": {"team": {"enabled": True, "mode": "prototype"}}},
        )
        with tempfile.TemporaryDirectory() as home, mock.patch.dict(
            os.environ, {"RKMON_HOME": home}
        ):
            self.assertEqual(publish.page_mark(proto), "")  # held: no mark is made
            self.assertFalse(state_store.path(home).exists())
            mark = publish.page_mark(unmarked)
            self.assertRegex(mark, r"^[0-9a-f]{32}$")
            self.assertEqual(publish.page_mark(unmarked), mark)
            self.assertEqual(registry.get(state_store.read(home), host_guard.KEY), mark)
            self.assertEqual(publish.page_mark(CFG), MARK)  # the configuration's
            self.assertEqual(
                publish.page_mark(dict(CFG, team_dashboard={"mode": "serve"})), ""
            )  # served here: no web host


class DoctorTest(unittest.TestCase):
    """rk doctor's row of the team dashboard's page: a FAIL, with the two ways forward, while the last push left the
    file at the page's place as it was; nothing otherwise."""

    def test_the_doctor_says_what_the_push_found_and_the_two_ways_forward(self):
        from rkmon_lib import doctor
        from rkmon_lib.store import Store, empty_state

        theirs = THEIRS.format("it has no mark of this deployment")
        env = {"RKMON_WRAPPER": "./rkmon", "RKMON_CONTAINER": ""}
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, env):
            store = Store(pathlib.Path(d) / "state")
            page = str(store.dir / "published.html")
            self.assertEqual(doctor.page_checks(CFG, env, store.dir), [])
            with mock.patch.object(
                publish, "html", lambda c, path: publish.NotOurs(theirs)
            ):
                publish.team(CFG, empty_state(), store, page)
            (row,) = doctor.page_checks(CFG, env, store.dir)
            self.assertEqual((row.name, row.status), ("team dashboard's page", "FAIL"))
            self.assertEqual(
                row.found,
                f"not pushed: {theirs}; the page is kept as an unsent item; it blocks the team dashboard: the web "
                "host shows no page of this deployment",
            )
            fix = str(row.fix)
            self.assertTrue(
                fix.startswith(
                    "when its owners agree that the page goes there, they move their file aside themselves, and the "
                    "next push writes the page; or set another web host or site folder in "
                ),
                fix,
            )
            self.assertTrue(fix.endswith(host_guard.see()), fix)
            self.assertEqual(
                doctor.page_checks(
                    dict(CFG, team_dashboard={"mode": "serve"}), env, store.dir
                ),
                [],
            )
            with mock.patch.object(publish, "refusal", lambda state_dir: theirs):
                rows = doctor.web_checks(CFG, env)
            self.assertIn(
                ("team dashboard's page", "FAIL"), [(r.name, r.status) for r in rows]
            )
            with mock.patch.object(publish, "html", lambda c, path: None):
                publish.team(CFG, empty_state(), store, page)
            self.assertEqual(doctor.page_checks(CFG, env, store.dir), [])


def fake_ssh_tools(scanned=(LINE,), readable=True):
    """ssh-keyscan (the host's keys: `scanned`) and ssh-keygen -lf (a fingerprint; with READABLE false, none: exit
    255), with no network and no ssh on the machine; any other command fails the test.
    """
    calls = []

    def run(argv, **kw):
        calls.append(argv)
        if argv[0] == "ssh-keyscan":
            return subprocess.CompletedProcess(
                argv,
                0,
                "".join(x + "\n" for x in scanned),
                "# web.example:22 SSH-2.0\n",
            )
        if argv[:2] == ["ssh-keygen", "-lf"] and not readable:
            return subprocess.CompletedProcess(
                argv, 255, "", "(stdin) is not a public key file.\n"
            )
        if argv[:2] == ["ssh-keygen", "-lf"]:
            return subprocess.CompletedProcess(
                argv, 0, "256 SHA256:exampleFingerprint web.example (ED25519)\n", ""
            )
        raise AssertionError(argv)

    return run, calls


# while a test watches a folder: the folder, then each path in it opened (_audit)
_WATCHED = []
_AUDITING = []  # [True] once _audit is this process's audit hook


def _audit(event, args):
    """An audit hook (sys.addaudithook), which stays for the process: each file opened in the folder a test watches
    goes to _WATCHED; nothing while no test watches one."""
    if _WATCHED and event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        path = os.path.abspath(os.fsdecode(args[0]))
        if path.startswith(_WATCHED[0]):
            _WATCHED.append(path)


class HostKeysTest(unittest.TestCase):
    """ssh never asks (BatchMode), and trusts the web host by its own keys the state records alone
    (publish.html.host_keys; rkmon_lib/host_keys.py): never by a known_hosts file the settings name, nor
    by ssh's own."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = pathlib.Path(self.tmp.name)
        # a space in the working folder's name: ssh splits an option's value at white space, so the option that
        # names the known hosts file in it quotes its path (tests/test_host_keys.py holds the rule)
        self.work = self.d / "a work folder"
        self.known = self.work / derived.WEB_HOST_KNOWN_HOSTS

    def cfg(self, *keys, **html):
        """CFG in the working folder, with KEYS the web host's own keys the state records."""
        html = dict(CFG["publish"]["html"], host_keys=list(keys), **html)
        return dict(CFG, paths={"working_dir": str(self.work)}, publish={"html": html})

    def test_ssh_trusts_the_web_host_by_the_recorded_keys_alone(self):
        cfg = self.cfg(LINE)
        argv = publish.ssh_argv(cfg)
        self.assertEqual(
            argv,
            [
                "ssh",
                "-i",
                KEY,
                "-o",
                "BatchMode=yes",
                "-o",
                "IdentitiesOnly=yes",
                "-o",
                "ConnectTimeout=10",
                "-o",
                "StrictHostKeyChecking=yes",
                "-o",
                f'UserKnownHostsFile="{self.known}"',
                "-o",
                f"GlobalKnownHostsFile={os.devnull}",
                "-o",
                "KnownHostsCommand=none",
                "-o",
                "VerifyHostKeyDNS=no",
                "-o",
                "ControlPath=none",
            ],
        )
        self.assertEqual(self.known.read_text(), LINE + "\n")
        self.assertEqual(stat.S_IMODE(self.known.stat().st_mode), 0o644)
        seen = {}

        def run(cmd, **kw):
            seen["cmd"] = cmd
            return Done(0)

        self.assertIsNone(publish.html(cfg, a_page(self), run=run))
        # the push runs ssh with these options, each one argument
        self.assertEqual(seen["cmd"][: len(argv)], argv)
        # The file holds the recorded keys and nothing else: one that holds another key is written whole again.
        self.known.write_text(LINE + "\nother.example ssh-ed25519 AAAAOtherKey\n")
        publish.ssh_argv(cfg)
        self.assertEqual(self.known.read_text(), LINE + "\n")
        # A known_hosts file the settings name is not read.
        given = str(self.d / "given_known_hosts")
        self.assertEqual(publish.ssh_argv(self.cfg(LINE, known_hosts=given)), argv)
        # No key recorded, or no working folder known: ssh trusts no host.
        for c in (
            self.cfg(),
            self.cfg(known_hosts=given),
            dict(CFG, publish=self.cfg(LINE)["publish"]),
        ):
            self.assertIn(f"UserKnownHostsFile={os.devnull}", publish.ssh_argv(c))

    def test_the_doctor_fails_while_the_web_host_s_own_key_is_not_recorded(self):
        """The doctor's row reads the state: FAIL while no key of the web host is recorded, its fix the command that
        shows the host's key and records it once you accept it; PASS once one is; no row while nothing is pushed.
        """
        from rkmon_lib import doctor

        with mock.patch.dict(os.environ, {"RKMON_WRAPPER": "./rkmon"}):
            self.assertEqual(
                doctor.webhost_key_checks(
                    dict(
                        self.cfg(),
                        features={"dashboards": {"team": {"enabled": True}}},
                    )
                ),
                [],
            )  # in prototype nothing is pushed, so the web host's key is not needed
            (c,) = doctor.webhost_key_checks(self.cfg())
        self.assertEqual((c.name, c.status), ("team dashboard's web host key", "FAIL"))
        self.assertEqual(
            c.found,
            "web.example: its own key is not recorded; it blocks the team dashboard: ssh trusts the host by no other "
            "key, so every push fails host key verification",
        )
        self.assertEqual(
            str(c.fix), "./rkmon login shows it, and records it once you accept it"
        )
        (c,) = doctor.webhost_key_checks(self.cfg(LINE))
        self.assertEqual(
            (c.status, c.found),
            (
                "PASS",
                "web.example: its own key is recorded (1 line(s)), the only key ssh trusts it by",
            ),
        )
        # A key recorded for the host the settings named before is none of this host's.
        (c,) = doctor.webhost_key_checks(self.cfg(LINE, host="web2.example"))
        self.assertEqual(c.status, "FAIL")
        self.assertTrue(
            c.found.startswith("web2.example: its own key is not recorded"), c.found
        )
        self.assertEqual(doctor.webhost_key_checks(dict(self.cfg(), features={})), [])
        self.assertFalse(self.known.exists())  # the row reads the state alone

    def test_nothing_opens_a_file_in_ssh_s_own_folder(self):
        """ssh's own known_hosts (~/.ssh, which names the web host here) is never read: neither ssh's options, nor
        the doctor's row, nor the read of the host's own keys `rk host-key` shows, nor a push opens a file there.
        """
        from rkmon_lib import doctor

        user = self.d / "user"
        (user / ".ssh").mkdir(parents=True)
        (user / ".ssh" / "known_hosts").write_text(LINE + "\n")
        run, _ = fake_ssh_tools()
        page = a_page(self)
        if not _AUDITING:
            sys.addaudithook(_audit)
            _AUDITING.append(True)
        seen, pushed = [], []
        with mock.patch.dict(os.environ, {"HOME": str(user)}):
            _WATCHED[:] = [str(user / ".ssh")]
            try:
                for keys in ((), (LINE,)):
                    cfg = self.cfg(*keys)
                    seen += publish.ssh_argv(cfg)
                    doctor.webhost_key_checks(cfg)
                    host_keys.read(cfg, host_keys.WEB, run=run)
                    publish.html(
                        cfg, page, run=lambda *a, **k: pushed.append(a) or Done(0)
                    )
            finally:
                opened = _WATCHED[1:]
                _WATCHED.clear()
        self.assertEqual(opened, [])
        self.assertNotIn(".ssh", " ".join(seen))
        self.assertEqual(len(pushed), 1)  # pushed once its own key was recorded


if __name__ == "__main__":
    unittest.main()

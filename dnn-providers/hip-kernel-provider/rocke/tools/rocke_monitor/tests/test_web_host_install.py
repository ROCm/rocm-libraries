# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""What `rkmon web-host install` puts on the team's web host (rkmon_lib/web_host_install.py): the plan
for each delivery and box state, from the running configuration alone, the deployment's mark in its unit and its mark's
file; the command on the web host, with the proof of an install that wrote no mark and the owner's ask to replace an
older package's service; the settings it refuses, an address with a path among them; the unit's text; the install's
steps and outcomes over a stand-in for ssh and rsync, the mark made once, each failure naming its step, a clash its two
ways forward (and, for an older package's service, its owner's own), a Ctrl-C what it leaves on the web host, and
nothing run in standby, while the monitor serves the page, with the box off, or where the web host's key is not read;
the remote half (tools/webhost_remote.py, run here in a stand-in web host's home): its look, which changes nothing, an
install that wrote no mark proved this deployment's own, what is not this deployment's own (a program on the port, a
unit or a file in the install's way that neither its mark nor a proof makes its own, an older package's service),
which makes it exit REMOTE_CLASH or REMOTE_CLASH_OLDER and change nothing, the owner's ask, which takes an older
service's files with it, its other refusals, which change nothing and exit REMOTE_REFUSED, an older Python's at the
look, and its question to the port, past any proxy; the install end to end on that stand-in web host: the service
answering, upgraded, its previous version back when the new one does not come up, an install that wrote no mark
upgraded in its place and marked, an older package's service on the port left as it was, the install refused, unless
its owner asks: then that service alone replaced, and back as it was when the new one does not come up; the doctor's
row, which passes, then fails once the service stops, and whose fix gives the two ways forward where another server
answers; the install's look (rk web-host-install --look), which changes nothing and makes no mark, its one row a PASS,
a FAIL with the two ways forward, a SKIP with the command an earlier step needs or naming the install, none where it
does not look; rkmon check's row of it (docker/rkmon web_host_rows), asked of the writer in a one-off container only
where that makes no Docker object that stays, else a SKIP that says why; and the one installer, the command the skill
names, the tool it replaced gone.
"""

import functools
import hashlib
import http.server
import importlib.util
import io
import json
import os
import pathlib
import re
import shlex
import shutil
import socketserver
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.dont_write_bytecode = True

import sandbox  # noqa: E402
from rendered import finished, one_line  # noqa: E402
from rkmon_lib import doctor, gh, host_guard, publish, registry  # noqa: E402
from rkmon_lib import state_store, webserve  # noqa: E402
from rkmon_lib import web_host_install as w  # noqa: E402
from rkmon_lib import writer  # noqa: E402

# The page's address: the root of the request service's port, where it serves the site folder (the unit's --directory).
URL = "http://web.example.com:8080/"
# A deployment's mark (host_guard.KEY), and another deployment's.
MARK = "0123456789abcdef" * 2
OTHER_MARK = "fedcba9876543210" * 2
# The fix of something in the install's way that is not this deployment's: the two ways forward.
TWO_WAYS = (
    "agree with its owners to share it, or set another web host, port or site folder in your deploy settings file, "
    'then rkmon confirm and rkmon apply (README.md, "What the package puts on each host")'
)
# The same, an older package's service for the page among what is in the way: its owner's own way too, their choice.
TWO_WAYS_OLDER = (
    "agree with its owners to share it, or set another web host, port or site folder in your deploy settings file, "
    "then rkmon confirm and rkmon apply; or, when the older package's service is yours, replace it: rkmon web-host "
    'install --replace-older (README.md, "What the package puts on each host")'
)
# The requests file the site folder rocke-monitor/site gives: at the top of the login's home, never in rocke-monitor,
# which a web server may publish.
REQUESTS = "rocke-monitor+site-requests.jsonl"
UNIT_LINE = (
    "ExecStart=/usr/bin/env python3 %h/rocke-monitor/webhost_server.py --directory %h/rocke-monitor/site --requests "
    "%h/rocke-monitor+site-requests.jsonl --port 8080 --bind 0.0.0.0 --origin http://web.example.com:8080"
)
SERVE = (
    "the monitor serves the team dashboard and its priority requests itself (features.dashboards.team.delivery is "
    '"serve")'
)
BOX_OFF = (
    "priority requests are off (features.dashboards.team.priority_requests.enabled), and the web host needs the "
    "request service only for them"
)
SITE = "features.dashboards.team.publish.site_folder"
PLAIN = 'the web host\'s service takes a path whose every part is a plain name (letters, digits, ".", "_" and "-")'
HTTP = (
    "features.dashboards.team.public_url is not an http:// address with a port from 1024 to 65535, such as "
    "http://dashboards.example.com:8080/: the web host's request service serves the page itself, over plain http, on a "
    "port its login may open"
)
# An address with a path, which the service does not serve the page at: the path, then the address to give.
PATH = (
    "features.dashboards.team.public_url has the path {}, and the web host's request service serves the page at the "
    "root of its own port, {}"
)
NOT_A_HOST = (
    'the host of features.dashboards.team.public_url is neither an IP address nor a name of letters, digits, "." '
    'and "-"'
)
# The package's own files the plan may read: its version and defaults, and the files of its schemas and its tools.
OWN = ("VERSION", "config.defaults.json")
OWN_FOLDERS = ("schema", "tools")
# A Python program that spies on each file it opens (open, io.open and os.open), then imports the module from the
# package in argv[1] and makes the plan for the running configuration in argv[2], and prints the files it opened.
SPY = """
import builtins, io, json, os, sys

opened = []
real_open, real_os_open = io.open, os.open


def spy(file, *args, **kwargs):
    if not isinstance(file, int):
        opened.append(os.fsdecode(file))
    return real_open(file, *args, **kwargs)


def spy_os(path, *args, **kwargs):
    opened.append(os.fsdecode(path))
    return real_os_open(path, *args, **kwargs)


builtins.open = io.open = spy
os.open = spy_os
sys.path.insert(0, sys.argv[1])
from rkmon_lib import web_host_install

web_host_install.plan(json.loads(sys.argv[2]))
print(json.dumps(opened))
"""


def cfg(delivery: str = "publish", box: bool = True, **html) -> dict:
    """A running configuration by the registry's names: the team dashboard on, its site folder rocke-monitor/site,
    and the page and the requests file where the site folder puts them (the requests file only while the box is on).
    """
    values = {
        "features.dashboards.team.enabled": True,
        "team_dashboard.mode": delivery,
        "publish.html.url": URL,
        "publish.html.host": "web.example.com",
        "publish.html.user": "op",
        "publish.html.site": "rocke-monitor/site",
        "publish.html.dest": "rocke-monitor/site/index.html",
        "publish.html.requests": REQUESTS if box else "",
    }
    values.update({f"publish.html.{k}": v for k, v in html.items()})
    return registry.nest(values)


class TestThePlan(unittest.TestCase):
    def refusal(self, c: dict) -> str:
        with self.assertRaises(ValueError) as caught:
            w.plan(c)
        return str(caught.exception)

    def test_the_plan_for_each_delivery_and_box_state(self):
        """The deployment's mark in the unit, as a comment, and in the mark's file, the first copy; the server and the
        unit copied under their new names, which the remote half puts in place."""
        server = (ROOT / "tools" / "webhost_server.py").read_text(encoding="utf-8")
        unit = (ROOT / "tools" / "rocke-monitor.service").read_text(encoding="utf-8")
        for name, value in {
            "BASE": "rocke-monitor",
            "SITE": "rocke-monitor/site",
            "REQUESTS": REQUESTS,
            "PORT": "8080",
            "BIND": "0.0.0.0",
            "ORIGIN": "http://web.example.com:8080",
            "MARK": MARK,
        }.items():
            unit = unit.replace(f"@{name}@", value)
        p = w.plan(cfg("publish", box=True, mark=MARK))
        self.assertEqual(
            p,
            w.Plan(
                host="web.example.com",
                user="op",
                base="rocke-monitor",
                site="rocke-monitor/site",
                requests=REQUESTS,
                port="8080",
                bind="0.0.0.0",
                origin="http://web.example.com:8080",
                mark=MARK,
                unit=unit,
                copies=(
                    w.Copy(
                        "rocke-monitor/rocke-monitor.mark",
                        f"rocKE monitor mark: {MARK}\n",
                    ),
                    w.Copy("rocke-monitor/webhost_server.py.new", server),
                    w.Copy("rocke-monitor/rocke-monitor.service.new", unit),
                ),
            ),
        )
        self.assertEqual(
            [ln for ln in p.unit.splitlines() if ln.startswith("ExecStart=")],
            [UNIT_LINE],
        )
        self.assertEqual(
            [ln for ln in p.unit.splitlines() if "mark:" in ln],
            [f"# rocKE monitor mark: {MARK}"],
        )
        # The server's copy, as the web host gets it: one of the servers whose copy the remote half proves its own.
        self.assertIn(
            hashlib.sha256(p.copies[1].text.encode("utf-8")).hexdigest(),
            w.SHIPPED_SERVERS,
        )
        # The mark given, in place of the configuration's
        self.assertEqual(w.plan(cfg("publish", box=True), MARK), p)
        self.assertEqual(w.nothing_to_install(cfg("publish", box=True)), "")
        for delivery, box, why in (
            ("publish", False, BOX_OFF),
            ("serve", True, SERVE),
            ("serve", False, SERVE),
        ):
            with self.subTest(delivery=delivery, box=box):
                self.assertEqual(w.nothing_to_install(cfg(delivery, box)), why)
                self.assertEqual(self.refusal(cfg(delivery, box)), why)

    def test_the_deploy_keys_the_plan_is_made_from(self):
        """The deploy settings file's keys the plan is made from (deploy_keys), under whose change the confirm names
        the install: the delivery and the box's switch, which decide whether there is a plan, and the keys of the web
        host's settings, each of which changes the plan."""
        self.assertEqual(
            w.deploy_keys(),
            (
                "features.dashboards.team.delivery",
                "features.dashboards.team.publish.web_host",
                "features.dashboards.team.publish.username",
                SITE,
                "features.dashboards.team.public_url",
                "features.dashboards.team.priority_requests.enabled",
            ),
        )
        self.assertEqual(w.nothing_to_install(cfg()), "")
        self.assertEqual(
            [w.nothing_to_install(cfg("serve")), w.nothing_to_install(cfg(box=False))],
            [SERVE, BOX_OFF],
        )
        made = w.plan(cfg())
        for key, value in (
            ("host", "other.example.com"),
            ("user", "op2"),
            ("site", "rocke-monitor/other"),
            ("url", "http://web.example.com:8081/"),
        ):
            with self.subTest(key=key):
                self.assertNotEqual(w.plan(cfg(**{key: value})), made)

    def test_the_command_on_the_web_host(self):
        """The deployment's mark goes with it, by which the remote half tells its own; "none" while there is none,
        when nothing on the web host carries it. Then the proof of an install that wrote no mark: the digest of the
        plan's unit, its comments aside, and the digests of the servers this package installs; then whether the owner
        asks it to replace an older package's service for the page ("replace"), else "keep".
        """
        p = w.plan(cfg(mark=MARK))
        proof = [w.text_digest(p.unit), ",".join(w.SHIPPED_SERVERS)]
        tail = ["rocke-monitor", "rocke-monitor/site", REQUESTS, "8080"]
        self.assertEqual(
            p.remote(), ["python3", "-", "--yes", MARK, *proof, "keep", *tail]
        )
        self.assertEqual(
            p.remote(install=False),
            ["python3", "-", "--status", MARK, *proof, "keep", *tail],
        )
        self.assertEqual(
            p.remote(replace_older=True),
            ["python3", "-", "--yes", MARK, *proof, "replace", *tail],
        )
        self.assertEqual(
            w.plan(cfg()).remote(install=False),
            ["python3", "-", "--status", "none", *proof, "keep", *tail],
        )
        # The unit's digest leaves its comments aside, the mark's line among them; any other change is another unit.
        self.assertRegex(proof[0], r"^[0-9a-f]{64}$")
        self.assertEqual(w.text_digest(w.plan(cfg()).unit), proof[0])
        self.assertEqual(
            w.text_digest("# an earlier header\n" + p.unit.replace(MARK, OTHER_MARK)),
            proof[0],
        )
        self.assertNotEqual(
            w.text_digest(p.unit.replace("--port 8080", "--port 8081")), proof[0]
        )

    def test_the_two_halves_and_the_mark_agree(self):
        """The remote half's own copies of the local half's names: the unit, the server, the mark's file, the new
        copies' names, the exit codes, the word of the owner's ask, the mark's line (host_guard.LINE_START) and the
        digest of a unit's text. The server this package installs is among the servers whose copy the remote half
        proves its own (SHIPPED_SERVERS): when tools/webhost_server.py changes, its digest joins them, and the others
        stay, as an install that wrote no mark may have left any of them."""
        remote = remote_half()
        self.assertEqual(
            (
                remote.UNIT,
                remote.SERVER,
                remote.MARK_FILE,
                remote.NEW,
                remote.REFUSED,
                remote.CLASH,
                remote.CLASH_OLDER,
                remote.REPLACE,
                remote.LINE_START,
            ),
            (
                w.UNIT,
                w.SERVER.name,
                w.MARK_FILE,
                w.NEW,
                w.REMOTE_REFUSED,
                w.REMOTE_CLASH,
                w.REMOTE_CLASH_OLDER,
                w.OLDER_REPLACE,
                host_guard.LINE_START,
            ),
        )
        for text in (
            "",
            "[Unit]\n",
            "# a comment\n[Unit]\n  ; another\nX=1\n\n",
            "[Unit]\r\nX=1\r\n",
            w.plan(cfg()).unit,
        ):
            with self.subTest(text=text):
                self.assertEqual(remote.text_digest(text), w.text_digest(text))
        self.assertIn(remote.file_digest(str(w.SERVER)), w.SHIPPED_SERVERS)
        self.assertEqual(len(set(w.SHIPPED_SERVERS)), len(w.SHIPPED_SERVERS))
        for digest in w.SHIPPED_SERVERS:
            self.assertRegex(digest, remote.DIGEST)
        # What a mark is, to both halves; NO_MARK none.
        for text in (MARK, w.NO_MARK, MARK[:-1], MARK.upper(), MARK + "0"):
            with self.subTest(text=text):
                self.assertEqual(
                    bool(remote.MARK.match(text)),
                    bool(host_guard.PATTERN.fullmatch(text)),
                )
        self.assertIsNone(remote.MARK.match(w.NO_MARK))

    def test_the_port_and_the_origin_come_from_the_public_address(self):
        # The origin as a browser sends it, which the service compares as it is.
        for url, port, origin in (
            (URL, "8080", "http://web.example.com:8080"),
            ("http://web.example.com:1024/", "1024", "http://web.example.com:1024"),
            ("http://web.example.com:65535", "65535", "http://web.example.com:65535"),
            ("HTTP://Web.Example.COM:8080/", "8080", "http://web.example.com:8080"),
            (
                "http://Bücher.example.com:8080/",
                "8080",
                "http://xn--bcher-kva.example.com:8080",
            ),
            ("http://192.0.2.10:8080/", "8080", "http://192.0.2.10:8080"),
            ("http://[2001:DB8:0:0::1]:8080/", "8080", "http://[2001:db8::1]:8080"),
            (  # a login in the address is no part of the origin a browser sends
                "http://op:pw@web.example.com:8080/",
                "8080",
                "http://web.example.com:8080",
            ),
        ):
            with self.subTest(url=url):
                p = w.plan(cfg(url=url))
                self.assertEqual((p.port, p.origin), (port, origin))
                [line] = [
                    ln for ln in p.unit.splitlines() if ln.startswith("ExecStart=")
                ]
                self.assertTrue(
                    line.endswith(f" --port {port} --bind 0.0.0.0 --origin {origin}"),
                    line,
                )

    def test_the_settings_it_refuses(self):
        self.assertEqual(
            self.refusal(cfg(host="", user="", site="", url=" ")),
            "features.dashboards.team.publish.web_host, features.dashboards.team.publish.username, "
            "features.dashboards.team.publish.site_folder and features.dashboards.team.public_url are blank",
        )
        self.assertEqual(
            self.refusal(cfg(user="")),
            "features.dashboards.team.publish.username is blank",
        )
        # Each named by the deploy file's key, and the requests file, which no key sets, by the site folder.
        elsewhere = (
            f"the requests file of {SITE} is not the requests file named after the folder of the page in {SITE}, at "
            "the top of the login's home"
        )
        for html, why in (
            (
                dict(site="/srv/site"),
                f"{SITE} starts with /: the writer takes a path inside the web host login's home",
            ),
            (
                dict(site="rocke-monitor/../.ssh"),
                f"{SITE} has a .., dot-folder or dot-file part",
            ),
            (
                dict(user="-oProxyCommand=x"),
                "features.dashboards.team.publish.username is not a plain name",
            ),
            (
                dict(host="web host"),
                "features.dashboards.team.publish.web_host is not a plain name",
            ),
            (
                dict(site="rocke-monitor/my site"),
                f'{SITE} has the part "my site": {PLAIN}',
            ),
            (dict(site="rocke-monitor//site"), f"{SITE} has an empty part: {PLAIN}"),
            (dict(site="rocke-monitor/%u"), f'{SITE} has the part "%u": {PLAIN}'),
            (
                dict(requests="/srv/site-requests.jsonl"),
                f"the requests file of {SITE} starts with /: the writer takes a path inside the web host login's home",
            ),
            # Any place but the one the site folder gives: beside the site folder too, in a folder its web server
            # may publish.
            (dict(requests="srv/site-requests.jsonl"), elsewhere),
            (dict(requests="rocke-monitor/site-requests.jsonl"), elsewhere),
            (dict(requests="site-requests.jsonl"), elsewhere),
            (  # a page's folder with a part that is not a plain name gives a name the unit cannot take
                dict(
                    dest="rocke-monitor/my site/index.html",
                    requests="rocke-monitor+my site-requests.jsonl",
                ),
                f'the requests file of {SITE} has the part "my site-requests.jsonl": {PLAIN}',
            ),
            (  # no host: in two parts, as the privacy check reads the port as a host
                dict(url="http://" + ":8080/rocke-monitor/"),
                "features.dashboards.team.public_url names no host",
            ),
        ):
            with self.subTest(html=html):
                self.assertEqual(self.refusal(cfg(**html)), why)
        # The service serves the page itself, over plain http, on a port of its own its login may open.
        for url in (
            "https://dash.example.com/team/",
            "https://dash.example.com:8443/team/",
            "http://web.example.com/rocke-monitor/site/",  # no port: http's own, 80
            "http://web.example.com:/rocke-monitor/site/",
            "http://web.example.com:80/rocke-monitor/site/",
            "http://web.example.com:0/rocke-monitor/site/",
            "http://web.example.com:1023/rocke-monitor/site/",
            "http://web.example.com:65536/rocke-monitor/site/",
            "http://web.example.com:99999/rocke-monitor/site/",
            "web.example.com:8080/rocke-monitor/site/",  # no scheme
            "ftp://web.example.com:8080/rocke-monitor/site/",
        ):
            with self.subTest(url=url):
                self.assertEqual(self.refusal(cfg(url=url)), HTTP)
        # The unit's command line takes the origin as it is, where systemd would change a "%", a "$", a quote or a "\".
        for url in (
            "http://web.example.com%h:8080/",
            "http://web${HOME}.example.com:8080/",
            'http://"web".example.com:8080/',
            "http://web\\.example.com:8080/",
            "http://web_1.example.com:8080/",
            # A part longer than 63 letters, then an IPv6 address's zone, which no browser takes.
            "http://" + "a" * 64 + ".example.com:8080/",
            "http://[fe80::1%25eth0]:8080/",
            "http://[2001:db8::1:8080/",
            "http://[v1.x]:8080/",
        ):
            with self.subTest(url=url):
                self.assertEqual(self.refusal(cfg(url=url)), NOT_A_HOST)
        # The service serves the site folder at the root of its own port: at a path, the alerts would link to a page
        # it does not serve. The refusal names the address to give (Unserved.give); the others name none.
        for url, path in (
            (
                "http://web.example.com:8080/rocke-monitor/site/",
                '"/rocke-monitor/site/"',
            ),
            ("http://Web.Example.COM:8080/my-team", '"/my-team"'),
            ("http://web.example.com:8080/index.html", '"/index.html"'),
            ("http://web.example.com:8080//", '"//"'),
        ):
            with self.subTest(url=url):
                with self.assertRaises(w.Unserved) as caught:
                    w.plan(cfg(url=url))
                self.assertEqual(
                    (str(caught.exception), caught.exception.give),
                    (
                        PATH.format(path, "http://web.example.com:8080/"),
                        "http://web.example.com:8080/",
                    ),
                )
        for url in ("https://dash.example.com/team/", "http://web_1.example.com:8080/"):
            with self.subTest(url=url):
                with self.assertRaises(w.Unserved) as caught:
                    w.service_address(url)
                self.assertEqual(caught.exception.give, "")
        p = w.plan(
            cfg(site="rocke-monitor/site/")
        )  # a "/" at the end is no part of the folder
        self.assertEqual((p.site, p.base), ("rocke-monitor/site", "rocke-monitor"))
        # The requests file's name joins the site folder's names with "+", which no plain name holds.
        p = w.plan(
            cfg(site="a/b/c", dest="a/b/c/index.html", requests="a+b+c-requests.jsonl")
        )
        self.assertEqual(
            (p.site, p.base, p.requests), ("a/b/c", "a", "a+b+c-requests.jsonl")
        )

    def test_the_unit_s_text_fills_in_each_value_its_template_names(self):
        self.assertEqual(
            w.unit_text("a @X@ b @Y@ @X@", {"X": "1", "Y": "2"}), "a 1 b 2 1"
        )
        with self.assertRaises(ValueError) as caught:
            w.unit_text("--port @PORT@ --user @USER@ @NAME@", {"PORT": "8080"})
        self.assertEqual(
            str(caught.exception),
            "the unit's template rocke-monitor.service has @NAME@ and @USER@, which the plan does not fill in",
        )

    def test_no_configuration_file_is_read(self):
        """A fresh Python that spies on each file it opens, from its start, imports the module and makes the plan: it
        opens only the package's own files (OWN), the server and the unit's template among them.
        """
        with tempfile.TemporaryDirectory() as tmp:
            p = subprocess.run(
                [sys.executable, "-B", "-c", SPY, str(ROOT), json.dumps(cfg())],
                capture_output=True,
                text=True,
                env={"PATH": "/usr/bin:/bin", "HOME": tmp, "LANG": "C.UTF-8"},
                cwd=tmp,
                timeout=120,
            )
            self.assertEqual(p.returncode, 0, p.stderr)
            opened = [pathlib.Path(tmp, f) for f in json.loads(p.stdout)]

        def own(f: pathlib.Path) -> bool:
            if not f.is_relative_to(ROOT):
                return False
            name = f.relative_to(ROOT).as_posix()
            return name in OWN or name.startswith(tuple(f"{d}/" for d in OWN_FOLDERS))

        self.assertEqual([str(f) for f in opened if not own(f)], [])
        self.assertIn(w.SERVER, opened)
        self.assertIn(w.UNIT_TEMPLATE, opened)


# The web host's own key, as the state records it (publish.html.host_keys): the only key ssh trusts the web host by.
LINE = "web.example.com ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIExamplePublicKeyNotReal0000000000000000"
TARGET = "op@web.example.com"
# The remote half's look on a web host where nothing serves the page's port, and the last lines of its install.
LOOK = "== web: port 8080\n(nothing listens on 8080)\n"
RUNNING = "== deploy\nrocke-monitor.service is running: answers: HTTP 200, Server rkmon-webhost Python/3.6.8\n"
INSTALLED = (
    "INSTALLED: the request service on web.example.com, op's user service rocke-monitor.service, answers on "
    "port 8080"
)
# rsync's line when the web host refuses a copy.
MKDIR = 'rsync: [Receiver] mkdir "rocke-monitor" failed: Permission denied (13)\n'
# The remote half's refusal of a python3 older than the service runs on: at the look, before the install copies
# anything.
OLD_PYTHON = (
    "python3 here is 3.5, and the request service needs 3.6 or newer; nothing changed"
)
HOST_ENV = {"RKMON_CONTAINER": ""}  # a host install
IMAGE_ENV = {
    "RKMON_CONTAINER": "1",
    "RKMON_WRAPPER": "rkmon",
}  # the container, its wrapper run as rkmon
# The variables that name a proxy, which would carry the doctor's question elsewhere: none here.
PROXIES = (
    "http_proxy",
    "https_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "no_proxy",
    "NO_PROXY",
    "all_proxy",
    "ALL_PROXY",
)


class Host:
    """A stand-in for subprocess.run as the install runs ssh and rsync: each call, (its words, its keywords), in CALLS;
    each file an rsync copies, (its name, its text) as the copy reads it, in COPIED; and ANSWERS, given in turn: each
    (exit code, stdout, stderr), or an exception to raise. A call past the last answer is an IndexError.
    """

    def __init__(self, *answers):
        self.answers, self.calls, self.copied = list(answers), [], []

    def __call__(self, argv, **kw):
        self.calls.append((list(argv), kw))
        if argv[0] == "rsync":
            src = pathlib.Path(argv[-2])
            self.copied.append((src.name, src.read_text(encoding="utf-8")))
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        rc, out, err = answer
        return subprocess.CompletedProcess(argv, rc, out, err)


class InstallBase(unittest.TestCase):
    """A host install of the monitor (RKMON_CONTAINER empty), its home a temporary folder, no proxy and no writer to
    route through: the web host's key is a file this process reads (publish.html.key).
    """

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = pathlib.Path(tmp.name)
        self.home, self.work = self.d / "home", self.d / "work"
        self.home.mkdir()
        self.work.mkdir()
        self.key = self.d / "web_host_ssh_key"
        self.key.write_text("not a real key\n", encoding="utf-8")
        self.key.chmod(0o600)
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in (writer.BROKER_VAR, gh.BROKERED, *PROXIES)
        }
        env.update(RKMON_CONTAINER="", RKMON_HOME=str(self.home), RKMON_WRAPPER="rkmon")
        p = mock.patch.dict(os.environ, env, clear=True)
        p.start()
        self.addCleanup(p.stop)

    def config(self, mode="live", keys=(LINE,), delivery="publish", box=True, **html):
        """cfg's running configuration, the team dashboard in MODE, with the key's file and the web host's own KEYS
        recorded, and the working folder, where ssh's known_hosts file for the web host goes.
        """
        c = cfg(delivery, box, key=str(self.key), host_keys=list(keys), **html)
        c["features"]["dashboards"]["team"]["mode"] = mode
        c["paths"] = {"working_dir": str(self.work)}
        return c

    def install(self, c: dict, run, replace_older: bool = False) -> tuple[int, str]:
        """rk web-host-install with C and RUN (with --replace-older when REPLACE_OLDER): its exit code and what it
        printed."""
        out = io.StringIO()
        rc = w.install(c, run=run, out=out, replace_older=replace_older)
        return rc, out.getvalue()

    def mark(self):
        """This deployment's mark as the internal state keeps it (host_guard.KEY), else registry.MISSING."""
        return registry.get(state_store.read(self.home), host_guard.KEY)


class TestTheInstall(InstallBase):
    """rk web-host-install: its steps over ssh and rsync (stand-ins here: Host), and its outcome."""

    def test_installed_over_the_key_trusting_the_recorded_keys_alone(self):
        """The deployment's mark, made once in the internal state; the look, the three copies, then the install, each
        over the web host's key, ssh trusting the web host by the keys the state records alone; the remote half on
        ssh's standard input, given the mark and the proof of an install that wrote none, its words all safe in the one
        command line ssh gives the web host's shell. The install's lines, then INSTALLED (exit 0); in prototype too,
        which readies the web host for live."""
        script = w.REMOTE.read_text(encoding="utf-8")
        on_host = dict(
            input=script, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        marks = []
        for mode in ("live", "prototype"):
            with self.subTest(mode=mode):
                c = self.config(mode)
                host = Host(
                    (0, LOOK, None),
                    (0, "", ""),
                    (0, "", ""),
                    (0, "", ""),
                    (0, RUNNING, None),
                )
                self.assertEqual(
                    self.install(c, host), (0, RUNNING + finished(INSTALLED))
                )
                mark = self.mark()
                self.assertRegex(mark, r"^[0-9a-f]{32}$")
                marks.append(mark)
                p = w.plan(c, mark)
                ssh = publish.ssh_argv(c)
                self.assertEqual(ssh[:3], ["ssh", "-i", str(self.key)])
                for option in (
                    "BatchMode=yes",
                    "StrictHostKeyChecking=yes",
                    f"UserKnownHostsFile={self.work}/web_host_known_hosts",
                    f"GlobalKnownHostsFile={os.devnull}",
                ):
                    self.assertIn(option, ssh)
                self.assertEqual(
                    (self.work / "web_host_known_hosts").read_text(), LINE + "\n"
                )
                (look, look_kw), *copies, (deploy, deploy_kw) = host.calls
                self.assertEqual(
                    (look, look_kw),
                    (
                        [
                            *ssh,
                            "-o",
                            "LogLevel=ERROR",
                            TARGET,
                            shlex.join(p.remote(install=False)),
                        ],
                        dict(on_host, timeout=w.LOOK_TIMEOUT_S),
                    ),
                )
                proof = f"{w.text_digest(p.unit)} {','.join(w.SHIPPED_SERVERS)}"
                self.assertEqual(
                    look[-1],
                    f"python3 - --status {mark} {proof} keep rocke-monitor rocke-monitor/site "
                    "rocke-monitor+site-requests.jsonl 8080",
                )
                self.assertEqual(
                    (deploy, deploy_kw),
                    (
                        [*ssh, "-o", "LogLevel=ERROR", TARGET, shlex.join(p.remote())],
                        dict(on_host, timeout=w.INSTALL_TIMEOUT_S),
                    ),
                )
                self.assertEqual(
                    deploy[-1],
                    f"python3 - --yes {mark} {proof} keep rocke-monitor rocke-monitor/site "
                    "rocke-monitor+site-requests.jsonl 8080",
                )
                # Each copy as the page's push copies it: written whole, then renamed; mode 644; from a temporary
                # folder that is gone once the install ends. The mark's file first, then the new copies.
                self.assertEqual(len(copies), 3)
                for (argv, kw), name in zip(
                    copies,
                    (
                        "rocke-monitor.mark",
                        "webhost_server.py.new",
                        "rocke-monitor.service.new",
                    ),
                ):
                    self.assertEqual(
                        argv[:5],
                        ["rsync", "-a", "--chmod=F644", "-e", shlex.join(ssh)],
                    )
                    self.assertEqual(
                        (pathlib.Path(argv[5]).name, argv[6:]),
                        (name, [f"{TARGET}:rocke-monitor/"]),
                    )
                    self.assertEqual(
                        kw,
                        dict(
                            capture_output=True,
                            text=True,
                            timeout=publish.RSYNC_TIMEOUT_S,
                        ),
                    )
                    self.assertFalse(pathlib.Path(argv[5]).parent.exists())
                self.assertEqual(
                    host.copied,
                    [(pathlib.Path(x.dest).name, x.text) for x in p.copies],
                )
                self.assertEqual(host.copied[0][1], f"rocKE monitor mark: {mark}\n")
        # made once: the second install keeps the first one's
        self.assertEqual(marks[0], marks[1])

    def test_nothing_to_install_while_the_monitor_serves_the_page_or_the_box_is_off(
        self,
    ):
        for c, why in (
            (self.config(delivery="serve"), SERVE),
            (self.config(box=False), BOX_OFF),
        ):
            with self.subTest(why=why):
                host = Host()
                self.assertEqual(
                    self.install(c, host), (0, finished(f"NOTHING TO DO: {why}"))
                )
                self.assertEqual(host.calls, [])
                # nothing needs the deployment's mark yet
                self.assertIs(self.mark(), registry.MISSING)

    def test_refused_in_standby_and_nothing_runs(self):
        """The monitor you moved from may still use the web host."""
        state_store.set(self.home, "standby.on", True)
        host = Host()
        rc, out = self.install(self.config(), host)
        self.assertEqual(
            (rc, one_line(out)),
            (
                4,
                "REFUSED: the monitor is in standby, and the monitor you moved from may still use the web host; "
                "nothing changed fix: rkmon standby off, once rkmon status and the dashboards read right",
            ),
        )
        self.assertEqual(host.calls, [])

    def test_the_monitor_s_rk_in_the_container_refuses_it(self):
        """In the container the writer runs it, as the host asks (rkmon web-host install): the monitor's rk, which does
        not read the web host's key, refuses it, and nothing runs."""
        host = Host()
        with mock.patch.dict(
            os.environ,
            {
                writer.BROKER_VAR: "/opt/rkmon/docker/rk_write.py",
                "RKMON_CONTAINER": "1",
            },
        ):
            rc, out = self.install(self.config(), host)
        self.assertEqual(
            (rc, one_line(out)),
            (
                4,
                "REFUSED: the request service is installed on the web host from the host only: rkmon web-host "
                "install; nothing changed",
            ),
        )
        self.assertEqual(host.calls, [])

    def test_an_earlier_step_not_done_exits_3_and_nothing_runs(self):
        """The web host's own key not recorded, or a key of another host alone, which is none of its keys; the web
        host's key not set: FAILED, exit 3, its fix the command that does it. In live, the logins' walk records the
        host's key (rkmon login); in prototype, where nothing else needs the key yet, the key set again.
        """
        other = LINE.replace("web.example.com", "web2.example.com", 1)
        unrecorded = (
            "FAILED: the web host's own key is not recorded, so ssh does not reach web.example.com; nothing changed "
            "fix: "
        )
        login = unrecorded + "rkmon login shows it, and records it once you accept it"
        for c, said in (
            (self.config(keys=()), login),
            (self.config(keys=(other,)), login),
            (
                self.config("prototype", keys=()),
                unrecorded
                + "rkmon secret web_host_ssh_key FILE sets the key again, shows the web host's own key, and "
                "records it once you accept it",
            ),
        ):
            with self.subTest(said=said):
                host = Host()
                rc, out = self.install(c, host)
                self.assertEqual((rc, one_line(out)), (3, said))
                self.assertEqual(host.calls, [])
        self.key.unlink()
        host = Host()
        rc, out = self.install(self.config(), host)
        self.assertEqual(
            (rc, one_line(out)),
            (
                3,
                "FAILED: web_host_ssh_key is not set; nothing changed fix: rkmon secret web_host_ssh_key, and give "
                "an SSH private key: the whole key file, from its BEGIN line to its END line",
            ),
        )
        self.assertEqual(host.calls, [])

    def test_a_setting_it_cannot_use_fails_and_nothing_runs(self):
        """Its fix: the settings fixed in the deploy settings file, then confirmed and applied, as the operator types
        it on the host, wherever it runs (in the container, the writer runs it)."""
        c = self.config(url="https://dash.example.com/team/")
        fix = "fix it in your deploy settings file, then rkmon confirm and rkmon apply"
        for env in ({}, IMAGE_ENV):
            with self.subTest(env=env), mock.patch.dict(os.environ, env):
                host = Host()
                rc, out = self.install(c, host)
                self.assertEqual(
                    (rc, one_line(out)),
                    (4, f"FAILED: {HTTP}; nothing changed fix: {fix}"),
                )
                self.assertEqual(host.calls, [])

    def test_each_failure_names_its_step_and_nothing_runs_after_it(self):
        """FAILED (exit 4), nothing changed: ssh does not reach the web host; it has no python3, or one the remote
        half refuses at the look, as too old; the look fails, or takes too long; the remote half refuses a step, which
        its last line names, after its other lines. ERROR (exit 1), part-way: ssh does not start; a copy fails; the
        service does not come up (the remote half has put its previous version back); ssh loses the web host; the
        install takes too long, or exits with another code.
        """
        look, copied = (0, LOOK, None), (0, "", "")
        three = [copied] * 3
        no_ssh = FileNotFoundError(2, "No such file or directory", "ssh")
        refused = (
            "user services stop at logout here (Linger=no), and this login cannot turn lingering on, so "
            "rocke-monitor.service would stop when the ssh session ends: the host's admin runs "
            "`loginctl enable-linger op`; nothing changed"
        )
        down = (
            "rocke-monitor.service did not come up:\n* rocke-monitor.service - the request service\n"
            "put the previous version of rocke-monitor.service back, which runs again: answers: HTTP 200, Server "
            "rkmon-webhost Python/3.6.8\n"
        )
        lost = "Connection to web.example.com closed by remote host.\n"
        usage = "usage: python3 - --status|--yes MARK TEXT SERVERS OLDER BASE SITE REQUESTS PORT < webhost_remote.py\n"
        for answers, rc, said in (
            (
                [(255, "op@web.example.com: Permission denied (publickey).\n", None)],
                4,
                finished(
                    "FAILED: ssh did not reach op@web.example.com (op@web.example.com: Permission denied "
                    "(publickey).); nothing changed"
                ),
            ),
            (
                [(127, "bash: line 1: python3: command not found\n", None)],
                4,
                finished(
                    "FAILED: web.example.com has no python3, which the request service runs on (3.6 or newer); "
                    "nothing changed"
                ),
            ),
            (
                [(4, f"{OLD_PYTHON}\n", None)],
                4,
                finished(f"FAILED: web.example.com: {OLD_PYTHON}"),
            ),
            (
                [
                    (
                        1,
                        "Traceback (most recent call last):\nOSError: [Errno 28] No space left\n",
                        None,
                    )
                ],
                4,
                finished(
                    "FAILED: python3 on web.example.com did not look at what serves port 8080 (OSError: [Errno 28] "
                    "No space left); nothing changed"
                ),
            ),
            (
                [subprocess.TimeoutExpired("ssh", w.LOOK_TIMEOUT_S)],
                4,
                finished(
                    "FAILED: the look at what serves port 8080 on web.example.com took more than 60 seconds; "
                    "nothing changed"
                ),
            ),
            (
                [no_ssh],
                1,
                finished(
                    "ERROR: ssh did not start ([Errno 2] No such file or directory: 'ssh'); nothing changed"
                ),
            ),
            (
                [look, (23, "", MKDIR)],
                1,
                finished(
                    f"ERROR: rocke-monitor/rocke-monitor.mark was not copied to web.example.com: {MKDIR.strip()}"
                ),
            ),
            (
                [look, copied, (23, "", MKDIR)],
                1,
                finished(
                    "ERROR: rocke-monitor/webhost_server.py.new was not copied to web.example.com: "
                    + MKDIR.strip()
                ),
            ),
            (
                [look, copied, copied, (23, "", MKDIR)],
                1,
                finished(
                    "ERROR: rocke-monitor/rocke-monitor.service.new was not copied to web.example.com: "
                    + MKDIR.strip()
                ),
            ),
            (
                [look, *three, (4, f"{LOOK}== deploy\n{refused}\n", None)],
                4,
                f"{LOOK}== deploy\n" + finished(f"FAILED: web.example.com: {refused}"),
            ),
            (
                [look, *three, (1, f"{LOOK}== deploy\n{down}", None)],
                1,
                f"{LOOK}== deploy\n{down}"
                + finished(
                    "ERROR: rocke-monitor.service did not come up on web.example.com (the lines above say "
                    "why)"
                ),
            ),
            (
                [look, *three, (255, lost, None)],
                1,
                lost
                + finished(
                    f"ERROR: ssh lost op@web.example.com during the install ({lost.strip()})"
                ),
            ),
            (
                [look, *three, (2, usage, None)],
                1,
                usage
                + finished(
                    "ERROR: the install on web.example.com exited 2 (the lines above say why)"
                ),
            ),
            (
                [
                    look,
                    *three,
                    subprocess.TimeoutExpired(
                        "ssh", w.INSTALL_TIMEOUT_S, output="== deploy\n"
                    ),
                ],
                1,
                "== deploy\n"
                + finished(
                    "ERROR: the install on web.example.com took more than 180 seconds, and "
                    "rocke-monitor.service may not run"
                ),
            ),
            (
                [look, *three, no_ssh],
                1,
                finished(
                    "ERROR: ssh did not start ([Errno 2] No such file or directory: 'ssh'): the copies are on "
                    "web.example.com, and rocke-monitor.service is as it was"
                ),
            ),
        ):
            with self.subTest(said=said):
                host = Host(*answers)
                self.assertEqual(self.install(self.config(), host), (rc, said))
                self.assertEqual(len(host.calls), len(answers))

    def test_what_is_not_its_own_fails_with_the_two_ways_forward(self):
        """Something in the install's way that is not this deployment's (REMOTE_CLASH): at the look, before any copy,
        or at the install, where the remote half looks again. The look's lines, what it found, then FAILED (exit 4)
        with its last line, which names each thing in the way, and that nothing changed; its fix the two ways
        forward, which never stop or replace what is there. Nothing runs after it. An older package's service for the
        page among them (REMOTE_CLASH_OLDER): the same, its fix adding its owner's own way, the install asked to
        replace it (--replace-older)."""
        held = "  PID 4242: op python3 -m http.server 8080 (cwd /home/op/site)\n"
        clash = (
            "port 8080 is held by PID 4242 (python3 -m http.server 8080), which is not this deployment's request "
            "service; ~/rocke-monitor/webhost_server.py is there, and no mark of this deployment's is beside it; "
            "nothing changed"
        )
        said = f"{LOOK}{held}{clash}\n"
        for answers in (
            [(5, said, None)],
            [(0, LOOK, None), (0, "", ""), (0, "", ""), (0, "", ""), (5, said, None)],
        ):
            with self.subTest(calls=len(answers)):
                host = Host(*answers)
                rc, out = self.install(self.config(), host)
                self.assertEqual(rc, 4, out)
                self.assertTrue(out.startswith(f"{LOOK}{held}FAILED: "), out)
                self.assertEqual(
                    one_line(out[len(LOOK + held) :]),
                    one_line(f"FAILED: web.example.com: {clash} fix: {TWO_WAYS}"),
                )
                self.assertEqual(len(host.calls), len(answers))
        # refused at the look: no copy, no install
        host = Host((5, said, None))
        self.install(self.config(), host)
        self.assertEqual([argv[0] for argv, _ in host.calls], ["ssh"])
        older = (
            f"{remote_half().OLDER_UNITS[0]}, an older package's user service, serves port 8080 (its unit file "
            "names it) and is active; nothing changed"
        )
        host = Host((w.REMOTE_CLASH_OLDER, f"{LOOK}{older}\n", None))
        rc, out = self.install(self.config(), host)
        self.assertEqual(
            (rc, one_line(out[len(LOOK) :])),
            (4, one_line(f"FAILED: web.example.com: {older} fix: {TWO_WAYS_OLDER}")),
        )
        self.assertEqual(len(host.calls), 1)

    def test_ctrl_c_says_what_it_leaves_on_the_web_host(self):
        """A Ctrl-C: INTERRUPTED, exit 130, saying what is left on the web host. Before the look ends,
        nothing changed; during the copies, some of them may be there, and the unit is as it was; once the remote half
        installs, the unit may not run. Nothing runs after it."""
        look, copied = (0, LOOK, None), (0, "", "")
        copies = "some of the copies may be on web.example.com, and rocke-monitor.service is as it was"
        part_way = "the install on web.example.com stopped part-way, and rocke-monitor.service may not run"
        for before, left in (
            ([], "nothing changed"),
            ([look], copies),
            ([look, copied], copies),
            ([look, copied, copied], copies),
            ([look, copied, copied, copied], part_way),
        ):
            with self.subTest(left=left, before=len(before)):
                host = Host(*before, KeyboardInterrupt())
                self.assertEqual(
                    self.install(self.config(), host),
                    (130, finished(f"INTERRUPTED: {left}")),
                )
                self.assertEqual(len(host.calls), len(before) + 1)
        # Before it asks the web host anything: nothing runs.
        host = Host()
        with mock.patch.object(w, "plan", side_effect=KeyboardInterrupt):
            self.assertEqual(
                self.install(self.config(), host),
                (130, finished("INTERRUPTED: nothing changed")),
            )
        self.assertEqual(host.calls, [])


# The stand-in web host's tools for the remote half: nothing listens on the port (ss prints no line), no unit yet,
# lingering on, and a crontab with a line about the site and one that is not.
TOOLS = {
    "ss": "#!/bin/sh\nexit 0\n",
    "systemctl": '#!/bin/sh\nfor a; do [ "$a" = is-active ] && { echo inactive; exit 3; }; done\nexit 0\n',
    "loginctl": "#!/bin/sh\necho yes\n",
    "crontab": "#!/bin/sh\necho '30 4 * * * cd rocke-monitor/site && python3 -m http.server 8080'\n"
    "echo '0 * * * * unrelated'\n",
}
# A listener this login cannot see: no pid= in ss's line, whose last argument is "sport = :PORT".
HIDDEN = '#!/bin/sh\necho "LISTEN 0 5 0.0.0.0${2#sport = } 0.0.0.0:*"\n'
# User services that stop at logout, and a login that cannot turn lingering on.
LINGER_OFF = '#!/bin/sh\n[ "$1" = enable-linger ] && exit 1\necho no\n'
# python3 as 3.5 would run the remote half, which comes on its standard input.
AS_3_5 = (
    "import sys; sys.version_info = (3, 5, 2, 'final', 0); "
    "exec(compile(sys.stdin.read(), 'webhost_remote.py', 'exec'))"
)


def remote_half():
    """tools/webhost_remote.py as a module: loading it runs nothing, as it runs main only as a program."""
    spec = importlib.util.spec_from_file_location("webhost_remote", w.REMOTE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tree(home: pathlib.Path) -> dict:
    """What a stand-in web host's HOME holds: each entry by its path there, a file's text, a link's target, a folder's
    None; but the files a running service changes, which the stand-in systemctl keeps at the top (UNIT.pid, UNIT.log).
    """
    out = {}
    for x in sorted(home.rglob("*")):
        name = x.relative_to(home).as_posix()
        if "/" not in name and name.endswith((".service.pid", ".service.log")):
            continue
        if x.is_symlink():
            out[name] = f"-> {os.readlink(x)}"
        elif x.is_file():
            out[name] = x.read_text(encoding="utf-8")
        else:
            out[name] = None
    return out


class Answers(http.server.BaseHTTPRequestHandler):
    """Each GET answered with its server's `status` and no body, under server_version's name, logging nothing."""

    server_version = "stand-in/1.0"

    def do_GET(self):
        self.send_response(self.server.status)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *args):
        pass


def served(test: unittest.TestCase, srv) -> str:
    """SRV serving in a thread until TEST ends: its address."""
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    test.addCleanup(t.join, 5)
    test.addCleanup(srv.server_close)
    test.addCleanup(srv.shutdown)
    return f"http://127.0.0.1:{srv.server_address[1]}"


class TestTheRemoteHalf(unittest.TestCase):
    """tools/webhost_remote.py, run here in a stand-in web host's home, with stand-ins for its ss, systemctl, loginctl
    and crontab: its look changes nothing; its install takes the plan's command and finds the plan's copies; an
    install that wrote no mark is this deployment's own by its proof alone; what is in the install's way and not this
    deployment's own makes it exit REMOTE_CLASH (REMOTE_CLASH_OLDER with an older package's service among it), at the
    look as at the install, its last line naming it; the owner's ask takes an older package's service, and what its
    unit file names, out of the way; its other refusals exit REMOTE_REFUSED, their last line naming the step; and none
    of them changes anything.
    """

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = pathlib.Path(tmp.name)
        self.bin, self.home = d / "bin", d / "home"
        self.bin.mkdir()
        self.base = self.home / "rocke-monitor"
        (self.base / "site").mkdir(parents=True)
        self.tools()
        (self.bin / "python3").symlink_to(
            sys.executable
        )  # the web host's python3: this one
        # A port nothing listens on: the look's question to a listener ss shows ends at once.
        self.port = sandbox.free_port()
        self.plan = w.plan(cfg(url=f"http://web.example.com:{self.port}/", mark=MARK))
        self.unit = self.home / ".config" / "systemd" / "user" / w.UNIT

    def tools(self, **more: str):
        """TOOLS, with MORE in their place, on the stand-in web host's PATH."""
        for name, text in dict(TOOLS, **more).items():
            (self.bin / name).write_text(text, encoding="utf-8")
            (self.bin / name).chmod(0o755)

    def listener(self, pid: int) -> str:
        """ss on the stand-in web host: a listener of PID's on the port, which this login sees."""
        users = f'users:(("x",pid={pid},fd=3))'
        return f"#!/bin/sh\necho 'LISTEN 0 5 0.0.0.0:{self.port} 0.0.0.0:* {users}'\n"

    def copies(self):
        """The plan's copies, where its rsync puts them."""
        for copy in self.plan.copies:
            (self.home / copy.dest).write_text(copy.text, encoding="utf-8")

    def remote(
        self, install: bool = True, python=(), replace_older: bool = False
    ) -> tuple[int, list[str]]:
        """(exit code, lines) of the plan's command on the stand-in web host, its standard input the remote half;
        PYTHON: the words that run it in python3's place; REPLACE_OLDER: the owner's ask.
        """
        env = {
            "PATH": f"{self.bin}:/usr/bin:/bin",
            "HOME": str(self.home),
            "USER": "op",
            "LANG": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        argv = self.plan.remote(install=install, replace_older=replace_older)
        with open(w.REMOTE, "rb") as script:
            p = subprocess.run(
                [*(python or argv[:2]), *argv[2:]],
                stdin=script,
                capture_output=True,
                text=True,
                env=env,
                cwd=self.home,
                timeout=120,
            )
        return p.returncode, p.stdout.splitlines()

    def test_the_look_changes_nothing(self):
        rc, out = self.remote(install=False)
        self.assertEqual(rc, 0, out)
        self.assertTrue(
            out[0].startswith("== ") and out[0].endswith(f": port {self.port}"), out
        )
        self.assertEqual(
            out[1:-2],
            [
                f"(nothing listens on {self.port})",
                "== rocke-monitor.service: inactive; unit file: none",
                "== linger (user services keep running after logout): yes",
                "== crontab: 30 4 * * * cd rocke-monitor/site && python3 -m http.server 8080",
            ],
        )
        self.assertRegex(
            out[-2],
            rf"^== python3: Python 3\.\d+\.\d+; site: {re.escape(str(self.home))}/rocke-monitor/site$",
        )
        self.assertEqual(out[-1], "== ~/rocke-monitor: no mark")
        self.assertEqual(
            sorted(x.relative_to(self.home).as_posix() for x in self.home.rglob("*")),
            ["rocke-monitor", "rocke-monitor/site"],
        )
        # an older package's unit file for the page (webhost_remote.OLDER_UNITS): the look shows it too
        older = remote_half().OLDER_UNITS[0]
        file = self.home / ".config" / "systemd" / "user" / older
        file.parent.mkdir(parents=True)
        file.write_text("[Unit]\n", encoding="utf-8")
        rc, out = self.remote(install=False)
        self.assertEqual(rc, 0, out)
        self.assertIn(
            f"== {older}, an older package's: inactive; unit file: {file}", out
        )
        self.assertEqual(file.read_text(encoding="utf-8"), "[Unit]\n")
        # the install's copies there: its folder carries this deployment's mark
        self.copies()
        before = tree(self.home)
        rc, out = self.remote(install=False)
        self.assertEqual(
            (rc, out[-1]),
            (
                0,
                "== ~/rocke-monitor: this deployment's mark; files: rocke-monitor.mark, webhost_server.py.new, "
                "rocke-monitor.service.new",
            ),
        )
        self.assertEqual(tree(self.home), before)

    def test_the_install_finds_the_plan_s_copies_where_the_plan_puts_them(self):
        """Without them it refuses; with them it goes on, past the look, which stops it here: a listener this login
        cannot see."""
        rc, out = self.remote()
        self.assertEqual(
            (rc, out[-2:]),
            (
                w.REMOTE_REFUSED,
                [
                    "== deploy",
                    "the copies of webhost_server.py and rocke-monitor.service did not arrive in ~/rocke-monitor; "
                    "nothing changed",
                ],
            ),
        )
        self.copies()
        self.tools(ss=HIDDEN)
        rc, out = self.remote()
        self.assertEqual(
            (rc, out[-1]),
            (
                w.REMOTE_CLASH,
                f"port {self.port} is held by a program this login cannot see (another user's or root's); nothing "
                "changed",
            ),
        )
        self.assertNotIn("== deploy", out)
        self.assertFalse(self.unit.exists())

    def test_a_python_older_than_3_6_is_refused_at_the_look(self):
        """In either mode, before anything else: the install's look refuses it, before the install copies anything.
        Its one line says so, and nothing changed."""
        for install in (False, True):
            with self.subTest(install=install):
                rc, out = self.remote(install, python=(sys.executable, "-c", AS_3_5))
                self.assertEqual((rc, out), (w.REMOTE_REFUSED, [OLD_PYTHON]))
                self.assertEqual(
                    sorted(
                        x.relative_to(self.home).as_posix()
                        for x in self.home.rglob("*")
                    ),
                    ["rocke-monitor", "rocke-monitor/site"],
                )

    def test_its_question_to_the_port_goes_past_any_proxy_and_any_answer_counts(
        self,
    ):
        """answers(PORT), asked of 127.0.0.1 past the proxy the login's environment names (here one on a closed port,
        which answers nothing): any HTTP answer is the server's, a 404 too, as the site folder may hold no page yet.
        """
        remote = remote_half()
        proxy = f"http://127.0.0.1:{sandbox.closed_port(self)}"
        env = {k: v for k, v in os.environ.items() if k not in PROXIES}
        env.update(http_proxy=proxy, HTTP_PROXY=proxy)
        for status in (200, 404):
            with self.subTest(status=status):
                srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Answers)
                srv.status = status
                served(self, srv)
                with mock.patch.dict(os.environ, env, clear=True):
                    said = remote.answers(srv.server_address[1])
                self.assertEqual(
                    said,
                    f"answers: HTTP {status}, Server {Answers.server_version} {Answers.sys_version}",
                )

    def older_systemctl(self, active: str) -> str:
        """systemctl on the stand-in web host, where an older package's service for the page (OLDER_UNITS) is ACTIVE
        and enabled, and no other unit runs or is enabled."""
        older = remote_half().OLDER_UNITS[0]
        return (
            "#!/bin/sh\nunit=; for a; do unit=$a; done\n"
            'case " $* " in\n'
            f'  *" is-active "*) [ "$unit" = {older} ] && {{ echo {active}; exit 0; }}; echo inactive; exit 3;;\n'
            f'  *" is-enabled "*) [ "$unit" = {older} ] && {{ echo enabled; exit 0; }}; exit 1;;\n'
            "esac\nexit 0\n"
        )

    def test_what_is_not_its_own_is_in_the_way_and_nothing_changes(self):
        """A program on the port that is not this deployment's service (another program, this login's own
        http.server, one this login cannot see); the unit's file without this deployment's mark and not the text its
        install writes, with another's mark, or a link; the mark's file of another deployment; a file the install
        writes, or the requests file, with no mark of this deployment's beside it; a link among the install's files
        beside its mark, which the install would write through. Each makes the remote half exit REMOTE_CLASH; an older
        package's service for the page that runs, or starts at boot, with the page's port in its unit file,
        REMOTE_CLASH_OLDER; at the look as at the install, its last line naming it, and nothing changes: no unit
        installed, every file as it was, and what holds the port running on."""
        other = subprocess.Popen(["sleep", "60"])  # not an http.server
        own = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)", "http.server"]
        )
        for p in (other, own):
            self.addCleanup(p.wait)
            self.addCleanup(p.kill)
        units = self.unit.parent
        older = remote_half().OLDER_UNITS[0]
        held = "which is not this deployment's request service"
        no_mark = "is there, and no mark of this deployment's is beside it"

        def unit(text: str):
            units.mkdir(parents=True, exist_ok=True)
            self.unit.write_text(text, encoding="utf-8")

        def linked():
            units.mkdir(parents=True, exist_ok=True)
            (self.home / "elsewhere.service").write_text(
                self.plan.unit, encoding="utf-8"
            )
            self.unit.symlink_to(self.home / "elsewhere.service")

        def in_base(name: str, text: str):
            (self.base / name).write_text(text, encoding="utf-8")

        def older_unit():
            units.mkdir(parents=True, exist_ok=True)
            (units / older).write_text(
                f"[Service]\nExecStart=/usr/bin/python3 -m http.server {self.port}\n",
                encoding="utf-8",
            )

        for name, made, tools, own_copies, last in (
            (
                "another program on the port",
                None,
                {"ss": self.listener(other.pid)},
                True,
                rf"port {self.port} is held by PID {other.pid} \(sleep 60\), {held}",
            ),
            (
                "this login's own http.server on the port",
                None,
                {"ss": self.listener(own.pid)},
                True,
                rf"port {self.port} is held by PID {own.pid} \(.*http\.server\), {held}",
            ),
            (
                "a program this login cannot see on the port",
                None,
                {"ss": HIDDEN},
                True,
                rf"port {self.port} is held by a program this login cannot see \(another user's or root's\)",
            ),
            (
                "a unit file with no mark",
                lambda: unit("[Unit]\nDescription=someone's\n"),
                {},
                True,
                rf"rocke-monitor\.service's unit file {re.escape(str(self.unit))} carries no mark, and is not the "
                "unit this deployment's install writes",
            ),
            (
                "a unit file with no mark, the plan's but for one line",
                lambda: unit(
                    re.sub(
                        r"(?m)^# rocKE monitor mark: .*\n",
                        "",
                        self.plan.unit.replace("RestartSec=5", "RestartSec=6"),
                    )
                ),
                {},
                True,
                rf"rocke-monitor\.service's unit file {re.escape(str(self.unit))} carries no mark, and is not the "
                "unit this deployment's install writes",
            ),
            (
                "a unit file of another deployment",
                lambda: unit(self.plan.unit.replace(MARK, OTHER_MARK)),
                {},
                True,
                rf"rocke-monitor\.service's unit file {re.escape(str(self.unit))} carries another deployment's mark",
            ),
            (
                "a unit file that is a link",
                linked,
                {},
                True,
                rf"rocke-monitor\.service's unit file {re.escape(str(self.unit))} is a link, which the install does "
                "not write through",
            ),
            (
                "the mark's file of another deployment",
                lambda: in_base(
                    "rocke-monitor.mark", f"rocKE monitor mark: {OTHER_MARK}\n"
                ),
                {},
                False,
                r"~/rocke-monitor/rocke-monitor\.mark carries another deployment's mark",
            ),
            (
                "a server with no mark beside it",
                lambda: in_base("webhost_server.py", "# someone's server\n"),
                {},
                False,
                rf"~/rocke-monitor/webhost_server\.py {no_mark}",
            ),
            (
                "a new copy with no mark beside it",
                lambda: in_base("rocke-monitor.service.new", "[Unit]\n"),
                {},
                False,
                rf"~/rocke-monitor/rocke-monitor\.service\.new {no_mark}",
            ),
            (
                "the requests file with no mark beside it",
                lambda: (self.home / REQUESTS).write_text("{}\n", encoding="utf-8"),
                {},
                False,
                rf"~/{re.escape(REQUESTS)} {no_mark}",
            ),
            (
                "a link among the install's files, beside this deployment's mark",
                lambda: (self.base / "webhost_server.py.prev").symlink_to(
                    self.home / "elsewhere"
                ),
                {},
                True,
                r"~/rocke-monitor/webhost_server\.py\.prev is a link, which the install does not write through",
            ),
            (
                "an older package's service that runs on the port",
                older_unit,
                {"systemctl": self.older_systemctl("active")},
                True,
                rf"{re.escape(older)}, an older package's user service, serves port {self.port} \(its unit file names "
                r"it\) and is active",
            ),
            (
                "an older package's service that starts at boot on the port",
                older_unit,
                {"systemctl": self.older_systemctl("inactive")},
                True,
                rf"{re.escape(older)}, an older package's user service, serves port {self.port} \(its unit file names "
                r"it\) and is enabled",
            ),
        ):
            for install in (False, True):
                with self.subTest(name, install=install):
                    shutil.rmtree(self.home)
                    (self.base / "site").mkdir(parents=True)
                    if own_copies:
                        self.copies()
                    if made:
                        made()
                    self.tools(**tools)
                    before = tree(self.home)
                    rc, out = self.remote(install)
                    self.assertEqual(
                        rc,
                        (
                            w.REMOTE_CLASH_OLDER
                            if name.startswith("an older package's")
                            else w.REMOTE_CLASH
                        ),
                        out,
                    )
                    self.assertRegex(out[-1], rf"^{last}; nothing changed$")
                    self.assertNotIn("== deploy", out)
                    self.assertEqual(tree(self.home), before)
                    self.tools()
        self.assertEqual((other.poll(), own.poll()), (None, None))

    def running(self, **units) -> str:
        """systemctl on the stand-in web host, where each of UNITS (its name: (its state, enabled or disabled, its
        main PID)) is as given, and no other unit runs or is enabled."""
        lines = ["#!/bin/sh", "unit=; for a; do unit=$a; done", 'case "$unit" in']
        for name, (active, enabled, pid) in units.items():
            lines.append(f"  {name}) active={active}; enabled={enabled}; pid={pid};;")
        lines += [
            "  *) active=inactive; enabled=disabled; pid=0;;",
            "esac",
            'case " $* " in',
            '  *" is-active "*) echo $active; [ $active = active ]; exit;;',
            '  *" is-enabled "*) echo $enabled; [ $enabled = enabled ]; exit;;',
            '  *" show "*) echo $pid;;',
            "esac",
            "exit 0",
            "",
        ]
        return "\n".join(lines)

    def service(self) -> int:
        """A program that runs until the test ends: its PID."""
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        return p.pid

    def test_an_install_that_wrote_no_mark_is_its_own_by_its_proof(self):
        """The service as an install of this package that wrote no mark left it: UNIT's unit file without the mark's
        line and with other comments, the plan's text otherwise, running and holding the port; the server it
        installed (one of SHIPPED_SERVERS); the requests file its server writes; and the unit's new copy, which an
        install that stopped before the unit went in place leaves. The look proves each this deployment's own, and
        says by what, nothing in the way; with the plan's copies there too, by this deployment's mark. Then, one at a
        time, what no proof makes its own: a server this package did not install, or one that is a link; a previous
        version kept (which only an install that writes the mark keeps); a unit's new copy with another text; each
        makes it exit REMOTE_CLASH, at the look as at the install, and nothing changes.
        """
        pid = self.service()
        self.tools(
            ss=self.listener(pid),
            systemctl=self.running(**{w.UNIT: ("active", "enabled", pid)}),
        )
        unmarked = "# the unit as an install that wrote no mark left it\n" + "".join(
            x for x in self.plan.unit.splitlines(keepends=True) if not x.startswith("#")
        )
        server = w.SERVER.read_text(encoding="utf-8")

        def as_left():
            shutil.rmtree(self.home)
            (self.base / "site").mkdir(parents=True)
            self.unit.parent.mkdir(parents=True)
            self.unit.write_text(unmarked, encoding="utf-8")
            (self.base / w.SERVER.name).write_text(server, encoding="utf-8")
            (self.base / f"{w.UNIT}.new").write_text(unmarked, encoding="utf-8")
            (self.home / REQUESTS).write_text("{}\n", encoding="utf-8")

        as_left()
        before = tree(self.home)
        rc, out = self.remote(install=False)
        self.assertEqual(rc, 0, out)
        self.assertIn(
            f"== {w.UNIT}: active; unit file: {self.unit}, no mark, and the text this deployment's install writes",
            out,
        )
        self.assertEqual(
            out[-1],
            "== ~/rocke-monitor: no mark; files: webhost_server.py (a server this package installs), "
            "rocke-monitor.service.new (this deployment's unit), ~/rocke-monitor+site-requests.jsonl (the requests "
            "file of this deployment's service)",
        )
        self.assertEqual(tree(self.home), before)
        self.copies()
        rc, out = self.remote(install=False)
        self.assertEqual(
            (rc, out[-1]),
            (
                0,
                "== ~/rocke-monitor: this deployment's mark; files: rocke-monitor.mark, webhost_server.py, "
                "webhost_server.py.new, rocke-monitor.service.new, ~/rocke-monitor+site-requests.jsonl",
            ),
        )
        no_mark = "is there, and no mark of this deployment's is beside it"

        def link():
            (self.home / "elsewhere.py").write_text(server, encoding="utf-8")
            (self.base / w.SERVER.name).unlink()
            (self.base / w.SERVER.name).symlink_to(self.home / "elsewhere.py")

        for name, change, last in (
            (
                "a server this package did not install",
                lambda: (self.base / w.SERVER.name).write_text(
                    server + "# changed\n", encoding="utf-8"
                ),
                f"~/rocke-monitor/webhost_server.py {no_mark}",
            ),
            (
                "a server that is a link",
                link,
                f"~/rocke-monitor/webhost_server.py {no_mark}",
            ),
            (
                "a previous version kept",
                lambda: (self.base / f"{w.SERVER.name}.prev").write_text(
                    server, encoding="utf-8"
                ),
                f"~/rocke-monitor/webhost_server.py.prev {no_mark}",
            ),
            (
                "a unit's new copy with another text",
                lambda: (self.base / f"{w.UNIT}.new").write_text(
                    unmarked.replace("RestartSec=5", "RestartSec=6"), encoding="utf-8"
                ),
                f"~/rocke-monitor/rocke-monitor.service.new {no_mark}",
            ),
        ):
            for install in (False, True):
                with self.subTest(name, install=install):
                    as_left()
                    change()
                    before = tree(self.home)
                    rc, out = self.remote(install)
                    self.assertEqual(
                        (rc, out[-1]), (w.REMOTE_CLASH, f"{last}; nothing changed")
                    )
                    self.assertNotIn("== deploy", out)
                    self.assertEqual(tree(self.home), before)

    def test_the_owner_s_ask_takes_an_older_service_and_what_its_unit_file_names(self):
        """An older package's service for the page (OLDER_UNITS) running on the port, its unit file naming the port,
        the install's server and the requests file, which are there with no mark or proof of this deployment's.
        Without the owner's ask: REMOTE_CLASH_OLDER. With it, the service's program on the port and the files its
        unit file names are that service's, which the install replaces: the look finds nothing in the way and says
        whose each file is, nothing changed. A file its unit file does not name stays in the way, the ask or not:
        REMOTE_CLASH."""
        older = remote_half().OLDER_UNITS[0]
        pid = self.service()
        self.tools(
            ss=self.listener(pid),
            systemctl=self.running(**{older: ("active", "enabled", pid)}),
        )
        self.unit.parent.mkdir(parents=True)
        (self.unit.parent / older).write_text(
            "[Service]\nExecStart=/usr/bin/env python3 %h/rocke-monitor/webhost_server.py --directory "
            f"%h/rocke-monitor/site --requests %h/{REQUESTS} --port {self.port}\n",
            encoding="utf-8",
        )
        (self.base / w.SERVER.name).write_text(
            "# the older package's server\n", encoding="utf-8"
        )
        (self.home / REQUESTS).write_text("{}\n", encoding="utf-8")
        before = tree(self.home)
        no_mark = "is there, and no mark of this deployment's is beside it"
        rc, out = self.remote(install=False)
        self.assertEqual(rc, w.REMOTE_CLASH_OLDER, out)
        self.assertRegex(
            out[-1],
            rf"^port {self.port} is held by PID {pid} \(.+\), which is not this deployment's request service; "
            rf"{re.escape(older)}, an older package's user service, serves port {self.port} \(its unit file names "
            rf"it\) and is active; ~/rocke-monitor/webhost_server\.py {no_mark}; ~/{re.escape(REQUESTS)} {no_mark}; "
            "nothing changed$",
        )
        rc, out = self.remote(install=False, replace_older=True)
        self.assertEqual(rc, 0, out)
        theirs = f"named in the unit file of {older}, which the install replaces"
        self.assertEqual(
            out[-1],
            f"== ~/rocke-monitor: no mark; files: webhost_server.py ({theirs}), ~/{REQUESTS} ({theirs})",
        )
        self.assertEqual(tree(self.home), before)
        (self.base / f"{w.UNIT}.new").write_text("[Unit]\n", encoding="utf-8")
        before = tree(self.home)
        for install in (False, True):
            with self.subTest(install=install):
                rc, out = self.remote(install, replace_older=True)
                self.assertEqual(
                    (rc, out[-1]),
                    (
                        w.REMOTE_CLASH,
                        f"~/rocke-monitor/rocke-monitor.service.new {no_mark}; nothing changed",
                    ),
                )
                self.assertEqual(tree(self.home), before)

    def test_a_login_that_cannot_turn_lingering_on_is_refused(self):
        """User services that stop at logout, where this login cannot turn lingering on: refused at the install, the
        step named in the last line, and nothing changed: the copies wait, and no unit is installed.
        """
        self.copies()
        self.tools(loginctl=LINGER_OFF)
        before = tree(self.home)
        rc, out = self.remote()
        self.assertEqual(
            (rc, out[-1]),
            (
                w.REMOTE_REFUSED,
                "user services stop at logout here (Linger=no), and this login cannot turn lingering on, so "
                "rocke-monitor.service would stop when the ssh session ends: the host's admin runs "
                "`loginctl enable-linger op`; nothing changed",
            ),
            out,
        )
        self.assertEqual(tree(self.home), before)
        self.assertFalse(self.unit.exists())


# The stand-in web host's own systemctl, loginctl and crontab, which the image test's web-host stage runs too.
WEB_HOST_BIN = ROOT / "tests" / "fakes" / "web_host" / "bin"
# ssh to the stand-in web host (TestOnAStandInWebHost): each call a JSON line of FAKE_LOG; the web host's own key
# checked as ssh checks it, by the known_hosts file its options name alone, else ssh's refusal (exit 255); then the
# command as the login's shell runs it there: in the web host's home FAKE_RHOME, on its PATH FAKE_RPATH, with ssh's
# standard input, and FAKE_BIND for the web host's systemctl (WEB_HOST_BIN).
FAKE_SSH = r"""#!/usr/bin/env python3
import json, os, subprocess, sys

args = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps(["ssh", *args]) + "\n")
options, i = {}, 0
while args[i].startswith("-"):
    if args[i] == "-o":
        name, _, value = args[i + 1].partition("=")
        options[name] = value
    i += 2
login, _, host = args[i].rpartition("@")
try:
    with open(options.get("UserKnownHostsFile", "")) as f:
        hosts = [x.split()[0] for x in f if x.strip()]
except OSError:
    hosts = []
if options.get("StrictHostKeyChecking") != "yes" or host not in hosts:
    sys.stderr.write("Host key verification failed.\n")
    sys.exit(255)
home = os.environ["FAKE_RHOME"]
env = {"HOME": home, "USER": login, "PATH": os.environ["FAKE_RPATH"], "LANG": "C.UTF-8"}
env["FAKE_BIND"] = os.environ.get("FAKE_BIND", "")
sys.exit(subprocess.run(["bash", "-c", " ".join(args[i + 1:])], env=env, cwd=home).returncode)
"""
# rsync to the stand-in web host: each call a JSON line of FAKE_LOG; its source copied into the folder its destination
# names in FAKE_RHOME, written whole, mode 644 (--chmod=F644).
FAKE_RSYNC = r"""#!/usr/bin/env python3
import json, os, shutil, sys

args = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write(json.dumps(["rsync", *args]) + "\n")
src, dest = args[-2], args[-1].partition(":")[2]
folder = os.path.join(os.environ["FAKE_RHOME"], dest)
os.makedirs(folder, exist_ok=True)
to = os.path.join(folder, os.path.basename(src))
shutil.copyfile(src, to + ".part")
os.chmod(to + ".part", 0o644)
os.replace(to + ".part", to)
"""
# ss on the stand-in web host: the listener of each user service while it runs (the pids its systemctl keeps), else
# none.
FAKE_SS = r"""#!/usr/bin/env python3
import os, sys

port = sys.argv[-1].rpartition(":")[2]
home = os.environ["HOME"]
for name in sorted(os.listdir(home)):
    if not name.endswith(".service.pid"):
        continue
    try:
        with open(os.path.join(home, name)) as f:
            pid = int(f.read())
        with open("/proc/%d/stat" % pid) as f:
            ended = f.read().rsplit(")", 1)[1].split()[0] == "Z"
    except (OSError, ValueError, IndexError):
        ended = True
    if not ended:
        print('LISTEN 0 5 127.0.0.1:%s 0.0.0.0:* users:(("python3",pid=%d,fd=3))' % (port, pid))
"""


# An older package's server for the page: this package's, but for a line, so that it is none of SHIPPED_SERVERS.
OLDER_SERVER = w.SERVER.read_text(encoding="utf-8") + "# the older package's copy\n"


class TestOnAStandInWebHost(InstallBase):
    """The install end to end, its remote half and the request service run here: stand-ins for ssh and rsync reach a
    stand-in web host's home, whose systemctl, ss, loginctl and crontab are stand-ins too, and the service, started as
    the unit says, answers on 127.0.0.1 at the page's address. The doctor's row asks it there.
    """

    def setUp(self):
        super().setUp()
        self.rhome = self.d / "rhome"
        self.rhome.mkdir()
        here, self.there = self.d / "bin", self.d / "rbin"
        for folder, tools in (
            (here, {"ssh": FAKE_SSH, "rsync": FAKE_RSYNC}),
            (self.there, {"ss": FAKE_SS}),
        ):
            folder.mkdir()
            for name, text in tools.items():
                (folder / name).write_text(text, encoding="utf-8")
                (folder / name).chmod(0o755)
            # python3 here and on the web host, which the stand-ins and the service run on: this one
            (folder / "python3").symlink_to(sys.executable)
        self.log = self.d / "calls.log"
        self.port = sandbox.free_port()
        self.url = f"http://127.0.0.1:{self.port}/"
        self.units = self.rhome / ".config" / "systemd" / "user"
        p = mock.patch.dict(
            os.environ,
            {
                "PATH": f"{here}:/usr/bin:/bin",
                "FAKE_LOG": str(self.log),
                "FAKE_RHOME": str(self.rhome),
                "FAKE_RPATH": f"{self.there}:{WEB_HOST_BIN}:/usr/bin:/bin",
                "FAKE_BIND": "127.0.0.1",
            },
        )
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(self.systemctl, "stop")

    def systemctl(self, *args: str, unit: str = w.UNIT) -> str:
        """What the stand-in web host's `systemctl --user ARGS UNIT` prints, as its login runs it."""
        return subprocess.run(
            [str(WEB_HOST_BIN / "systemctl"), "--user", *args, unit],
            env={
                "HOME": str(self.rhome),
                "PATH": f"{self.there}:{WEB_HOST_BIN}:/usr/bin:/bin",
                "LANG": "C.UTF-8",
                "FAKE_BIND": "127.0.0.1",
            },
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()

    def calls(self) -> list[list[str]]:
        return [json.loads(x) for x in self.log.read_text().splitlines()]

    def answering(self) -> tuple[int, str, str]:
        """get(), once the page's address answers, which it does within 10 seconds."""
        for _ in range(100):
            try:
                return self.get()
            except OSError:
                time.sleep(0.1)
        self.fail(f"nothing answers at {self.url}")

    def older_service(self, c: dict, running: bool = True) -> str:
        """An older package's user service for the page (webhost_remote.OLDER_UNITS), as its install leaves it on the
        stand-in web host: its server (OLDER_SERVER) in the folder of the plan of C, the configuration, with no mark
        beside it, and its unit file, which carries no mark and names the page's port; enabled, and running unless
        RUNNING is false. Its name, once it answers at the page's address (or, stopped, once it is in place).
        """
        older = remote_half().OLDER_UNITS[0]
        p = w.plan(c)
        (self.rhome / p.site).mkdir(parents=True)
        (self.rhome / p.base / w.SERVER.name).write_text(OLDER_SERVER, encoding="utf-8")
        self.units.mkdir(parents=True)
        (self.units / older).write_text(
            re.sub(r"(?m)^# rocKE monitor mark: .*\n", "", p.unit), encoding="utf-8"
        )
        self.systemctl("enable", unit=older)
        if running:
            self.addCleanup(self.systemctl, "stop", unit=older)
            self.systemctl("restart", unit=older)
            self.answering()
        return older

    def silent(self, c: dict, mark: str) -> str:
        """The unit of the plan of C, the configuration, and MARK, whose program serves nothing."""
        return re.sub(
            r"(?m)^ExecStart=.*$",
            f'ExecStart={sys.executable} -c "import time; time.sleep(60)"',
            w.plan(c, mark).unit,
        )

    def get(self) -> tuple[int, str, str]:
        """(status, Server header, body) of a GET of the page's address, past any proxy."""
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(self.url, timeout=10) as r:
                return r.status, r.headers.get("Server") or "", r.read().decode()
        except urllib.error.HTTPError as exc:
            with exc:
                return exc.code, exc.headers.get("Server") or "", ""

    def test_installed_it_answers_and_the_doctor_s_row_fails_once_it_stops(self):
        c = self.config(url=self.url)
        rc, out = self.install(c, subprocess.run)
        self.assertEqual(rc, 0, out)
        self.assertTrue(
            one_line(out).endswith(
                f"INSTALLED: the request service on web.example.com, op's user service "
                f"rocke-monitor.service, answers on port {self.port}"
            ),
            out,
        )
        self.assertEqual(
            [x[0] for x in self.calls()], ["ssh", "rsync", "rsync", "rsync", "ssh"]
        )
        mark = self.mark()
        unit = self.units / w.UNIT
        self.assertEqual(unit.read_text(encoding="utf-8"), w.plan(c, mark).unit)
        self.assertEqual(self.systemctl("is-enabled"), "enabled")
        base = self.rhome / "rocke-monitor"
        self.assertEqual(
            (base / w.MARK_FILE).read_text(encoding="utf-8"),
            f"rocKE monitor mark: {mark}\n",
        )
        server = base / w.SERVER.name
        self.assertEqual(
            server.read_text(encoding="utf-8"), w.SERVER.read_text(encoding="utf-8")
        )
        self.assertEqual(stat.S_IMODE(server.stat().st_mode), 0o644)
        # the copies in place, none left under its new name; the site folder made, as the page's first push needs it
        self.assertEqual(
            sorted(x.name for x in base.iterdir()),
            ["rocke-monitor.mark", "site", "webhost_server.py"],
        )
        # The service answers there as itself.
        status, name, _ = self.get()
        self.assertEqual((status, name.split()[:1]), (200, ["rkmon-webhost"]))
        (base / "site" / "index.html").write_text("<p>the page</p>")
        self.assertEqual(self.get()[::2], (200, "<p>the page</p>"))
        (row,) = doctor.request_service_checks(c, IMAGE_ENV)
        self.assertEqual(
            (row.status, row.found),
            ("PASS", f"the request service on the web host answers at {self.url}"),
        )
        # Installed again, its own service, which holds the port, restarts in its own place, its previous version
        # kept beside it.
        before = self.systemctl("show", "-p", "MainPID", "--value")
        rc, out = self.install(c, subprocess.run)
        self.assertEqual(rc, 0, out)
        self.assertNotIn(
            self.systemctl("show", "-p", "MainPID", "--value"), ("0", before)
        )
        self.assertEqual(self.get()[::2], (200, "<p>the page</p>"))
        self.assertEqual(
            (base / f"{w.UNIT}.prev").read_text(encoding="utf-8"),
            w.plan(c, mark).unit,
        )
        # Once it stops, the row fails: its fix installs it, then runs the doctor again.
        self.systemctl("stop")
        (row,) = doctor.request_service_checks(c, IMAGE_ENV)
        self.assertEqual(row.status, "FAIL")
        self.assertTrue(
            row.found.startswith(
                "the request service on the web host does not answer at the team dashboard's address, "
                f"{self.url} (URLError: "
            ),
            row.found,
        )
        self.assertEqual(str(row.fix), "rkmon web-host install, then rkmon doctor")

    def test_its_previous_version_runs_again_when_the_new_one_does_not_come_up(self):
        """Installed, then upgraded to a unit whose program serves nothing: the new version does not come up, and its
        previous version goes back in place and answers again, with a line that says so; ERROR (exit 1).
        """
        c = self.config(url=self.url)
        rc, out = self.install(c, subprocess.run)
        self.assertEqual(rc, 0, out)
        unit = self.units / w.UNIT
        installed = unit.read_text(encoding="utf-8")
        with mock.patch.object(
            w, "unit_text", return_value=self.silent(c, self.mark())
        ):
            rc, out = self.install(c, subprocess.run)
        self.assertEqual(rc, 1, out)
        lines = out.splitlines()
        self.assertIn(f"{w.UNIT} did not come up:", lines)
        back = f"put the previous version of {w.UNIT} back, which runs again: answers: HTTP 200, Server rkmon-webhost "
        self.assertEqual(len([x for x in lines if x.startswith(back)]), 1, out)
        self.assertTrue(
            one_line(out).endswith(
                f"ERROR: {w.UNIT} did not come up on web.example.com (the lines above say why)"
            ),
            out,
        )
        self.assertEqual(unit.read_text(encoding="utf-8"), installed)
        self.assertEqual(
            (self.systemctl("is-active"), self.systemctl("is-enabled")),
            ("active", "enabled"),
        )
        status, name, _ = self.answering()
        self.assertEqual((status, name.split()[:1]), (200, ["rkmon-webhost"]))

    def test_a_first_install_that_does_not_come_up_is_stopped_and_disabled(self):
        c = self.config(url=self.url)
        silent = self.silent(c, host_guard.made(self.home))
        with mock.patch.object(w, "unit_text", return_value=silent):
            rc, out = self.install(c, subprocess.run)
        self.assertEqual(rc, 1, out)
        lines = out.splitlines()
        self.assertIn(f"{w.UNIT} did not come up:", lines)
        self.assertIn(
            f"stopped and disabled {w.UNIT}: no version of it ran here before", lines
        )
        self.assertEqual(
            (self.systemctl("is-active"), self.systemctl("is-enabled")),
            ("inactive", "disabled"),
        )

    def test_an_older_package_s_service_on_the_port_makes_it_refuse(self):
        """An older package's user service for the page (webhost_remote.OLDER_UNITS), its server in the install's
        folder with no mark beside it, its unit file naming the page's port: running there, or stopped and started at
        boot. The look shows it, and the install fails, before any copy, with what it found, the two ways forward and
        its owner's own (--replace-older): the older service as it was, its files unchanged, and no unit or mark of
        this deployment's on the web host."""
        c = self.config(url=self.url)
        older = remote_half().OLDER_UNITS[0]
        no_mark = "~/rocke-monitor/webhost_server.py is there, and no mark of this deployment's is beside it"
        for running, found in (
            (
                True,
                rf"port {self.port} is held by PID \d+ \(python3 \S+/webhost_server\.py .*\), which is not this "
                rf"deployment's request service; {re.escape(older)}, an older package's user service, serves port "
                rf"{self.port} \(its unit file names it\) and is active; {re.escape(no_mark)}",
            ),
            (
                False,
                rf"{re.escape(older)}, an older package's user service, serves port {self.port} \(its unit file names "
                rf"it\) and is enabled; {re.escape(no_mark)}",
            ),
        ):
            with self.subTest(running=running):
                self.systemctl("stop", unit=older)
                shutil.rmtree(self.rhome)
                self.rhome.mkdir()
                self.log.unlink(missing_ok=True)
                self.older_service(c, running)
                before = tree(self.rhome)
                rc, out = self.install(c, subprocess.run)
                self.assertEqual(rc, 4, out)
                self.assertEqual([x[0] for x in self.calls()], ["ssh"])
                lines = out.splitlines()
                state = "active, enabled" if running else "inactive, enabled"
                self.assertIn(
                    f"== {older}, an older package's: {state}; unit file: {self.units / older}",
                    lines,
                )
                self.assertRegex(
                    one_line(out),
                    rf"FAILED: web\.example\.com: {found}; nothing changed fix: {re.escape(TWO_WAYS_OLDER)}$",
                )
                self.assertEqual(tree(self.rhome), before)
                self.assertEqual(
                    self.systemctl("is-active", unit=older),
                    "active" if running else "inactive",
                )
                self.assertFalse((self.units / w.UNIT).exists())
                self.assertFalse((self.rhome / "rocke-monitor" / w.MARK_FILE).exists())
                if running:
                    status, name, _ = self.get()
                    self.assertEqual(
                        (status, name.split()[:1]), (200, ["rkmon-webhost"])
                    )

    def test_the_owner_s_ask_replaces_the_older_service_it_alone(self):
        """--replace-older, the owner's ask, an older package's service running on the port: that service alone
        stopped and disabled, its unit file left in place, and another user service that starts at boot as it was;
        the unit and the server put in place, the server the older service ran kept as the previous version, the
        mark's file beside them; the request service answers in its place: INSTALLED."""
        c = self.config(url=self.url)
        older = self.older_service(c)
        older_unit = (self.units / older).read_text(encoding="utf-8")
        other = "someone-else.service"
        (self.units / other).write_text(
            "[Service]\nExecStart=/bin/true\n", encoding="utf-8"
        )
        self.systemctl("enable", unit=other)
        rc, out = self.install(c, subprocess.run, replace_older=True)
        self.assertEqual(rc, 0, out)
        self.assertIn(
            f"stopped and disabled {older}, an older package's service on port {self.port}, as asked: {w.UNIT} "
            "takes its place",
            out.splitlines(),
        )
        self.assertTrue(
            one_line(out).endswith(
                f"INSTALLED: the request service on web.example.com, op's user service {w.UNIT}, answers on port "
                f"{self.port}"
            ),
            out,
        )
        self.assertEqual(
            [x[-1].split()[6] for x in self.calls() if x[0] == "ssh"],
            [w.OLDER_REPLACE, w.OLDER_REPLACE],
        )
        self.assertEqual(
            (
                self.systemctl("is-active", unit=older),
                self.systemctl("is-enabled", unit=older),
            ),
            ("inactive", "disabled"),
        )
        self.assertEqual((self.units / older).read_text(encoding="utf-8"), older_unit)
        self.assertEqual(self.systemctl("is-enabled", unit=other), "enabled")
        self.assertEqual(
            (self.systemctl("is-active"), self.systemctl("is-enabled")),
            ("active", "enabled"),
        )
        mark = self.mark()
        base = self.rhome / "rocke-monitor"
        self.assertEqual(
            (self.units / w.UNIT).read_text(encoding="utf-8"), w.plan(c, mark).unit
        )
        self.assertEqual(
            (base / w.SERVER.name).read_text(encoding="utf-8"),
            w.SERVER.read_text(encoding="utf-8"),
        )
        self.assertEqual(
            (base / f"{w.SERVER.name}.prev").read_text(encoding="utf-8"), OLDER_SERVER
        )
        self.assertEqual(
            (base / w.MARK_FILE).read_text(encoding="utf-8"),
            f"rocKE monitor mark: {mark}\n",
        )
        status, name, _ = self.answering()
        self.assertEqual((status, name.split()[:1]), (200, ["rkmon-webhost"]))

    def test_the_owner_s_ask_puts_the_older_service_back_when_the_new_one_does_not_come_up(
        self,
    ):
        """--replace-older, and the request service does not come up: it is stopped and disabled, the older
        service's server back in its place, and the older service as it was, running and enabled, which answers
        again; ERROR (exit 1)."""
        c = self.config(url=self.url)
        older = self.older_service(c)
        silent = self.silent(c, host_guard.made(self.home))
        with mock.patch.object(w, "unit_text", return_value=silent):
            rc, out = self.install(c, subprocess.run, replace_older=True)
        self.assertEqual(rc, 1, out)
        lines = out.splitlines()
        self.assertIn(
            f"stopped and disabled {w.UNIT}: no version of it ran here before", lines
        )
        self.assertIn(
            f"put {older}, an older package's, back as it was: active, enabled", lines
        )
        self.assertEqual(
            (self.systemctl("is-active"), self.systemctl("is-enabled")),
            ("inactive", "disabled"),
        )
        self.assertEqual(
            (
                self.systemctl("is-active", unit=older),
                self.systemctl("is-enabled", unit=older),
            ),
            ("active", "enabled"),
        )
        base = self.rhome / "rocke-monitor"
        self.assertEqual(
            (base / w.SERVER.name).read_text(encoding="utf-8"), OLDER_SERVER
        )
        self.assertFalse((base / f"{w.SERVER.name}.prev").exists())
        status, name, _ = self.answering()
        self.assertEqual((status, name.split()[:1]), (200, ["rkmon-webhost"]))

    def test_an_install_that_wrote_no_mark_is_upgraded_in_its_place_and_marked(self):
        """The request service as an install of this package that wrote no mark left it, running: its unit file
        without the mark's line, with other comments, and the server this package installs. The install proves it
        this deployment's own (its look says by what), and upgrades it in its place: INSTALLED, the unit and the
        mark's file now carry the mark, its previous unit kept beside the server, and it answers again, restarted.
        """
        c = self.config(url=self.url)
        p = w.plan(c, OTHER_MARK)
        unmarked = "# the unit as an install that wrote no mark left it\n" + "".join(
            x for x in p.unit.splitlines(keepends=True) if not x.startswith("#")
        )
        base = self.rhome / p.base
        (self.rhome / p.site).mkdir(parents=True)
        (base / w.SERVER.name).write_text(
            w.SERVER.read_text(encoding="utf-8"), encoding="utf-8"
        )
        self.units.mkdir(parents=True)
        (self.units / w.UNIT).write_text(unmarked, encoding="utf-8")
        self.systemctl("enable")
        self.systemctl("restart")
        self.answering()
        before = self.systemctl("show", "-p", "MainPID", "--value")
        rc, out = self.install(c, subprocess.run)
        self.assertEqual(rc, 0, out)
        self.assertIn(
            f"== {w.UNIT}: active; unit file: {self.units / w.UNIT}, no mark, and the text this deployment's "
            "install writes",
            out.splitlines(),
        )
        self.assertTrue(
            one_line(out).endswith(
                f"INSTALLED: the request service on web.example.com, op's user service {w.UNIT}, answers on port "
                f"{self.port}"
            ),
            out,
        )
        mark = self.mark()
        self.assertNotEqual(mark, OTHER_MARK)
        self.assertEqual(
            (self.units / w.UNIT).read_text(encoding="utf-8"), w.plan(c, mark).unit
        )
        self.assertEqual(
            (base / w.MARK_FILE).read_text(encoding="utf-8"),
            f"rocKE monitor mark: {mark}\n",
        )
        self.assertEqual(
            (base / f"{w.UNIT}.prev").read_text(encoding="utf-8"), unmarked
        )
        self.assertNotIn(
            self.systemctl("show", "-p", "MainPID", "--value"), ("0", before)
        )
        self.assertEqual(
            (self.systemctl("is-active"), self.systemctl("is-enabled")),
            ("active", "enabled"),
        )
        status, name, _ = self.answering()
        self.assertEqual((status, name.split()[:1]), (200, ["rkmon-webhost"]))


class Quiet(http.server.SimpleHTTPRequestHandler):
    """http.server's own handler, logging nothing: another server than the request service."""

    def log_message(self, *args):
        pass


class SaysSsh(socketserver.StreamRequestHandler):
    """A program that does not answer in HTTP: once the request is read, an ssh server's first line, then the
    connection closed."""

    def handle(self):
        while self.rfile.readline() not in (b"\r\n", b"\n", b""):
            pass
        self.wfile.write(b"SSH-2.0-OpenSSH_9.6\r\n")


class TestTheDoctorsRow(InstallBase):
    """Check 7: with "publish", live and the priority box on, the doctor asks the request service at the
    team dashboard's address, from where it runs (in the container, from the container); no row otherwise.
    """

    def test_no_row_while_the_web_host_needs_no_service_or_nothing_is_pushed(self):
        asked = []
        off = self.config()
        off["features"]["dashboards"]["team"]["enabled"] = False
        for c in (
            self.config(delivery="serve"),
            self.config(box=False),
            self.config(mode="prototype"),
            self.config(url=" "),
            off,
        ):
            self.assertEqual(
                doctor.request_service_checks(c, IMAGE_ENV, answering=asked.append),
                [],
            )
        self.assertEqual(asked, [])

    def test_its_row_passes_while_the_service_answers_else_fails_with_the_install(self):
        """PASS while the service answers; while nothing answers, a FAIL whose fix is the install, which looks before
        it changes anything; while another server answers, or a program that does not answer in HTTP
        (web_host_install.OtherServer), a FAIL whose fix is the two ways forward, never the install.
        """
        c = self.config()
        asked = []
        (row,) = doctor.request_service_checks(
            c, IMAGE_ENV, answering=lambda url: asked.append(url) or ""
        )
        self.assertEqual(asked, [URL])
        self.assertEqual(
            (row.name, row.status, row.found, row.fix),
            (
                "team dashboard",
                "PASS",
                f"the request service on the web host answers at {URL}",
                None,
            ),
        )
        why = "URLError: [Errno 111] Connection refused"
        for env, fix in (
            (IMAGE_ENV, "rkmon web-host install, then rkmon doctor"),
            (HOST_ENV, "rkmon web-host install, then rkmon doctor"),
        ):
            with self.subTest(env=env):
                (row,) = doctor.request_service_checks(
                    c, env, answering=lambda url: why
                )
                self.assertEqual(
                    (row.name, row.status, row.found, str(row.fix)),
                    (
                        "team dashboard",
                        "FAIL",
                        "the request service on the web host does not answer at the team dashboard's address, "
                        f"{URL} ({why})",
                        fix,
                    ),
                )
        for other in (
            "another server answers there: nginx/1.24.0",
            "another server answers there, naming none",
            "another program answers there, not in HTTP (BadStatusLine: SSH-2.0-OpenSSH_9.6)",
        ):
            for env in (IMAGE_ENV, HOST_ENV):
                with self.subTest(other=other, env=env):
                    (row,) = doctor.request_service_checks(
                        c, env, answering=lambda url: w.OtherServer(other)
                    )
                    self.assertEqual(
                        (row.status, row.found, str(row.fix)),
                        (
                            "FAIL",
                            "the request service on the web host does not answer at the team dashboard's address, "
                            f"{URL} ({other})",
                            TWO_WAYS,
                        ),
                    )
                    self.assertNotIn("web-host install", str(row.fix))

    def test_the_dashboards_checks_ask_it_the_admin_dashboard_on_or_off(self):
        for admin in (False, True):
            with self.subTest(admin=admin):
                c = self.config()
                c["features"]["dashboards"]["admin"] = {"enabled": admin}
                rows = doctor.web_checks(
                    c, HOST_ENV, answers=lambda h, p: False, answering=lambda url: ""
                )
                self.assertIn(
                    ("team dashboard", "PASS"), [(r.name, r.status) for r in rows]
                )

    def test_it_asks_for_the_service_by_its_own_name(self):
        """web_host_install.answering, at the root of the service's port, where it serves the site folder (as the
        unit's --directory): "" for an answer whose Server header names the service; else why not: another server's
        answer, none, or an address it cannot ask.
        """
        site = self.d / "site"
        site.mkdir()
        (site / "index.html").write_text("<p>the page</p>")
        mod = webserve._webhost()
        mod.Handler.log_message = lambda *args: None
        service = served(
            self,
            mod.make_server(str(site), str(self.d / "requests.jsonl"), 0, "127.0.0.1"),
        )
        self.assertEqual(w.answering(f"{service}/"), "")
        plain = served(
            self,
            http.server.ThreadingHTTPServer(
                ("127.0.0.1", 0), functools.partial(Quiet, directory=str(site))
            ),
        )
        said = w.answering(f"{plain}/")
        self.assertTrue(
            said.startswith("another server answers there: SimpleHTTP/"), said
        )
        self.assertIsInstance(said, w.OtherServer)
        # A program that does not answer in HTTP: another, too.
        not_http = served(self, socketserver.TCPServer(("127.0.0.1", 0), SaysSsh))
        said = w.answering(f"{not_http}/")
        self.assertEqual(
            said,
            "another program answers there, not in HTTP (BadStatusLine: SSH-2.0-OpenSSH_9.6)",
        )
        self.assertIsInstance(said, w.OtherServer)
        said = w.answering(f"http://127.0.0.1:{sandbox.closed_port(self)}/")
        self.assertTrue(said.startswith("URLError: "), said)
        self.assertIn("Connection refused", said)
        self.assertNotIsInstance(said, w.OtherServer)
        said = w.answering("not an address")
        self.assertTrue(said.startswith("ValueError: unknown url type"), said)
        self.assertNotIsInstance(said, w.OtherServer)


class TestTheLook(InstallBase):
    """rk web-host-install --look (look_rows): the install's steps up to its look and the look itself, which change
    nothing and make no mark, in prototype and in standby too: its one row, named ROW; none where it does not look.
    """

    def test_nothing_in_the_way_passes_and_nothing_changes(self):
        """The look alone, over the web host's key, under the mark the state keeps, none made (NO_MARK while there is
        none): a PASS that names what the install would change."""
        passed = (
            w.ROW,
            "PASS",
            "nothing on web.example.com that rkmon web-host install would change is another's: port 8080, the user "
            "service rocke-monitor.service, the folder rocke-monitor",
            None,
        )
        state_store.set(self.home, "standby.on", True)
        for mode, mark in (("live", ""), ("prototype", ""), ("live", MARK)):
            with self.subTest(mode=mode, mark=mark):
                c = self.config(mode, mark=mark)
                host = Host((0, LOOK, None))
                (row,) = w.look_rows(c, run=host)
                self.assertEqual((row.name, row.status, row.found, row.fix), passed)
                ((argv, kw),) = host.calls
                remote = w.plan(c, mark).remote(install=False)
                self.assertEqual(
                    argv,
                    [
                        *publish.ssh_argv(c),
                        "-o",
                        "LogLevel=ERROR",
                        TARGET,
                        shlex.join(remote),
                    ],
                )
                self.assertTrue(
                    argv[-1].startswith(f"python3 - --status {mark or w.NO_MARK} "),
                    argv[-1],
                )
                self.assertEqual(kw["timeout"], w.LOOK_TIMEOUT_S)
        self.assertIs(self.mark(), registry.MISSING)

    def test_what_is_not_its_own_fails_with_the_two_ways_forward(self):
        """Something in the install's way that is not this deployment's: a FAIL with what the look found, as the
        install's refusal says it, and the two ways forward; an older package's service among it, its owner's own way
        too (--replace-older)."""
        held = "  PID 4242: python3 -m http.server 8080\n"
        clash = (
            "port 8080 is held by PID 4242 (python3 -m http.server 8080), which is not this deployment's request "
            "service"
        )
        older = (
            f"{remote_half().OLDER_UNITS[0]}, an older package's user service, serves port 8080 (its unit file "
            "names it) and is active"
        )
        for code, said, fix in (
            (w.REMOTE_CLASH, clash, TWO_WAYS),
            (w.REMOTE_CLASH_OLDER, older, TWO_WAYS_OLDER),
        ):
            with self.subTest(code=code):
                host = Host((code, f"{LOOK}{held}{said}; nothing changed\n", None))
                (row,) = w.look_rows(self.config(), run=host)
                self.assertEqual(
                    (row.name, row.status, row.found, str(row.fix)),
                    (w.ROW, "FAIL", f"web.example.com: {said}", fix),
                )
                self.assertEqual(len(host.calls), 1)
        self.assertIs(self.mark(), registry.MISSING)

    def test_an_earlier_step_not_done_is_a_skip_with_its_command(self):
        """The web host's own key not recorded (in live, rkmon login records it; in prototype, the key set again), or
        the key not set: a SKIP with the command that does it, as the install names it; nothing asked. key_rows: the
        row of the key not set, which the host shows before the key can be set, as the operator types the command.
        """
        unrecorded = (
            "not looked at yet: the web host's own key is not recorded, so ssh does not reach "
            "web.example.com ("
        )
        for c, found in (
            (
                self.config(keys=()),
                unrecorded + "rkmon login shows it, and records it once you accept it)",
            ),
            (
                self.config("prototype", keys=()),
                unrecorded
                + "rkmon secret web_host_ssh_key FILE sets the key again, shows the web host's own key, and records it "
                "once you accept it)",
            ),
        ):
            with self.subTest(found=found):
                host = Host()
                rows = w.look_rows(c, run=host)
                self.assertEqual(
                    [(r.name, r.status, r.found, r.fix) for r in rows],
                    [(w.ROW, "SKIP", found, None)],
                )
                self.assertEqual(host.calls, [])
        not_set = (
            "not looked at yet: web_host_ssh_key is not set (rkmon secret web_host_ssh_key, and give an SSH private "
            "key: the whole key file, from its BEGIN line to its END line)"
        )
        self.key.unlink()
        host = Host()
        rows = w.look_rows(self.config(), run=host)
        self.assertEqual([(r.status, r.found) for r in rows], [("SKIP", not_set)])
        self.assertEqual(host.calls, [])
        self.assertEqual(w.key_rows(self.config()), rows)
        (row,) = w.key_rows(self.config(), {"RKMON_WRAPPER": "./rkmon"})
        self.assertIn(
            "is not set (./rkmon secret web_host_ssh_key, and give ", row.found
        )

    def test_a_look_that_stops_is_a_skip(self):
        """What stops the look (ssh, no python3, one too old, too long a wait, no ssh) is a SKIP that names the install,
        which meets it again before it changes anything; a setting the install cannot use, a SKIP with its fix,
        nothing asked."""
        again = "; rkmon web-host install looks again before it changes anything"
        for answers, found in (
            (
                [(255, "op@web.example.com: Permission denied (publickey).\n", None)],
                "ssh did not reach op@web.example.com (op@web.example.com: Permission denied (publickey).)",
            ),
            (
                [(127, "bash: line 1: python3: command not found\n", None)],
                "web.example.com has no python3, which the request service runs on (3.6 or newer)",
            ),
            (
                [(4, f"{OLD_PYTHON}\n", None)],
                "web.example.com: python3 here is 3.5, and the request service needs 3.6 or newer",
            ),
            (
                [subprocess.TimeoutExpired("ssh", w.LOOK_TIMEOUT_S)],
                "the look at what serves port 8080 on web.example.com took more than 60 seconds",
            ),
            (
                [FileNotFoundError(2, "No such file or directory", "ssh")],
                "ssh did not start ([Errno 2] No such file or directory: 'ssh')",
            ),
        ):
            with self.subTest(found=found):
                host = Host(*answers)
                (row,) = w.look_rows(self.config(), run=host)
                self.assertEqual(
                    (row.status, row.found, row.fix),
                    ("SKIP", f"not looked at: {found}{again}", None),
                )
                self.assertEqual(len(host.calls), 1)
        host = Host()
        (row,) = w.look_rows(
            self.config(url="https://dash.example.com/team/"), run=host
        )
        self.assertEqual(
            (row.status, row.found),
            (
                "SKIP",
                f"not looked at: {HTTP} (fix it in your deploy settings file, then rkmon confirm and rkmon apply)",
            ),
        )
        self.assertEqual(host.calls, [])

    def test_no_row_where_it_does_not_look(self):
        """No row, nothing asked, while the team dashboard goes to no web host (off, or no web host named), the monitor
        serves it, or priority requests are off, and the web host needs the request service only for them.
        """
        off = self.config()
        off["features"]["dashboards"]["team"]["enabled"] = False
        for c in (
            self.config(delivery="serve"),
            self.config(box=False),
            self.config(host=""),
            off,
        ):
            with self.subTest(c=c["publish"]["html"].get("host")):
                host = Host()
                self.assertFalse(w.looks(c))
                self.assertEqual(w.look_rows(c, run=host), [])
                self.assertEqual(host.calls, [])
        self.assertTrue(w.looks(self.config()))

    def test_in_the_container_the_writer_alone_looks(self):
        """The monitor's rk in the container, which does not read the web host's key: a SKIP that names the host's
        command, whose look the writer runs; nothing asked."""
        host = Host()
        with mock.patch.dict(
            os.environ,
            {
                writer.BROKER_VAR: "/opt/rkmon/docker/rk_write.py",
                "RKMON_CONTAINER": "1",
            },
        ):
            rows = w.look_rows(self.config(), run=host)
        self.assertEqual(
            [(r.status, r.found) for r in rows],
            [
                (
                    "SKIP",
                    "not looked at: the writer alone reads the web host's key, and rkmon check asks it from the host",
                )
            ],
        )
        self.assertEqual(host.calls, [])

    def test_rk_prints_its_rows_as_json(self):
        """`rk web-host-install --look`: look_rows' rows for the configuration rk runs on, as JSON (checks' form), exit
        0; with --replace-older too, a usage error, and nothing looked at."""
        import contextlib

        import rkmon
        from rkmon_lib import checks, container_layout

        (self.home / "config.json").write_text(
            json.dumps(
                {
                    "repo": "acme/widgets",
                    "rocke_path": "a/b/rocke",
                    "operator": {"github_login": "<user_login>"},
                    "scope": {"labels": ["team: widgets"]},
                    "paths": {"working_dir": str(self.work)},
                }
            ),
            encoding="utf-8",
        )
        row = checks.Check(w.ROW, "SKIP", "not looked at yet: a made-up reason")
        seen = []
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(
            doctor, "deployment_image", return_value=False
        ), mock.patch.object(
            container_layout, "IMAGE_VENV", str(self.d / "no-venv")
        ), mock.patch.object(
            w, "look_rows", lambda cfg: seen.append(cfg) or [row]
        ), contextlib.redirect_stdout(
            out
        ), contextlib.redirect_stderr(
            err
        ):
            self.assertEqual(rkmon.main(["web-host-install", "--look"]), 0)
            self.assertEqual(json.loads(out.getvalue()), [checks.check_to_json(row)])
            self.assertEqual(seen[0]["repo"], "acme/widgets")
            with self.assertRaises(SystemExit) as stopped:
                rkmon.main(["web-host-install", "--look", "--replace-older"])
        self.assertEqual(stopped.exception.code, 2)
        self.assertIn("not allowed with argument", err.getvalue())
        self.assertEqual(len(seen), 1)


class TestTheCheckSRow(InstallBase):
    """rkmon check's row of the team dashboard's web host (docker/rkmon web_host_rows), for the configuration the
    checked file makes: the install's look, asked of the writer in a one-off container of the image the file names,
    handed the layer the file makes; only where that makes no Docker object that stays, else a SKIP that says why.
    """

    def setUp(self):
        super().setUp()
        import importlib.machinery

        path = str(ROOT / "docker" / "rkmon")
        loader = importlib.machinery.SourceFileLoader("rkmon_wrapper", path)
        mod = importlib.util.module_from_spec(
            importlib.util.spec_from_loader("rkmon_wrapper", loader)
        )
        loader.exec_module(mod)
        self.wrapper = mod.Wrapper(path)
        self.plan = mock.Mock(
            layer={
                "container": {
                    "image": {"registry": "", "name": "example/rkmon", "tag": "2"}
                }
            }
        )

    def rows(
        self, c=None, dry=0, volume=True, labels=None, size=0, walked=None, **more
    ):
        """web_host_rows for C (the test configuration) and a deploy settings file, with stand-ins for what it asks:
        the writer's volume here (VOLUME), the image's labels (LABELS: None while it is not here), the layer's size
        over one variable's limit (SIZE: 0 within it), and the walk's one-off (WALKED: its (exit, output); None, never
        run). (its rows, the walk's calls)."""
        wr, calls = self.wrapper, []
        wr.dry = dry

        def walk(*args, **kw):
            calls.append((args, kw))
            if walked is None:
                raise AssertionError("a one-off container ran")
            return walked

        patches = [
            mock.patch.object(wr, "writer_volume", return_value=volume),
            mock.patch.object(wr, "file_plan", return_value=self.plan),
            mock.patch.object(wr, "image_labels", return_value=labels),
            mock.patch.object(wr, "oversized", return_value=size),
            mock.patch.object(wr, "first_tick_recorded", return_value=False),
            mock.patch.object(wr, "walk_inside", side_effect=walk),
            *(mock.patch.object(wr, k, **v) for k, v in more.items()),
        ]
        for p in patches:
            p.start()
        try:
            rows = wr.web_host_rows(
                self.config() if c is None else c, "/srv/deploy/rkmon-deploy.yaml"
            )
        finally:
            for p in reversed(patches):
                p.stop()
        return rows, calls

    def test_the_writer_looks_in_a_one_off_handed_the_file_s_layer(self):
        """With the volume of the writer's logins and the image the file names here: rk web-host-install --look as the
        writer, in the walk's one-off container of the file's plan (walk_inside: its image, its layer); its rows as
        it gives them."""
        from rkmon_lib import checks

        found = checks.Check(
            w.ROW,
            "FAIL",
            "web.example.com: port 8080 is held by PID 4242",
            host_guard.web_host_fix(),
        )
        rows, calls = self.rows(
            labels={},
            walked=(
                0,
                "entry point line\n" + json.dumps([checks.check_to_json(found)]),
            ),
        )
        self.assertEqual(rows, [found])
        self.assertEqual(
            calls,
            [
                (
                    ("rk", "web-host-install", "--look"),
                    {"user": "rkwrite", "quiet": True, "plan": self.plan},
                )
            ],
        )

    def test_a_skip_that_says_why_where_it_does_not_look_yet(self):
        """Before this host has the volume of the writer's logins: the key not set yet, as key_rows says it; under
        --dry-run, which starts no one-off container; the image the file names not here, with deploy step 4, its pull
        where the file names a registry; a layer longer than one variable carries; the file not read again; a look that
        gives no rows. None runs a one-off container but the last."""
        from rkmon_lib import steps

        rows, calls = self.rows(volume=False)
        self.assertEqual(rows, w.key_rows(self.config()))
        load, pull = steps.step_command(steps.DEPLOY_STEPS[3]), steps.step_command(
            steps.DEPLOY_STEPS[3], "image pull"
        )
        again = "rkmon web-host install looks again before it changes anything"
        for how, found in (
            (
                {"dry": 1},
                "not looked at: the web host is looked at through a one-off container, which --dry-run does not "
                "start: looked at when you run the command without --dry-run",
            ),
            (
                {},
                "not looked at yet: the web host is looked at through the image example/rkmon:2, which is not on this "
                f"host yet: looked at once {load} has put it here",
            ),
            (
                {"labels": {}, "size": 200000},
                "not looked at: /srv/deploy/rkmon-deploy.yaml makes a layer of 200000 bytes, more than the "
                f"{w.container_layout.HANDED_LAYER_MAX} that one variable hands a one-off container",
            ),
            (
                {"labels": {}, "file_plan": {"side_effect": OSError(2, "gone")}},
                "not looked at: /srv/deploy/rkmon-deploy.yaml cannot be read again",
            ),
            (
                {
                    "labels": {},
                    "walked": (1, "Traceback (most recent call last):\nOSError: x\n"),
                },
                f"not looked at: the look gave no rows (exit 1: OSError: x); {again}",
            ),
            (
                {"labels": {}, "walked": (0, "no rows here")},
                f"not looked at: the look gave no rows (exit 0: no rows here); {again}",
            ),
        ):
            with self.subTest(found=found[:40]):
                rows, calls = self.rows(**how)
                self.assertEqual(
                    [(r.name, r.status, r.found, r.fix) for r in rows],
                    [(w.ROW, "SKIP", found, None)],
                )
                self.assertEqual(len(calls), 1 if "walked" in how else 0)
        self.plan.layer["container"]["image"]["registry"] = "registry.example.com"
        (row,), _ = self.rows()
        self.assertIn(f"looked at once {pull} has put it here", row.found)

    def test_no_row_and_nothing_asked_where_it_does_not_look(self):
        """With priority requests off, or the page served by the monitor itself: no row, and docker is asked nothing
        (not even whether the writer's volume is here)."""
        for c in (self.config(box=False), self.config(delivery="serve")):
            with self.subTest(c=c["team_dashboard"]["mode"]):
                rows, calls = self.rows(
                    c, writer_volume={"side_effect": AssertionError("docker asked")}
                )
                self.assertEqual((rows, calls), ([], []))


class TestTheOneInstaller(unittest.TestCase):
    def test_the_package_installs_the_request_service_one_way(self):
        """`rkmon web-host install` replaces the tool that read config.json: that tool is gone, and the
        skill's row names the command, which the operator runs from the host and the guard refuses to the session.
        """
        self.assertFalse((ROOT / "tools" / "deploy_webhost.py").exists())
        skill = ROOT / "agentic" / "skills" / "rocke-monitor" / "commands.md"
        (row,) = [
            line
            for line in skill.read_text(encoding="utf-8").splitlines()
            if line.startswith("| `web-host install` |")
        ]
        self.assertIn("runs it from a shell on the host: `rkmon web-host install`", row)
        self.assertIn(f"the guard refuses `rk {writer.WEB_HOST_INSTALL}` to you", row)
        self.assertNotIn("deploy_webhost", skill.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()

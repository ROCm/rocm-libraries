# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""What `rkmon web-host install` puts on the team's web host: the request service, which serves the
published team dashboard and takes the priority requests other teams make on it (tools/webhost_server.py), run as the
user service UNIT under the web host login's own account.

`plan(cfg, mark=None) -> Plan`, from the running configuration CFG (rkmon_lib/runtime_config.py) by the registry's
names: the team dashboard's delivery (team_dashboard.mode), the web host (publish.html.host), its login
(publish.html.user), the site folder (publish.html.site), the page's public address (publish.html.url) and the requests
file the site folder gives while priority requests are on (publish.html.requests, a derived path), each path relative
to the login's home; and MARK, the deployment's mark (rkmon_lib/host_guard.py), CFG's when None, "" for none yet.
It reads no configuration file, only the package's own files: SERVER and UNIT_TEMPLATE (OSError when one is missing).
ValueError says why there is no plan: `nothing_to_install`'s reason; a blank setting; a path the writer refuses
(publish.target_refusal), or one with a part that is not a plain name (publish.PLAIN_NAME; in the requests file's name,
each of the site folder's names that derived.FOLDER_SIGN joins), which the unit's command line and the remote half take
as it is; a public address the service does not serve the page at (service_address). Each reason names a setting by the
deploy settings file's key, and a path the site folder gives (the page, the requests file) by the site folder's.

`service_address(text) -> (port, origin)`: the public address TEXT's port and origin, as the plan takes them; Unserved,
a ValueError, for an address the service does not serve the page at: one that is not http:// with a port from
FIRST_PORT to 65535 (the service serves the page itself, over plain http, on a port the login may open); one that names
no host, or whose host is neither an IP address nor a name of letters, digits, "." and "-" (HOST_NAME, in its IDNA
form), which the unit's command line takes as it is; one with a path other than "/", for the service serves the site
folder at the root of its own port. Its `give` is the address to give in its place when one follows from TEXT (its
origin, then "/"), else "". The confirm's check 7 asks it too, while the web host needs the service
(rkmon_lib/coherence.py): GIVE says what to give, in a fix's words.

`Plan`:
- host, user: where the install logs in.
- base: the site folder's first folder, which holds the mark's file, the server and the new copies.
- site, requests: the served folder and the requests file.
- port, bind, origin: the public address's port, the address the service listens on (every address the web host
  has: container_layout.EVERY_ADDRESS) and the page's origin, the one the service takes requests from: the address's
  origin as a browser sends it, which the service compares as it is (its host in lower case, a name in its IDNA form,
  an IPv6 address in brackets; then the port, never http's own).
- mark: the deployment's mark, "" for none yet.
- unit: the unit's text, UNIT_TEMPLATE with each @NAME@ filled in, the mark's line among them.
- copies: the files to copy, each a Copy(dest, text), DEST relative to the login's home, each in BASE: the mark's file
  (MARK_FILE: host_guard.line, which makes the install's files there this deployment's own), then the server and the
  unit under their NEW names, which the remote half puts in place. None of them is ever written over another's: the
  look before the copies refuses a MARK_FILE that carries another mark, and a new copy where neither a MARK_FILE nor
  a proof (below) makes the files there this deployment's own.
- `remote(install=True, replace_older=False)`: the command the install runs on the web host, with the remote half
  (REMOTE) on its standard input: `python3 - MODE MARK TEXT SERVERS OLDER BASE SITE REQUESTS PORT`, MARK NO_MARK while
  there is none. MODE is --yes, which installs the service or upgrades its own, or --status, which only looks. TEXT
  (`text_digest` of the unit) and SERVERS (SHIPPED_SERVERS, with commas between them) prove an install of this
  package that wrote no mark this deployment's own: a unit with no mark whose text, its comments aside, is this plan's,
  and beside it a server this package installs. OLDER is OLDER_REPLACE with REPLACE_OLDER, the owner's ask that the
  install replace an older package's service for the page that holds the port, else OLDER_KEEP.

`text_digest(text) -> str`: the digest of a unit's TEXT, its comments aside, as the remote half's own copy of it
computes it from a unit file (a test holds the two the same).

`nothing_to_install(cfg) -> str`: why the web host needs nothing installed, "" when it needs the service: the monitor
serves the team dashboard and its priority requests itself (delivery "serve"), or priority requests are off, and the
web host needs the service only for them (publish.takes_requests).

`deploy_keys() -> tuple`: the deploy settings file's keys the plan is made from: the delivery, each of SETTINGS' and
the priority requests' switch, which gives the requests file. The service on the web host takes a change of one only
when the install runs again, after apply: the confirm says so under the change (rkmon_lib/confirm.py change_lines).

`unit_text(template, values) -> str`: TEMPLATE with each @NAME@ replaced by VALUES[NAME]; ValueError for a NAME that
VALUES lacks.

`install(cfg, run=subprocess.run, out=None, replace_older=False) -> int`: `rk web-host-install [--replace-older]`,
the plan put on the web host over ssh with the web host's key, which trusts the web host by its own keys the state
records alone (publish.ssh_argv), and says its errors alone (SSH_ERRORS_ONLY); in the container the writer runs it, as
`rkmon web-host install` asks from the host. REPLACE_OLDER: the owner's ask that it replace an older package's service
for the page that holds the port, which the remote half stops and disables, that service alone. Its steps, each
failure naming its own: the deployment's mark, made the first time (host_guard.made); the look (REMOTE with --status:
ssh reaches the web host, its login runs python3, that python3 runs the service, and nothing in the install's way is
another's), the copies (rsync over the same ssh: publish's own), then REMOTE with --yes, whose lines are
printed before the outcome. The outcome
(rkmon_lib/outcome.py): INSTALLED; NOTHING TO DO for `nothing_to_install`'s reason; REFUSED where this process does not
read the web host's key (logins.here: the monitor's rk in the container), and in standby (features.standby), since the
monitor you moved from may still use the web host; FAILED, nothing changed, for a plan that cannot be made (its reason;
the fix, doctor.cannot_run_fix: the settings fixed in the deploy settings file), the key or the web host's own key not
set yet (exit 3: an earlier step's, with the command that sets it), a mark that cannot be kept (the state's own fix), a
look that fails, a look or a step REMOTE refuses (REMOTE_REFUSED: its last line names the step), or something in the
install's way that is not this deployment's (REMOTE_CLASH: the look's lines, then its last line, which names each of
them; the fix, host_guard.web_host_fix: the two ways forward; REMOTE_CLASH_OLDER, an older package's service for the
page among them: the fix names REPLACE_OLDER too, for when that service is the owner's); ERROR, part-way, for a copy
that fails, a service that does not come up (REMOTE has put back what was there, as it was: its previous version, or
a first one stopped, and an older service it replaced), or an ssh that fails during the install; INTERRUPTED at a
Ctrl-C, with what it leaves on the web host: nothing changed before the copies;
during them, some of the copies, and the unit as it was; once REMOTE installs, a unit that may not run. RUN runs ssh
and rsync; OUT takes what it prints.

`InTheWay`: the outcome.Stopped of something in the install's way that is not this deployment's (REMOTE_CLASH,
REMOTE_CLASH_OLDER), where the install and its look stop.

`looks(cfg) -> bool`: whether the install's look has a row (look_rows, and docker/rkmon web_host_rows first): the
team dashboard goes to a web host (publish.to_web_host: on, published, a web host named) and the web host needs the
service (`nothing_to_install`: priority requests on). With them off, nothing looks at what serves the page's port.

`look_rows(cfg, run=subprocess.run) -> list`: `rk web-host-install --look` (LOOK), the install's steps up to its look
and the look itself, which change nothing on the web host, under the mark the state keeps (none is made: NO_MARK while
there is none), in standby too: its row, named ROW, which `rkmon check` shows (docker/rkmon web_host_rows asks the
writer for it, in a one-off container handed the layer the checked settings file makes). No row but where it `looks`.
PASS when nothing in the install's way is another's; FAIL for something there that is not this deployment's
(InTheWay: what the look found, and the two ways forward, as the install's refusal gives them); else a SKIP that says
why the look did not run or finish: the key or the web host's own key not set yet, with the command that sets it
(`key_rows(cfg, environ)`: that row for a key that is not set, as the operator types it where ENVIRON's wrapper name
says), a setting it cannot use, with its fix, what stopped the look, which the install meets again before it changes
anything, or, in the container, a user that is not the writer, which alone reads the web host's key.

`install_command(environ=os.environ, replace_older=False)`: the command that installs the request service, as the
operator types it on the host: `<wrapper> web-host install`, REPLACE_OLDER after it when asked (the writer runs it in
the container: `wrapper_command`).

`answering(url, timeout=ANSWER_TIMEOUT_S) -> str`: "" when the request service answers a GET of URL, the team
dashboard's address, from where it is asked (the doctor: in the container, from the container; check 7):
an answer whose Server header names the service (SERVER's own name), whatever its status: the confirm keeps the address
at the root of the service's port (service_address), where it serves the site folder, an empty one too; else why not, in
a few words: nothing answered (the network's reason), an address it cannot ask, or another program answered, in HTTP
or not (OtherServer, whose row in the doctor gives the two ways forward, never the install).

The web host runs SERVER and REMOTE on its own Python, 3.6 or newer: they import nothing from the package.
"""

from __future__ import annotations

import hashlib
import http.client
import ipaddress
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from typing import NamedTuple

from . import (
    container_layout,
    derived,
    host_guard,
    outcome,
    paths,
    publish,
    registry,
    wrapping,
)
from .coherence import TEAM

TOOLS = paths.PACKAGE / "tools"
# The request service, copied to the web host; the user service that runs it, as its template with each @NAME@ to fill
# in; and the install's half on the web host, which runs there from its standard input.
SERVER = TOOLS / "webhost_server.py"
UNIT_TEMPLATE = TOOLS / "rocke-monitor.service"
REMOTE = TOOLS / "webhost_remote.py"
UNIT = UNIT_TEMPLATE.name  # the user service's name on the web host
# In BASE on the web host: the mark's file, beside the server (REMOTE's MARK_FILE); the end of the name a copy takes
# until REMOTE puts it in place (its NEW).
MARK_FILE = "rocke-monitor.mark"
NEW = ".new"
NO_MARK = "none"  # REMOTE's word for the mark while the deployment has none
# The digest (sha256) of each version of the server (SERVER) this package installs as UNIT's, or has installed: a copy
# with no mark beside it, under a unit of this deployment's with none, is this deployment's own when it is one of
# them. The current one is among them (a test holds it); an earlier one stays, as an install that wrote no mark may
# have left it.
SHIPPED_SERVERS = (
    "b8f6cc9ed72d7015da6c1548b806f9d43d0eeb4be78cfdee0b6a65e080f04cba",
    "c21a0e3f07021d473874f50e2b274dc333af14cb78f7454ef28de8fd77bdcd58",
)
# The owner's ask that the install replace an older package's service for the page that holds the port: the option of
# `rk web-host-install` and `rkmon web-host install`, and REMOTE's OLDER word for it (its REPLACE), else OLDER_KEEP.
REPLACE_OLDER = "--replace-older"
OLDER_REPLACE, OLDER_KEEP = "replace", "keep"
# `rk web-host-install --look`: the install's look alone (look_rows); the name of its row, which rkmon check shows.
LOOK = "--look"
ROW = "team dashboard's web host"
# The end of the text of each of the install's outcomes that changed nothing, which its look's row leaves out.
UNCHANGED = "; nothing changed"
# REMOTE's exit codes, each of which changed nothing: a step it refuses (its REFUSED); something in the install's way
# that is not this deployment's (its CLASH); the same, an older package's service for the page among it (its
# CLASH_OLDER).
REMOTE_REFUSED = 4
REMOTE_CLASH = 5
REMOTE_CLASH_OLDER = 6
SSH_FAILED = 255  # ssh's own exit code: it did not reach the host, or lost it
# ssh's errors, and none of its notices, in what the install prints: OpenSSH 10.1 and later warn at each connection to
# a server that offers no post-quantum key exchange, which says nothing of the install.
SSH_ERRORS_ONLY = ("-o", "LogLevel=ERROR")
NOT_FOUND = 127  # the web host's shell found no python3
# The look: ssh's connect, then a few quick commands on the web host.
LOOK_TIMEOUT_S = 60
# The install on the web host: the service started and asked (10 s at most), and when it does not answer, its version
# before started and asked again.
INSTALL_TIMEOUT_S = 180
# The doctor's question to the service: a connect, then one small answer.
ANSWER_TIMEOUT_S = 10

SETTINGS = ("host", "user", "site", "url")  # the keys of publish.html the plan needs
# A setting a reason of publish.target_refusal names, by the registry's name.
_SETTING = re.compile(r"publish\.html\.(\w+)")
# The service has no TLS: it serves the page over plain http, at the root of a port of its own that the login may
# open, as in EXAMPLE_URL. Below FIRST_PORT, only root's services may open a port on a Linux host.
FIRST_PORT = 1024
EXAMPLE_URL = "http://dashboards.example.com:8080/"
GIVE = f'an http address with a port of {FIRST_PORT} or more and no path, such as "{EXAMPLE_URL}"'
# A host name in the origin, in lower case and its IDNA form: the unit's command line takes it as it is, where systemd
# would change a "%", a "$", a quote or a "\".
HOST_NAME = re.compile(r"[a-z0-9.-]+")
_FILLED = re.compile(r"@([A-Z_]+)@")  # a value of the unit's template to fill in


class Unserved(ValueError):
    """A public address the service does not serve the page at, and GIVE, the address to give in its place ("" when
    none follows from it): see the module's docstring."""

    def __init__(self, text: str, give: str = ""):
        super().__init__(text)
        self.give = give


class InTheWay(outcome.Stopped):
    """Something in the install's way that is not this deployment's: see the module's docstring."""


class OtherServer(str):
    """answering's answer where another server answers at the address: see the module's docstring."""


class Copy(NamedTuple):
    dest: str
    text: str


class Plan(NamedTuple):
    host: str
    user: str
    base: str
    site: str
    requests: str
    port: str
    bind: str
    origin: str
    mark: str
    unit: str
    copies: tuple

    def remote(self, install: bool = True, replace_older: bool = False) -> list[str]:
        """The command the install runs on the web host: see the module's docstring."""
        mode = "--yes" if install else "--status"
        return [
            "python3",
            "-",
            mode,
            self.mark or NO_MARK,
            text_digest(self.unit),
            ",".join(SHIPPED_SERVERS),
            OLDER_REPLACE if replace_older else OLDER_KEEP,
            self.base,
            self.site,
            self.requests,
            self.port,
        ]


def text_digest(text: str) -> str:
    """The digest of a unit's TEXT, its comments aside: see the module's docstring."""
    kept = [x for x in text.splitlines() if not x.lstrip().startswith(("#", ";"))]
    return hashlib.sha256("\n".join(kept).encode("utf-8")).hexdigest()


def nothing_to_install(cfg: dict) -> str:
    """Why the web host needs nothing installed, "" when it needs the service: see the module's docstring."""
    if publish.mode(cfg) == "serve":
        return (
            "the monitor serves the team dashboard and its priority requests itself "
            f'({_named("team_dashboard.mode")} is "serve")'
        )
    if not publish.takes_requests(cfg):
        return (
            f"priority requests are off ({TEAM}.priority_requests.enabled), and the web host needs the request "
            "service only for them"
        )
    return ""


def deploy_keys() -> tuple:
    """The deploy settings file's keys the plan is made from: see the module's docstring."""
    return (
        _named("team_dashboard.mode"),
        *(_named(f"publish.html.{key}") for key in SETTINGS),
        f"{TEAM}.priority_requests.enabled",
    )


def _named(name: str) -> str:
    """The deploy settings file's key that sets NAME, else NAME."""
    file_keys = registry.key(name).file_keys
    return file_keys[0] if file_keys else name


def _setting(key: str) -> str:
    """publish.html.KEY in the deploy settings file's words: the key that sets it; for a path the site folder gives,
    which no key sets, by the site folder's: the page in it, and the requests file of it (named after it, at the top
    of the login's home).
    """
    site = _named("publish.html.site")
    if key == "requests":
        return f"the requests file of {site}"
    return f"the page in {site}" if key == "dest" else _named(f"publish.html.{key}")


def _html(cfg: dict) -> dict:
    return (cfg.get("publish") or {}).get("html") or {}


def _path(cfg: dict, key: str) -> str:
    """publish.html.KEY without a "/" at its end, a path the writer takes (publish.target_refusal, which checks the
    login's and the host's names too) and each part a plain name, and in the requests file's name each name
    derived.FOLDER_SIGN joins; ValueError otherwise, in the deploy settings file's words (_setting).
    """
    refusal = publish.target_refusal(cfg, key)
    if refusal:
        raise ValueError(_SETTING.sub(lambda m: _setting(m.group(1)), refusal))
    path = str(_html(cfg).get(key) or "").rstrip("/")
    names = path.replace(derived.FOLDER_SIGN, "/") if key == "requests" else path
    odd = [part for part in names.split("/") if not publish.PLAIN_NAME.fullmatch(part)]
    if odd:
        part = (
            f"the part {json.dumps(odd[0], ensure_ascii=False)}"
            if odd[0]
            else "an empty part"
        )
        raise ValueError(
            f"{_setting(key)} has {part}: the web host's service takes a path whose every part is a plain name "
            '(letters, digits, ".", "_" and "-")'
        )
    return path


def unit_text(template: str, values: dict) -> str:
    """TEMPLATE with each @NAME@ replaced by VALUES[NAME]; ValueError for a NAME that VALUES lacks."""
    left = sorted(set(_FILLED.findall(template)) - set(values))
    if left:
        raise ValueError(
            f"the unit's template {UNIT_TEMPLATE.name} has {wrapping.joined(f'@{n}@' for n in left)}, which the "
            "plan does not fill in"
        )
    return _FILLED.sub(lambda m: values[m.group(1)], template)


def service_address(text: str) -> tuple[int, str]:
    """The public address TEXT's port and origin; Unserved for one the service does not serve the page at: see the
    module's docstring.
    """
    key = _setting("url")
    not_a_host = f'the host of {key} is neither an IP address nor a name of letters, digits, "." and "-"'
    try:
        url = urllib.parse.urlsplit(text)
    except ValueError:  # brackets that hold no IPv6 address
        raise Unserved(not_a_host) from None
    try:
        port = url.port or 0
    except ValueError:  # not a number, or above 65535
        port = 0
    if url.scheme != "http" or not FIRST_PORT <= port <= 65535:
        raise Unserved(
            f"{key} is not an http:// address with a port from {FIRST_PORT} to 65535, such as {EXAMPLE_URL}: the web "
            "host's request service serves the page itself, over plain http, on a port its login may open"
        )
    host = url.hostname  # in lower case; an IPv6 address without its brackets
    if not host:
        raise Unserved(f"{key} names no host")
    if url.netloc.rpartition("@")[2].startswith("["):
        try:
            address = ipaddress.IPv6Address(host)
        except ValueError:
            address = None
        # A zone, such as %25eth0, is one no browser takes.
        if address is None or address.scope_id:
            raise Unserved(not_a_host)
        host = f"[{address.compressed}]"
    else:
        try:
            host = host.encode("idna").decode("ascii")
        except UnicodeError:  # an empty or overlong part
            raise Unserved(not_a_host) from None
        if not HOST_NAME.fullmatch(host):
            raise Unserved(not_a_host)
    origin = f"http://{host}:{port}"
    if url.path not in ("", "/"):
        raise Unserved(
            f"{key} has the path {json.dumps(url.path, ensure_ascii=False)}, and the web host's request service "
            f"serves the page at the root of its own port, {origin}/",
            give=f"{origin}/",
        )
    return port, origin


def plan(cfg: dict, mark: str | None = None) -> Plan:
    """What the install puts on the web host: see the module's docstring."""
    why = nothing_to_install(cfg)
    if why:
        raise ValueError(why)
    pub = _html(cfg)
    blank = [_setting(key) for key in SETTINGS if not str(pub.get(key) or "").strip()]
    if blank:
        raise ValueError(f"{wrapping.joined(blank)} {wrapping.are(blank)} blank")
    site, requests = _path(cfg, "site"), _path(cfg, "requests")
    port, origin = service_address(str(pub["url"]).strip())
    mark = host_guard.read(cfg) if mark is None else mark
    values = {
        "BASE": site.split("/")[0],
        "SITE": site,
        "REQUESTS": requests,
        "PORT": str(port),
        "BIND": container_layout.EVERY_ADDRESS,
        "ORIGIN": origin,
        "MARK": mark or NO_MARK,
    }
    unit = unit_text(UNIT_TEMPLATE.read_text(encoding="utf-8"), values)
    base = values["BASE"]
    return Plan(
        host=str(pub["host"]),
        user=str(pub["user"]),
        base=base,
        site=site,
        requests=requests,
        port=values["PORT"],
        bind=values["BIND"],
        origin=values["ORIGIN"],
        mark=mark,
        unit=unit,
        copies=(
            Copy(f"{base}/{MARK_FILE}", host_guard.line(mark or NO_MARK) + "\n"),
            Copy(f"{base}/{SERVER.name}{NEW}", SERVER.read_text(encoding="utf-8")),
            Copy(f"{base}/{UNIT}{NEW}", unit),
        ),
    )


class _Left:
    """What the install leaves on the web host so far, which INTERRUPTED says at a Ctrl-C: see the module's
    docstring."""

    words = "nothing changed"


def install(cfg: dict, run=subprocess.run, out=None, replace_older=False) -> int:
    """`rk web-host-install [--replace-older]`: see the module's docstring."""
    out = sys.stdout if out is None else out

    def finish(word: str, text: str, **how) -> int:
        return outcome.finish(word, text, out=out, **how)

    left = _Left()
    try:
        return _install(cfg, run, out, finish, left, replace_older)
    except KeyboardInterrupt:
        return finish("INTERRUPTED", left.words)


def _install(cfg: dict, run, out, finish, left: _Left, replace_older: bool) -> int:
    """install's steps, each outcome FINISH's, LEFT saying what they leave on the web host as they go; REPLACE_OLDER
    the owner's ask (install's)."""
    from . import config, features, state_store, states, writer
    from .doctor import wrapper_name

    if not publish.key_here(cfg):
        return finish(
            "REFUSED", f"{writer.from_host([writer.WEB_HOST_INSTALL])}; nothing changed"
        )
    if features.standby():
        return finish(
            "REFUSED",
            "the monitor is in standby, and the monitor you moved from may still use the web host; nothing changed",
            fix=states.standby_fix(),
        )
    why = nothing_to_install(cfg)
    if why:
        return finish("NOTHING TO DO", why)
    try:
        mark = host_guard.made(config.home())
    except state_store.StateError as exc:
        return finish(
            "FAILED",
            f"this deployment's mark cannot be kept: {exc}; nothing changed",
            fix=exc.fix(wrapper_name()),
        )
    try:
        p, ssh, script = _looked(cfg, mark, run, replace_older)
    except outcome.Stopped as exc:
        return exc.finish(out)
    target = f"{p.user}@{p.host}"
    left.words = f"some of the copies may be on {p.host}, and {UNIT} is as it was"
    with tempfile.TemporaryDirectory() as folder:
        for copy in p.copies:
            where, _, name = copy.dest.rpartition("/")
            src = os.path.join(folder, name)
            with open(src, "w", encoding="utf-8") as f:
                f.write(copy.text)
            # rsync writes each copy whole beside its place, then renames it there; mode 644
            why = publish._rsync(cfg, src, f"{target}:{where}/", run, "--chmod=F644")
            if why:
                return finish("ERROR", f"{copy.dest} was not copied to {p.host}: {why}")
    left.words = f"the install on {p.host} stopped part-way, and {UNIT} may not run"
    try:
        done = _on_host(
            run, ssh, p.remote(True, replace_older), script, INSTALL_TIMEOUT_S
        )
    except subprocess.TimeoutExpired as exc:
        _print(out, exc.output)
        return finish(
            "ERROR",
            f"the install on {p.host} took more than {INSTALL_TIMEOUT_S} seconds, and {UNIT} may not run",
        )
    except OSError as exc:
        return finish(
            "ERROR",
            f"ssh did not start ({exc}): the copies are on {p.host}, and {UNIT} is as it was",
        )
    lines = (done.stdout or "").splitlines()
    if done.returncode == REMOTE_REFUSED and lines:
        _print(out, lines[:-1])
        return finish("FAILED", f"{p.host}: {lines[-1]}")
    if done.returncode in (REMOTE_CLASH, REMOTE_CLASH_OLDER) and lines:
        return _clash(p, done).finish(out)
    _print(out, lines)
    if done.returncode == 0:
        return finish(
            "INSTALLED",
            f"the request service on {p.host}, {p.user}'s user service {UNIT}, answers on port {p.port}",
        )
    if done.returncode == SSH_FAILED:
        return finish(
            "ERROR", f"ssh lost {target} during the install ({_last_line(done.stdout)})"
        )
    if done.returncode == 1:
        return finish(
            "ERROR", f"{UNIT} did not come up on {p.host} (the lines above say why)"
        )
    return finish(
        "ERROR",
        f"the install on {p.host} exited {done.returncode} (the lines above say why)",
    )


def _looked(cfg: dict, mark: str | None, run, replace_older: bool) -> tuple:
    """The install's steps before its copies, none of which changes anything: the plan for MARK (CFG's when None)
    and REMOTE's text; the web host's key and its own key set (an earlier step's when not); then the look, REMOTE with
    --status over ssh, REPLACE_OLDER the owner's ask. (the plan, ssh's words with the login and host last, REMOTE's
    text) once the look found nothing in the install's way; else outcome.Stopped, which says why, InTheWay for
    something in its way that is not this deployment's.
    """
    from . import host_keys, logins
    from . import secrets_registry as sr
    from .doctor import cannot_run_fix

    try:
        p = plan(cfg, mark)
        script = REMOTE.read_text(encoding="utf-8")
    except ValueError as exc:
        raise outcome.Stopped(
            "FAILED", f"{exc}; nothing changed", fix=cannot_run_fix()
        ) from None
    except OSError as exc:
        raise outcome.Stopped(
            "ERROR", f"a file of the package cannot be read ({exc}); nothing changed"
        ) from None
    entry = sr.entry(cfg, host_keys.WEB.secret)
    if not logins.look(cfg, entry)["set"]:
        raise _not_set(cfg)
    if not host_keys.recorded(cfg, host_keys.WEB):
        raise outcome.Stopped(
            "FAILED",
            f"{host_keys.WEB.words}'s own key is not recorded, so ssh does not reach {p.host}; nothing changed",
            fix=_record_fix(cfg, entry),
            earlier_step=True,
        )
    target = f"{p.user}@{p.host}"
    ssh = [*publish.ssh_argv(cfg), *SSH_ERRORS_ONLY, target]
    try:
        look = _on_host(
            run, ssh, p.remote(False, replace_older), script, LOOK_TIMEOUT_S
        )
    except subprocess.TimeoutExpired:
        raise outcome.Stopped(
            "FAILED",
            f"the look at what serves port {p.port} on {p.host} took more than {LOOK_TIMEOUT_S} seconds; nothing "
            "changed",
        ) from None
    except OSError as exc:
        raise outcome.Stopped(
            "ERROR", f"ssh did not start ({exc}); nothing changed"
        ) from None
    said = _last_line(look.stdout)
    if look.returncode == SSH_FAILED:
        raise outcome.Stopped(
            "FAILED", f"ssh did not reach {target} ({said}); nothing changed"
        )
    if look.returncode == NOT_FOUND:
        raise outcome.Stopped(
            "FAILED",
            f"{p.host} has no python3, which the request service runs on (3.6 or newer); nothing changed",
        )
    # REMOTE's refusal at the look, of a python3 too old: its last line says so, and that nothing changed
    if look.returncode == REMOTE_REFUSED:
        raise outcome.Stopped("FAILED", f"{p.host}: {said}")
    if look.returncode in (REMOTE_CLASH, REMOTE_CLASH_OLDER):
        raise _clash(p, look)
    if look.returncode != 0:
        raise outcome.Stopped(
            "FAILED",
            f"python3 on {p.host} did not look at what serves port {p.port} ({said}); nothing changed",
        )
    return p, ssh, script


def _not_set(cfg: dict, environ=os.environ) -> outcome.Stopped:
    """The web host's key not set: an earlier step's, its fix the command that sets it (secrets_registry.set_fix, as
    the operator types it where ENVIRON's wrapper name says)."""
    from . import host_keys
    from . import secrets_registry as sr

    entry = sr.entry(cfg, host_keys.WEB.secret)
    return outcome.Stopped(
        "FAILED",
        f"{entry.name} is not set; nothing changed",
        fix=sr.set_fix(entry, environ),
        earlier_step=True,
    )


def _clash(p: Plan, done) -> InTheWay:
    """REMOTE's CLASH or CLASH_OLDER, from its finished process DONE: its lines but the last, then FAILED with that last
    line, which names each thing in the way that is not this deployment's, and the two ways forward
    (host_guard.web_host_fix), with REPLACE_OLDER for an older package's service among them.
    """
    lines = (done.stdout or "").splitlines() or ["no output"]
    older = done.returncode == REMOTE_CLASH_OLDER
    return InTheWay(
        "FAILED",
        f"{p.host}: {lines[-1]}",
        fix=host_guard.web_host_fix(older=older),
        above="\n".join(lines[:-1]),
    )


def looks(cfg: dict) -> bool:
    """Whether the install's look has a row: see the module's docstring."""
    return publish.to_web_host(cfg) and not nothing_to_install(cfg)


def look_rows(cfg: dict, run=subprocess.run) -> list:
    """`rk web-host-install --look`: see the module's docstring."""
    from . import checks
    from .doctor import wrapper_name

    if not looks(cfg):
        return []
    if not publish.key_here(cfg):
        asks = checks.Command((wrapper_name(), "check"))
        return [
            checks.Check(
                ROW,
                checks.Status.SKIP,
                f"not looked at: the writer alone reads the web host's key, and {asks} asks it from the host",
            )
        ]
    try:
        p = _looked(cfg, None, run, False)[0]
    except outcome.Stopped as exc:
        return [_row(exc)]
    return [
        checks.Check(
            ROW,
            checks.Status.PASS,
            f"nothing on {p.host} that {install_command()} would change is another's: port {p.port}, the user "
            f"service {UNIT}, the folder {p.base}",
        )
    ]


def key_rows(cfg: dict, environ=os.environ) -> list:
    """look_rows' row of the web host's key not set: see the module's docstring."""
    return [_row(_not_set(cfg, environ))]


def _row(stop: outcome.Stopped):
    """look_rows' row for STOP, where the install stops before it changes anything: a FAIL for something in its way
    that is not this deployment's (InTheWay), with its fix; else a SKIP that says why, with STOP's fix where it has one
    (an earlier step's command, a setting's), else naming the install, which looks again.
    """
    from . import checks

    text = stop.text
    found = text[: -len(UNCHANGED)] if text.endswith(UNCHANGED) else text
    if isinstance(stop, InTheWay):
        return checks.Check(ROW, checks.Status.FAIL, found, stop.fix)
    if stop.earlier_step:
        return checks.Check(
            ROW, checks.Status.SKIP, f"not looked at yet: {found} ({stop.fix})"
        )
    if stop.fix is not None:  # a setting it cannot use
        return checks.Check(
            ROW, checks.Status.SKIP, f"not looked at: {found} ({stop.fix})"
        )
    return checks.Check(
        ROW,
        checks.Status.SKIP,
        f"not looked at: {found}; {install_command()} looks again before it changes anything",
    )


def _record_fix(cfg: dict, entry):
    """How the web host's own key comes to be recorded: `login` while something that is on needs the key, as the
    logins' walk then records it (rkmon_lib/logins.py); else the key set again, which shows the web host's own key and
    records it once you accept it (docker/rkmon secret)."""
    from . import checks, host_keys, secrets_registry as sr
    from .doctor import wrapper_name

    if sr.needed_by(cfg, entry):
        return host_keys.record_fix()
    return checks.Steps(
        (
            checks.Command((wrapper_name(), "secret", entry.name, "FILE")),
            "sets the key again, shows the web host's own key, and records it once you accept it",
        )
    )


def _on_host(run, ssh: list, argv: list, script: str, timeout: int):
    """ARGV run on the web host by SSH (ssh's words, the login and host last), SCRIPT on its standard input: the
    finished process, what it printed and its errors as one text."""
    return run(
        [*ssh, shlex.join(argv)],
        input=script,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
    )


def _last_line(text) -> str:
    """The last line of TEXT that says anything, at most 200 characters; "no output" for none."""
    lines = [x.strip() for x in (text or "").splitlines() if x.strip()]
    return lines[-1][:200] if lines else "no output"


def _print(out, text) -> None:
    """TEXT, lines or what a process printed, on OUT, a line each."""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    lines = text.splitlines() if isinstance(text, str) else list(text or ())
    out.write("".join(f"{x}\n" for x in lines))
    out.flush()


def install_command(environ=os.environ, replace_older=False):
    """The command that installs the request service, as the operator types it on the host: see the module's
    docstring."""
    return wrapper_command(environ, replace_older)


def wrapper_command(environ=os.environ, replace_older=False):
    """`<wrapper> web-host install [--replace-older]`, the container's, which the operator types on the host: see the
    module's docstring."""
    from . import checks
    from .doctor import wrapper_name

    more = (REPLACE_OLDER,) if replace_older else ()
    return checks.Command((wrapper_name(environ), "web-host", "install", *more))


def answering(url: str, timeout: float = ANSWER_TIMEOUT_S) -> str:
    """Whether the request service answers at URL, "" when it does: see the module's docstring."""
    from . import webserve

    name = webserve._webhost().Handler.server_version
    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "rkmon-doctor"}, method="GET"
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            server = r.headers.get("Server") or ""
    except urllib.error.HTTPError as exc:  # an answer, of a status other than 2xx
        with exc:
            server = exc.headers.get("Server") or ""
    except OSError as exc:  # nothing answered (urllib's URLError among them)
        return f"{type(exc).__name__}: {getattr(exc, 'reason', exc)}"[:160]
    except ValueError as exc:  # no address
        return f"{type(exc).__name__}: {exc}"[:160]
    except http.client.HTTPException as exc:  # an answer that is not HTTP
        said = " ".join(str(exc).split())
        return OtherServer(
            f"another program answers there, not in HTTP ({type(exc).__name__}: {said})"[
                :160
            ]
        )
    if server.split()[:1] == [name]:
        return ""
    if not server:
        return OtherServer("another server answers there, naming none")
    return OtherServer(f"another server answers there: {server}"[:160])

# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The web host's half of `rkmon web-host install` (rkmon_lib/web_host_install.py), which runs it there over the web
host's key as `python3 - --status|--yes MARK TEXT SERVERS OLDER BASE SITE REQUESTS PORT`, this file on its standard
input. MARK is the deployment's mark, 32 hex digits ("none" while it has none: then nothing on the web host carries
it); TEXT, the digest of the unit the install writes for this deployment, its comments aside (`text_digest`); SERVERS,
the digests of each server this package installs as UNIT's, or has installed (`file_digest`), with commas between them;
OLDER, REPLACE when the deployment's owner asks the install to replace an older package's service for the page, else
"keep"; BASE, SITE and REQUESTS are paths in the login's home.

On a Python older than OLDEST_PYTHON it refuses first, with --status or --yes, so the install stops at its look, before
it copies anything. It then looks at what is there: what serves the page's port, the user service UNIT and its unit
file, an older package's user service for the page (OLDER_UNITS), lingering, the crontab's lines about the page,
python3 and the site folder, and BASE: whose mark it holds (MARK_FILE) and which of the install's files (FILES) are
there.

It changes nothing that is not this deployment's own, which it proves. Its own is what carries MARK, as LINE_START then
MARK on a line of its own: the unit file, which has that line as a comment, and the install's files in BASE, by
MARK_FILE beside them, which holds that line. Without a mark, as an install of this package that wrote none left them:
UNIT's unit file whose text, its comments aside, is TEXT; and, while that unit is its own and BASE has no MARK_FILE,
the install's files that are what it writes (a server whose digest is one of SERVERS, a unit of this deployment's) and
the requests file, which that unit's server writes. A file that is a link is no one's own.

In the install's way, and not its own, are: a program on the port other than UNIT's own service; UNIT's unit file when
it is not its own, or UNIT running or enabled with no unit file in the login's folder; an older package's service for
the page that runs, or starts at boot, with the page's port in its unit file; MARK_FILE with another mark or none; any
other of FILES, or the requests file, that is there and not its own; and, while MARK_FILE holds MARK, any of FILES that
is a link, which the install would write through. Each of them makes it say what it found and exit CLASH, or
CLASH_OLDER when an older package's service is among them, nothing changed, with --status as with --yes: at the
install's look, before it copies anything.

With OLDER REPLACE, an older package's service in the way is the owner's to replace, by their choice: its program on
the port, and the install's files and the requests file its unit file names, are that service's, taken with it. With
--yes, the install stops and disables that service, it alone, before UNIT starts in its place.

With --yes, from the copies the install put in BASE (MARK_FILE, then the server and the unit under their NEW names), it
installs UNIT, or upgrades its own: the site folder made when it is missing (the page's first push needs it),
lingering turned on, an older service it replaces stopped and disabled, the unit and the server there kept under their
PREV names, the new ones put in place, UNIT enabled and restarted, then asked. When it does not come up, what was there
goes back: its own previous version, which runs again when it ran before, or, after a first install, UNIT stopped and
disabled; then each older service it replaced, as it was.

Its exit code: 0 the service runs and answers (with --status: the look found nothing in the way); 1 the service did not
come up; 2 a usage error; REFUSED (4) a step refused (with --status, its Python), which its last line names, and
nothing changed; CLASH (5) something in the install's way is not this deployment's, which its last line names, and
nothing changed; CLASH_OLDER (6) the same, an older package's service for the page among them.

Standard library only, Python 3.6 or later (the web host's Python, the one that runs webhost_server.py).
"""

import collections
import hashlib
import os
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

UNIT = "rocke-monitor.service"
SERVER = "webhost_server.py"
# In BASE, beside the server: the line that makes the install's files there this deployment's own.
MARK_FILE = "rocke-monitor.mark"
# The install's copies, put in place by --yes; the unit and the server before them, kept for the way back.
NEW, PREV = ".new", ".prev"
FILES = (MARK_FILE, SERVER, SERVER + NEW, UNIT + NEW, SERVER + PREV, UNIT + PREV)
# The line that carries a deployment's mark (rkmon_lib/host_guard.py LINE_START), then the mark.
LINE_START = "rocKE monitor mark: "
MARK = re.compile(r"[0-9a-f]{32}\Z")
DIGEST = re.compile(
    r"[0-9a-f]{64}\Z"
)  # a sha256 in hex digits: TEXT, and each of SERVERS
# The user service an older package installs for the page under its own name: the look shows it, and it is in the way
# while it runs, or starts at boot, with the page's port in its unit file.
OLDER_UNITS = ("rocke-merge-monitor.service",)
REPLACE = "replace"  # OLDER's word for the owner's ask: replace an older package's service in the way
# Exit codes: a usage error; a step refused; something in the way; an older package's service among it.
USAGE, REFUSED, CLASH, CLASH_OLDER = 2, 4, 5, 6
OLDEST_PYTHON = (3, 6)  # the oldest Python that runs webhost_server.py
# systemd's words for a unit that runs, or is about to: one in its restart's wait among them.
RUNNING = ("active", "activating", "reloading", "deactivating")
OWN, OTHER, NONE = "this deployment's mark", "another deployment's mark", "no mark"
OWN_TEXT = "no mark, and the text this deployment's install writes"  # UNIT's unit file, from an install with no mark
LINK = "a link"
UP_WAIT_S = 10  # how long the started service has to answer
# What the look found: what is in the way, a sentence each; whether an older package's service is among it; UNIT's
# state, and whether its unit file is there; the older services the install replaces, each (unit, its state, its unit
# file).
Found = collections.namedtuple("Found", "clashes older active enabled had replacing")


def say(text=""):
    print(text, flush=True)


def run(argv, quiet_err=False):
    """(exit code, stdout) of argv; its stderr goes to ours unless quiet_err. A program that is not there: 127, ""."""
    sys.stdout.flush()
    try:
        p = subprocess.run(
            argv,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL if quiet_err else None,
            stdin=subprocess.DEVNULL,
            universal_newlines=True,
        )
    except OSError:
        if not quiet_err:
            sys.stderr.write("%s: command not found\n" % argv[0])
        return 127, ""
    return p.returncode, p.stdout


def call(argv):
    """Run argv with our stdout and stderr; its exit code."""
    sys.stdout.flush()
    try:
        return subprocess.run(argv, stdin=subprocess.DEVNULL).returncode
    except OSError:
        sys.stderr.write("%s: command not found\n" % argv[0])
        return 127


def quietly(argv):
    """Run argv with no output."""
    subprocess.run(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def sub(argv, quiet_err=False):
    """A command substitution: stdout without its trailing newlines."""
    return run(argv, quiet_err)[1].rstrip("\n")


def listen(port):
    return sub(["ss", "-Hltnp", "sport = :%s" % port], quiet_err=True)


def pids(port):
    found = re.findall(r"pid=([0-9]*)", listen(port))
    return sorted(set(found))


def answers(port):
    """What this host's port PORT answers on 127.0.0.1, asked past any proxy the login's environment names: "answers:
    ..." for an HTTP answer of any status (the server runs, whatever the site folder holds yet), else "does not
    answer: ...".
    """
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open("http://127.0.0.1:%s/" % port, timeout=5) as r:
            return "answers: HTTP %d, Server %s" % (r.status, r.headers.get("Server"))
    except urllib.error.HTTPError as exc:
        exc.close()
        return "answers: HTTP %d, Server %s" % (exc.code, exc.headers.get("Server"))
    except Exception as exc:
        return "does not answer: %s" % exc


def cwd_of(pid):
    try:
        return os.readlink("/proc/%s/cwd" % pid)
    except OSError:
        return None


def unit_file(home, unit):
    """The path of the user service UNIT's unit file in the login's HOME."""
    return home + "/.config/systemd/user/" + unit


def unit_state(unit):
    """(systemd's word for whether the user service UNIT runs: active, inactive, ...; whether it starts at boot:
    enabled, disabled, ..., "" when systemd knows no unit file of it)."""
    active = sub(["systemctl", "--user", "is-active", unit], quiet_err=True)
    enabled = sub(["systemctl", "--user", "is-enabled", unit], quiet_err=True)
    return active, enabled


def main_pid(unit):
    """The main PID of the user service UNIT, as systemd gives it ("0" while it does not run)."""
    return sub(
        ["systemctl", "--user", "show", "-p", "MainPID", "--value", unit],
        quiet_err=True,
    )


def read(path):
    """The text of the file PATH; None when it cannot be read or is a link (a link's file is no one's own)."""
    if os.path.islink(path):
        return None
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return None


def whose(path, mark):
    """Whose mark the file PATH carries: OWN when each line of LINE_START it has names MARK; OTHER when one names
    another; NONE when it has none, cannot be read, or is a link."""
    marks = []
    for line in (read(path) or "").splitlines():
        words = line.strip().lstrip("#").strip()
        if words.startswith(LINE_START):
            marks.append(words[len(LINE_START) :].strip())
    if not marks:
        return NONE
    return OWN if mark and all(m == mark for m in marks) else OTHER


def text_digest(text):
    """The digest of a unit's TEXT, its comments aside: the sha256, in hex digits, of its lines but those that start
    with # or ; (after any spaces), joined by line breaks. rkmon_lib/web_host_install.py gives TEXT by its own copy of
    this, which a test holds to this one."""
    kept = [x for x in text.splitlines() if not x.lstrip().startswith(("#", ";"))]
    return hashlib.sha256("\n".join(kept).encode("utf-8")).hexdigest()


def file_digest(path):
    """The sha256 of the file PATH's bytes, in hex digits; "" when it cannot be read or is a link."""
    if os.path.islink(path):
        return ""
    try:
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return ""


def unit_owner(path, mark, text):
    """Whose the unit file PATH is: LINK for a link; whose mark it carries (whose); with none, OWN_TEXT when its text,
    its comments aside, is TEXT, the one this deployment's install writes."""
    if os.path.islink(path):
        return LINK
    found = whose(path, mark)
    content = read(path)
    if found == NONE and text and content is not None and text_digest(content) == text:
        return OWN_TEXT
    return found


def names_port(path, port):
    """Whether the unit file PATH names the port PORT, as a word of its own."""
    text = read(path) or ""
    return re.search(r"(?<![0-9])%s(?![0-9])" % re.escape(port), text) is not None


def names_path(path, home, rel):
    """Whether the unit file PATH names REL, a path in the login's HOME: as %h/REL, ~/REL or HOME/REL, a word of its
    own."""
    text = read(path) or ""
    starts = "|".join(re.escape(x) for x in ("%h", "~", home))
    found = re.search(
        r"(?<![\w%%~./-])(?:%s)/%s(?![\w./-])" % (starts, re.escape(rel)), text
    )
    return found is not None


def up(port, unit):
    """Whether the user service UNIT runs and its port PORT answers, asked each second for UP_WAIT_S at most."""
    for _ in range(UP_WAIT_S):
        time.sleep(1)
        if sub(["systemctl", "--user", "is-active", unit], quiet_err=True) == "active":
            if answers(port).startswith("answers"):
                return True
    return False


def status(lines):
    """The first LINES lines of systemd's status of UNIT."""
    out = run(["systemctl", "--user", "--no-pager", "status", UNIT])[1]
    for line in out.splitlines()[:lines]:
        say(line)


def proof(name, rel, home, mark, text, servers, own_unit, replacing):
    """What proves NAME, one of the install's files in BASE or the requests file ("~/" then its path), at REL in the
    login's HOME, there with no MARK_FILE beside it, this deployment's own, or the older service's the install
    replaces, in a few words; "" when nothing does."""
    path = home + "/" + rel
    if os.path.islink(path):
        return ""
    for unit, _, _, file in replacing:
        if names_path(file, home, rel):
            return "named in the unit file of %s, which the install replaces" % unit
    if not own_unit:
        return ""
    if name in (SERVER, SERVER + NEW) and file_digest(path) in servers:
        return "a server this package installs"
    if name == UNIT + NEW and unit_owner(path, mark, text) in (OWN, OWN_TEXT):
        return "this deployment's unit"
    if name.startswith("~/"):
        return "the requests file of this deployment's service"
    return ""


def look(mark, text, servers, replace, base, site, requests, port, home, user):
    """The look: what is there, a line each; then what it found (Found)."""
    u = unit_file(home, UNIT)
    b = home + "/" + base
    say("== %s: port %s" % (socket.gethostname(), port))
    listening = listen(port)
    say(listening or "(nothing listens on %s)" % port)
    found = pids(port)
    args = {}
    for p in found:
        cwd = cwd_of(p)
        args[p] = sub(["ps", "-o", "args=", "-p", p])
        say(
            "  PID %s: %s (cwd %s)"
            % (
                p,
                sub(["ps", "-o", "user=,args=", "-p", p]),
                "?" if cwd is None else cwd,
            )
        )
    if listening and not found:
        say(
            "  (the listener is not this login's process: another user or root runs it)"
        )
    if listening:
        say("  " + answers(port))
    active, enabled = unit_state(UNIT)
    had = os.path.lexists(u)
    unit_whose = unit_owner(u, mark, text) if had else None
    own_unit = unit_whose in (OWN, OWN_TEXT)
    say(
        "== %s: %s; unit file: %s"
        % (UNIT, active, "%s, %s" % (u, unit_whose) if had else "none")
    )
    older, replacing = [], []
    for unit in OLDER_UNITS:
        o_active, o_enabled = unit_state(unit)
        file = unit_file(home, unit)
        there = os.path.exists(file)
        if o_active in RUNNING or o_enabled == "enabled" or there:
            say(
                "== %s, an older package's: %s%s; unit file: %s"
                % (
                    unit,
                    o_active,
                    ", " + o_enabled if o_enabled else "",
                    file if there else "none",
                )
            )
        if (o_active in RUNNING or o_enabled == "enabled") and names_port(file, port):
            if replace:
                replacing.append((unit, o_active, o_enabled, file))
            else:
                older.append(
                    "%s, an older package's user service, serves port %s (its unit file names it) and is %s"
                    % (unit, port, o_active if o_active in RUNNING else o_enabled)
                )
    rc, linger = run(
        ["loginctl", "show-user", user, "-p", "Linger", "--value"], quiet_err=True
    )
    if rc != 0:
        linger += "unknown\n"
    say("== linger (user services keep running after logout): %s" % linger.rstrip("\n"))
    rx = re.compile(r"http\.server|%s|%s" % (port, base))
    for line in run(["crontab", "-l"], quiet_err=True)[1].splitlines():
        if rx.search(line):
            say("== crontab: " + line)
    version = subprocess.run(
        ["python3", "--version"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
    ).stdout.rstrip("\n")
    site_dir = home + "/" + site
    say(
        "== python3: %s; site: %s"
        % (version, site_dir if os.path.isdir(site_dir) else "missing ~/" + site)
    )
    mark_file = b + "/" + MARK_FILE
    has_mark_file = os.path.lexists(mark_file)
    base_whose = whose(mark_file, mark) if has_mark_file else NONE
    there = [n for n in FILES if os.path.lexists(b + "/" + n)]
    if os.path.lexists(home + "/" + requests):
        there.append("~/" + requests)
    proofs = {}
    if not has_mark_file:
        for name in there:
            rel = name[2:] if name.startswith("~/") else base + "/" + name
            proofs[name] = proof(
                name, rel, home, mark, text, servers, own_unit, replacing
            )
    if not os.path.isdir(b):
        say("== ~/%s: missing" % base)
    else:
        held = [n + (" (%s)" % proofs[n] if proofs.get(n) else "") for n in there]
        say(
            "== ~/%s: %s%s"
            % (base, base_whose, "; files: " + ", ".join(held) if held else "")
        )

    clashes = []
    allowed = set(main_pid(r[0]) for r in replacing)
    if own_unit:
        allowed.add(main_pid(UNIT))
    for p in found:
        if p not in allowed:
            clashes.append(
                "port %s is held by PID %s (%s), which is not this deployment's request service"
                % (port, p, args[p] or "?")
            )
    if listening and not found:
        clashes.append(
            "port %s is held by a program this login cannot see (another user's or root's)"
            % port
        )
    if unit_whose == LINK:
        clashes.append(
            "%s's unit file %s is a link, which the install does not write through"
            % (UNIT, u)
        )
    elif unit_whose == NONE:
        clashes.append(
            "%s's unit file %s carries no mark, and is not the unit this deployment's install writes"
            % (UNIT, u)
        )
    elif unit_whose == OTHER:
        clashes.append("%s's unit file %s carries %s" % (UNIT, u, unit_whose))
    if not had and (active in RUNNING or enabled == "enabled"):
        clashes.append(
            "%s is %s with no unit file in %s: it is not this deployment's"
            % (UNIT, active if active in RUNNING else enabled, os.path.dirname(u))
        )
    clashes += older
    for name in there:
        where = name if name.startswith("~/") else "~/%s/%s" % (base, name)
        if base_whose == OWN:
            if name in FILES and os.path.islink(b + "/" + name):
                clashes.append(
                    "%s is a link, which the install does not write through" % where
                )
        elif name == MARK_FILE:
            clashes.append("%s carries %s" % (where, base_whose))
        elif not proofs.get(name):
            clashes.append(
                "%s is there, and no mark of this deployment's is beside it" % where
            )
    return Found(clashes, bool(older), active, enabled, had, replacing)


def put_back(replacing):
    """Each older service the install replaced, as it was: enabled again when it was, started again when it ran."""
    for unit, active, enabled, _ in replacing:
        if enabled == "enabled":
            quietly(["systemctl", "--user", "enable", unit])
        if active in RUNNING:
            call(["systemctl", "--user", "start", unit])
        say(
            "put %s, an older package's, back as it was: %s, %s"
            % (unit, active, enabled)
        )


def deploy(found, base, site, requests, port, home, user):
    """--yes, once the look found nothing in the way: see the module's docstring."""
    say("== deploy")
    u = unit_file(home, UNIT)
    b = home + "/" + base
    if not (
        os.path.exists(b + "/" + SERVER + NEW) and os.path.exists(b + "/" + UNIT + NEW)
    ):
        say(
            "the copies of %s and %s did not arrive in ~/%s; nothing changed"
            % (SERVER, UNIT, base)
        )
        return REFUSED
    linger = sub(
        ["loginctl", "show-user", user, "-p", "Linger", "--value"], quiet_err=True
    )
    if (
        linger != "yes"
        and run(["loginctl", "enable-linger", user], quiet_err=True)[0] != 0
    ):
        say(
            "user services stop at logout here (Linger=%s), and this login cannot turn lingering on, so %s would stop "
            "when the ssh session ends: the host's admin runs `loginctl enable-linger %s`; nothing changed"
            % (linger, UNIT, user)
        )
        return REFUSED
    call(
        [
            "mkdir",
            "-p",
            home + "/" + (os.path.dirname(requests) or "."),
            home + "/" + site,
            os.path.dirname(u),
        ]
    )
    # the older package's service the owner asked to replace: it alone stopped and disabled, before UNIT takes its port
    for unit, _, _, _ in found.replacing:
        call(["systemctl", "--user", "stop", unit])
        quietly(["systemctl", "--user", "disable", unit])
        say(
            "stopped and disabled %s, an older package's service on port %s, as asked: %s takes its place"
            % (unit, port, UNIT)
        )
    # what was there, kept for the way back: its own unit, and the server there (its own, or the replaced service's)
    if found.had:
        call(["cp", "-p", u, b + "/" + UNIT + PREV])
    kept = os.path.exists(b + "/" + SERVER)
    if kept:
        call(["cp", "-p", b + "/" + SERVER, b + "/" + SERVER + PREV])
    call(["mv", b + "/" + SERVER + NEW, b + "/" + SERVER])
    call(["mv", b + "/" + UNIT + NEW, u])
    call(["systemctl", "--user", "daemon-reload"])
    quietly(["systemctl", "--user", "enable", UNIT])
    call(["systemctl", "--user", "restart", UNIT])
    if up(port, UNIT):
        say("%s is running: %s" % (UNIT, answers(port)))
        status(5)
        return 0
    say("%s did not come up:" % UNIT)
    status(12)
    out = run(
        ["journalctl", "--user", "-u", UNIT, "-n", "10", "--no-pager"], quiet_err=True
    )[1]
    if out:
        sys.stdout.write(out)
        sys.stdout.flush()
    if not found.had:
        call(["systemctl", "--user", "stop", UNIT])
        quietly(["systemctl", "--user", "disable", UNIT])
        if kept:
            call(["mv", b + "/" + SERVER + PREV, b + "/" + SERVER])
        say("stopped and disabled %s: no version of it ran here before" % UNIT)
        put_back(found.replacing)
        return 1
    # the way back: its own previous version in place, as it was
    call(["mv", b + "/" + UNIT + PREV, u])
    if kept:
        call(["mv", b + "/" + SERVER + PREV, b + "/" + SERVER])
    call(["systemctl", "--user", "daemon-reload"])
    if found.enabled != "enabled":
        quietly(["systemctl", "--user", "disable", UNIT])
    if found.active not in RUNNING:
        call(["systemctl", "--user", "stop", UNIT])
        say("put the previous version of %s back, stopped, as it was" % UNIT)
    else:
        call(["systemctl", "--user", "restart", UNIT])
        if up(port, UNIT):
            say(
                "put the previous version of %s back, which runs again: %s"
                % (UNIT, answers(port))
            )
        else:
            say(
                "put the previous version of %s back, which does not come up either"
                % UNIT
            )
    put_back(found.replacing)
    return 1


def main(argv):
    if len(argv) < 9:
        sys.stderr.write(
            "usage: python3 - --status|--yes MARK TEXT SERVERS OLDER BASE SITE REQUESTS PORT < webhost_remote.py\n"
        )
        return USAGE
    mode, mark, text, servers, older, base, site, requests, port = argv[:9]
    # refused at the look, before the install copies anything
    if sys.version_info[:2] < OLDEST_PYTHON:
        say(
            "python3 here is %d.%d, and the request service needs %d.%d or newer; nothing changed"
            % (sys.version_info[:2] + OLDEST_PYTHON)
        )
        return REFUSED
    mark = mark if MARK.match(mark) else ""
    text = text if DIGEST.match(text) else ""
    servers = set(x for x in servers.split(",") if DIGEST.match(x))
    home = os.path.expanduser("~")
    user = os.environ.get("USER", "")
    found = look(
        mark, text, servers, older == REPLACE, base, site, requests, port, home, user
    )
    if found.clashes:
        say("; ".join(found.clashes) + "; nothing changed")
        return CLASH_OLDER if found.older else CLASH
    if mode != "--yes":
        return 0
    return deploy(found, base, site, requests, port, home, user)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

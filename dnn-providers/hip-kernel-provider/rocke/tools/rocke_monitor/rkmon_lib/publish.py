# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Push the HTML dashboard to the team's web host after every write (config `publish.html`; its `url` is the team
dashboard, and every update of the page is pushed there), and read back the priority requests other teams make there
(their clicks wait for the user's OK). Off while `publish.html.host` is blank.

The configuration's `publish.html` names the host, the login, the key (`key`: web_host_ssh_key's file in its keeper's
secrets folder, which the load derives), the site folder, the page's path (`dest`: the page in the site folder,
rkmon_lib/derived.py's site_page) and, while priority requests are on, `requests`, the requests file at the top of the
login's home, never under the site folder's first folder (derived.site_requests); each path relative to the login's
home. The host serves the site with tools/webhost_server.py, as rocke-monitor.service under the user's own account
(`rkmon web-host install` installs it; a plain `python3 -m http.server` would refuse every request with a 501), while
priority requests are on; with them off, any web server that serves the site folder does. A failed push or read
never breaks a tick: it returns a one-line reason for the caller to print. Where this process does not read the key
(logins.here: in the container, every user but the writer), the writer pushes the page and reads the requests file
(`rk web-push FILE`, `rk web-requests`: rkmon_lib/writer.py), whose halves are `push_page` and `read_requests`. The
writer first checks the login, host and path the configuration names (`target_refusal`). ssh trusts the web host by
its own keys the state records alone (rkmon_lib/host_keys.py), which `rkmon secret web_host_ssh_key FILE` shows and
records once you accept them; while none is recorded, a push or a read of the requests file is refused before ssh
runs, its reason saying how one is recorded (host_keys.unrecorded).

The push writes over no file but this deployment's page (the rule: rkmon_lib/host_guard.py). It is one ssh command
on the web host (PUSH_SCRIPT), the page on its standard input, which first looks at the file at the destination: it
writes the page when nothing is there, or when the file there is this deployment's page; then it writes the page
beside it, makes it 644 and renames it over it, so a reader never sees half a page. Anything else stays as it is, and
the push says what it found (NotOurs): `team` keeps the page as the unsent page item, its why state_store.IN_THE_WAY
and its reason what was found, and the doctor says so, with the two ways forward (`refusal`, host_guard.page_fix).
The push never removes a file on the web host. The file there is this deployment's page when:
- it carries this deployment's mark (host_guard.page_tag), as every page the monitor makes for the web host does
  (`page_mark`: the mark, made the first time the page goes there);
- its bytes are a page this deployment pushed or wrote, by their sha256: the last page pushed (PUSHED, which each push
  that succeeds writes), or the published copy this deployment's earlier code last wrote, from before pages carried
  the mark (PROOF's `earlier`, kept by `keep_proof` before this code first writes the copy);
- it is the older monitor's page, the one file a move from an older install may take over (one_time_move.older_page:
  PROOF's `older_page`, kept by `keep_proof` too), with this deployment's first push: the file at the place the moved
  config.json named, on the web host and login it named too (`Page`), while it carries no mark; a file there that
  carries a mark, or that the login cannot read, stays. Once a push succeeds, wherever it went, PROOF names that page
  no longer, as its owner may have put another file there since.
PUSHED and PROOF are in the state folder, beside the published copy. Like the mark, the Claude session can write them:
they keep the push from writing over a file by mistake, not a session that sets out to.

Or the monitor serves the team dashboard itself (the team dashboard either publishes to an external host and port or
is served locally on a chosen port): with `team_dashboard.mode` serve, `html` copies
the page to state/team_site/index.html, which `rk serve` serves with the web host's own server
(rkmon_lib/webserve.team_server), and `pull_requests` reads the requests it took, state/team_requests.jsonl.

While the team dashboard does not send (prototype, or the monitor in standby: features.held), the page is made after
every tick as live makes it, and the one outward gate (post.outward_gate) keeps it as the one unsent page item
(state_store.PAGE, replaced at each tick) instead of pushing it: nothing is written to the web host. Served here, the
page is served in either mode, and in standby its port shows a short notice alone (webserve.team_notice). In
prototype the web host's requests file is not read (priority requests are taken in where the page is served); in
standby it is read, and nothing is written there.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import shlex
import shutil
import subprocess
import tempfile
from typing import NamedTuple

_TRAILER = re.compile(
    r"write error: Broken pipe|connection unexpectedly closed|^rsync error: .*\(code \d+\)"
)
RSYNC_TIMEOUT_S = (
    45  # the most one push of the page, or one rsync with the web host, takes
)
# How `rk web-push` and `rk web-requests` begin the line that says why they failed (html and pull_requests give the
# reason alone).
NOT_PUSHED, NOT_READ = "not pushed: ", "not read: "
# The exit of PUSH_SCRIPT, and of `rk web-push`, when the file at the destination is not this deployment's page.
NOT_OURS = 5
# In the state folder, beside the published copy: the sha256 of the page this deployment last pushed, and what else
# proves a file at the destination this deployment's page (keep_proof).
PUSHED, PROOF = "published_pushed.sha256", "published_proof.json"
DIGEST = re.compile(r"[0-9a-f]{64}")
# The push's one command on the web host, `sh -c PUSH_SCRIPT sh DEST TAG LEAD KNOWN GRANT`, the page on its standard
# input: the file at DEST is this deployment's page when nothing is there, it carries TAG (host_guard.page_tag), its
# sha256 is one of KNOWN (separated by spaces), or GRANT is "yes" and it carries no mark: LEAD
# (host_guard.PAGE_TAG_START), the start of every mark, is not in it (a file it cannot read is never granted). LEAD
# tells another deployment's page too. Then the page goes beside DEST, is made 644 and renamed over it; else it exits
# NOT_OURS, its last line what it found. One line, so that the login's shell hands it to sh as it is.
PUSH_SCRIPT = "; ".join(
    (
        "d=$1 tag=$2 lead=$3 known=$4 grant=$5",
        'refuse() { echo "$1" >&2; exit 5; }',
        'if [ -h "$d" ]; then refuse "it is a symbolic link"; fi',
        "own=",
        'if [ ! -e "$d" ]; then own=new; elif [ ! -f "$d" ]; then refuse "it is not a file"; fi',
        'if [ -z "$own" ] && [ -n "$tag" ] && grep -qF -- "$tag" "$d" 2>/dev/null; then own=marked; fi',
        'if [ -z "$own" ] && [ -n "$known" ]; then sum=$(sha256sum < "$d" 2>/dev/null | cut -c1-64); '
        'case " $known " in *" $sum "*) [ -z "$sum" ] || own=proven;; esac; fi',
        'if [ -z "$own" ] && [ "$grant" = yes ]; then grep -qF -- "$lead" "$d" 2>/dev/null; '
        "[ $? -eq 1 ] && own=granted; fi",
        'if [ -z "$own" ]; then grep -qF -- "$lead" "$d" 2>/dev/null && refuse "it carries the mark of another '
        'deployment"; refuse "it has no mark of this deployment"; fi',
        "case $d in */*) dir=${d%/*};; *) dir=.;; esac",
        't=$(mktemp "$dir/.${d##*/}.XXXXXX") || exit 1',
        'if cat > "$t" && chmod 644 "$t" && mv -f "$t" "$d"; then exit 0; fi',
        'rm -f "$t"',
        "exit 1",
    )
)


class NotOurs(str):
    """Why a push left the file at the destination as it was (push_page): it is not this deployment's page."""


class Page(NamedTuple):
    """A page on a web host, as publish.html names it: the web host, in lower case (DNS reads a name so), the login,
    and the page's path from the login's home."""

    host: str
    user: str
    dest: str


def page_at(html) -> Page | None:
    """The page the publish.html mapping HTML names (Page); None unless it names a web host, a login and a path."""
    html = html if isinstance(html, dict) else {}
    found = [html.get(k) for k in Page._fields]
    if not all(isinstance(v, str) and v.strip() for v in found):
        return None
    host, user, dest = (v.strip() for v in found)
    return Page(host.lower(), user, dest)


SITE = "team_site"  # in state/: the served copy (index.html), when this monitor serves the team dashboard
REQUESTS = "team_requests.jsonl"  # in state/: its request box's requests, beside the site and never inside it


def mode(cfg: dict) -> str:
    """Where the team dashboard goes: "publish" (the team web host, publish.html) or "serve" (this monitor)."""
    from . import registry

    return str(registry.value(cfg, "team_dashboard.mode", registry.FALSY)).strip()


def site_dir(state_dir) -> pathlib.Path:
    return pathlib.Path(state_dir) / SITE


def requests_file(state_dir) -> pathlib.Path:
    return pathlib.Path(state_dir) / REQUESTS


def takes_requests(cfg: dict) -> bool:
    """The team dashboard takes priority requests: served here, or published with a requests file on the host."""
    if mode(cfg) == "serve":
        from . import features

        return features.on(cfg, "team-dashboard")
    return bool(((cfg.get("publish") or {}).get("html") or {}).get("requests"))


def key_file(cfg: dict) -> str:
    """The web host's ssh key, where the secrets registry places web_host_ssh_key (secrets_registry.path: its file in
    its keeper's secrets folder, `publish.html.key`, which the load derives and no config.json value replaces; in the
    container, the writer's volume); "" when no secrets folder is known."""
    from . import paths, secrets_registry as sr

    try:
        return sr.path(cfg, sr.entry(cfg, "web_host_ssh_key"))
    except paths.PathsError:
        return ""


def ssh_argv(cfg: dict, key: str | None = None) -> list[str]:
    """ssh to the web host, never interactive: the key only; the web host's own keys the state records only
    (host_keys.ssh_options: checked strictly, never from ssh's own known_hosts); a short connect timeout.
    """
    from . import host_keys

    return [
        "ssh",
        "-i",
        key if key is not None else key_file(cfg),
        "-o",
        "BatchMode=yes",
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "ConnectTimeout=10",
        *host_keys.ssh_options(cfg, host_keys.WEB),
    ]


def _rsync(
    cfg: dict, src: str, dest: str, run, *opts: str, missing_ok: bool = False
) -> str | None:
    """One rsync over the configured key: None when done (or, with `missing_ok`, when `src` does not exist), otherwise
    its last error line that says why. rsync's own trailer lines ("write error: Broken pipe", "(code 12)") follow the
    cause and only say the other end stopped (alone, every failed read would say only "Broken pipe"); one
    of them is kept in brackets. While no key of the web host is recorded, ssh would fail its host key check: rsync
    does not run, and the reason says how one is recorded (host_keys.unrecorded)."""
    from . import host_keys

    why = host_keys.unrecorded(cfg, host_keys.WEB)
    if why:
        return why
    ssh = shlex.join(ssh_argv(cfg))
    try:
        done = run(
            ["rsync", "-a", *opts, "-e", ssh, src, dest],
            capture_output=True,
            text=True,
            timeout=RSYNC_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return f"{type(exc).__name__}: {exc}"
    out = (done.stderr or done.stdout or "").strip()
    if done.returncode == 0 or (
        missing_ok
        and any(
            "link_stat" in x and "No such file or directory" in x
            for x in out.splitlines()
        )
    ):
        return None
    lines = [x.strip() for x in out.splitlines() if x.strip()]
    if not lines:
        return f"rsync exited {done.returncode}"
    why = [x for x in lines if not _TRAILER.search(x)]
    return (f"{why[-1]} ({lines[-1]})" if why and why[-1] != lines[-1] else lines[-1])[
        :300
    ]


def html(cfg: dict, path: str, run=subprocess.run) -> str | None:
    """Copy the written dashboard at `path` (state/published.html) to the configured web host (push_page, with the
    records in the published copy's folder), or, when this monitor serves the team dashboard, to
    state/team_site/index.html (written whole: whole_file). None when it was done or nothing is configured; otherwise
    a one-line reason, a NotOurs when the file at the destination is not this deployment's page.
    """
    if mode(cfg) == "serve":
        from . import features, whole_file

        if not features.active(cfg, "team-dashboard"):
            return None
        site = site_dir(pathlib.Path(path).parent)
        try:
            site.mkdir(parents=True, exist_ok=True)
            whole_file.write(
                site / "index.html", pathlib.Path(path).read_bytes(), 0o644
            )
        except OSError as exc:
            return f"{type(exc).__name__}: {exc}"
        return None
    pub = (cfg.get("publish") or {}).get("html")
    if not pub or not pub.get("host"):
        return None
    from . import features

    if not features.active(
        cfg, "team-dashboard"
    ):  # off, or not set up: the tick reports it once
        return None
    if not key_here(cfg):
        from . import writer

        p = writer.through(
            [writer.WEB_PUSH, str(path)], timeout_s=RSYNC_TIMEOUT_S + writer.START_S
        )
        if p.returncode == 0:
            return None
        why = writer.said(p).removeprefix(NOT_PUSHED)[:300]
        return NotOurs(why) if p.returncode == NOT_OURS else why
    return push_page(cfg, path, run, pathlib.Path(path).parent)


def key_here(cfg: dict) -> bool:
    """Whether this process reads the web host's key itself (logins.here): on a host, and in the container the writer
    alone."""
    from . import logins, secrets_registry as sr

    return logins.here(sr.entry(cfg, "web_host_ssh_key"))


def _host(pub: dict, path: str) -> str:
    return f"{pub['user']}@{pub['host']}:{path}"


# A login or host name the writer takes from the configuration: letters, digits, `.`, `_` and `-`, never first a `-`
# (ssh would read `-oProxyCommand=...` as its option).
PLAIN_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]*")


def target_refusal(cfg: dict, key: str) -> str:
    """Why the writer refuses to use the web host's key on `publish.html.KEY` ("dest": `rk web-push`; "requests": `rk
    web-requests`), "" when it may. In the container the configuration is the monitor's, which the session may edit:
    the writer takes from it a plain login and host name, and a path inside the login's home that starts with no `/`,
    `~` or `-` and has no `..`, dot-folder or dot-file part (the login's ssh keys, its shell's start files); the
    requests file is the one the page's folder gives (derived.site_requests), at the top of the login's home.
    """
    from . import derived

    pub = (cfg.get("publish") or {}).get("html") or {}
    for name in ("user", "host"):
        value = str(pub.get(name) or "")
        if value and not PLAIN_NAME.fullmatch(value):
            return f"publish.html.{name} is not a plain name"
    path = str(pub.get(key) or "")
    if path[:1] in ("/", "~", "-"):
        return f"publish.html.{key} starts with {path[0]}: the writer takes a path inside the web host login's home"
    if any(part.startswith(".") for part in path.split("/")):
        return f"publish.html.{key} has a .., dot-folder or dot-file part"
    if key == "requests" and path:
        folder = str(pub.get("dest") or "").rpartition("/")[0]
        if path != derived.site_requests(folder):
            return (
                "publish.html.requests is not the requests file named after the folder of publish.html.dest, at the "
                "top of the login's home"
            )
    return ""


def push_page(cfg: dict, path: str, run=subprocess.run, state_dir=None) -> str | None:
    """`rk web-push FILE`: the page at PATH to the web host's destination (`publish.html.dest`), with the key read
    here (the writer's half of `html`; `rk web-push` asks `target_refusal` first), over a file there that is this
    deployment's page alone (PUSH_SCRIPT, by the mark CFG holds and the records in STATE_DIR: the monitor's state
    folder, config.state_dir, when None). The older monitor's page is granted while PROOF names this very page: this
    web host, login and destination. Once it is done, PUSHED is the page's sha256, and PROOF names the older monitor's
    page no longer: a move takes it over with this deployment's first push, or never. None when done; else the
    one-line reason, a NotOurs when the file there is not this deployment's page, nothing written.
    """
    from . import config, host_guard

    pub = (cfg.get("publish") or {}).get("html") or {}
    if not (pub.get("host") and pub.get("user") and pub.get("dest")):
        return "publish.html names no web host, login and destination: the page has nowhere to go"
    folder = pathlib.Path(state_dir) if state_dir is not None else config.state_dir()
    try:
        page = pathlib.Path(path).read_bytes()
    except OSError as exc:
        return f"{type(exc).__name__}: {exc}"
    proof = _proof(folder)
    mark, here = host_guard.read(cfg), page_at(pub)
    words = (
        pub["dest"],
        host_guard.page_tag(mark) if mark else "",
        host_guard.PAGE_TAG_START,
        " ".join(d for d in (_pushed(folder), proof["earlier"]) if d),
        "yes" if here and proof["older_page"] == here else "no",
    )
    why = _push(cfg, pub, page, words, run)
    if why is None:
        _record(
            folder, page, dict(proof, older_page=None) if proof["older_page"] else None
        )
    return why


def _push(cfg: dict, pub: dict, page: bytes, words: tuple, run) -> str | None:
    """PAGE pushed to the web host PUB names by PUSH_SCRIPT, given WORDS, over one ssh: None when done, else why. While
    no key of the web host is recorded, ssh would fail its host key check: it does not run, and the reason says how one
    is recorded (host_keys.unrecorded)."""
    from . import host_keys

    why = host_keys.unrecorded(cfg, host_keys.WEB)
    if why:
        return why
    remote = shlex.join(["sh", "-c", PUSH_SCRIPT, "sh", *words])
    try:
        done = run(
            [*ssh_argv(cfg), f"{pub['user']}@{pub['host']}", remote],
            input=page,
            capture_output=True,
            timeout=RSYNC_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return f"{type(exc).__name__}: {exc}"
    if done.returncode == 0:
        return None
    said = done.stderr or done.stdout or b""
    if isinstance(said, bytes):
        said = said.decode("utf-8", errors="replace")
    lines = [x.strip() for x in said.splitlines() if x.strip()]
    last = lines[-1] if lines else f"ssh exited {done.returncode}"
    if done.returncode == NOT_OURS:
        found = f"{pub['dest']} on {pub['host']} is not this deployment's page ({last}), so nothing was written there"
        return NotOurs(found[:300])
    return last[:300]


def _pushed(folder) -> str:
    """The sha256 of the page last pushed, as PUSHED in FOLDER keeps it; "" for none."""
    try:
        text = (pathlib.Path(folder) / PUSHED).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError):
        return ""
    return text if DIGEST.fullmatch(text) else ""


def _proof(folder) -> dict:
    """PROOF in FOLDER: {"earlier": a sha256 or "", "older_page": a Page or None}, "" or None where it says none, or
    says it in another form."""
    try:
        data = json.loads((pathlib.Path(folder) / PROOF).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = None
    data = data if isinstance(data, dict) else {}
    earlier = data.get("earlier")
    return {
        "earlier": (
            earlier if isinstance(earlier, str) and DIGEST.fullmatch(earlier) else ""
        ),
        "older_page": page_at(data.get("older_page")),
    }


def _record(folder, page: bytes, proof: dict | None) -> None:
    """After a push of PAGE: PUSHED, its sha256, in FOLDER, and PROOF (when given) written in its place. A record that
    cannot be written is left: the page carries the mark, which the next push finds."""
    from . import paths, state_store, whole_file

    folder = pathlib.Path(folder)
    try:
        whole_file.write(
            folder / PUSHED,
            hashlib.sha256(page).hexdigest() + "\n",
            paths.worker_module("perms").SHARED_FILE_MODE,
        )
        if proof is not None:
            state_store.write_file(folder / PROOF, proof)
    except OSError:
        pass


def to_web_host(cfg: dict) -> bool:
    """Whether the team dashboard goes to a web host by the settings: on, published (`mode`), a web host named."""
    return mode(cfg) == "publish" and configured(cfg)


def page_mark(cfg: dict) -> str:
    """The mark the published copy carries (host_guard.page_tag), "" for none: CFG's, while the page goes to a web host
    (`to_web_host`), made first (host_guard.made) when the team dashboard sends (features.held: not in prototype, nor in
    standby) and there is none; "" when it cannot be made."""
    from . import config, features, host_guard, state_store

    if not to_web_host(cfg):
        return ""
    mark = host_guard.read(cfg)
    if mark or features.held(cfg, "dashboards.team"):
        return mark
    try:
        return host_guard.made(config.home())
    except state_store.StateError:
        return ""


def keep_proof(cfg: dict, path) -> None:
    """Before the published copy at PATH is written while the page goes to a web host (`to_web_host`): PROOF, in its
    folder, when neither it nor PUSHED is there yet (before this code first pushes, or after an adopt, whose state
    has neither): `earlier`, the sha256 of the copy as it is (one this deployment's earlier code wrote, and pushed when
    it was live; after `rkmon adopt`, which carries the published copy, the adopted monitor's last page, which the
    first push then takes over by its bytes), "" when there is none; `older_page`, the older monitor's page
    (one_time_move.older_page, from the monitor's home): its web host, login and path (Page), null for none. Once, so
    that a later copy, made and never pushed, never takes the place of either. A PROOF that cannot be written is
    left: the push then proves no earlier page."""
    from . import config, one_time_move, state_store

    if not to_web_host(cfg):
        return
    path = pathlib.Path(path)
    folder = path.parent
    if (folder / PROOF).exists() or (folder / PUSHED).exists():
        return
    try:
        earlier = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        earlier = ""
    older = one_time_move.older_page(config.home())
    proof = {"earlier": earlier, "older_page": older._asdict() if older else None}
    try:
        state_store.write_file(folder / PROOF, proof)
    except OSError:
        pass


def site_of(page: str) -> str:
    """The site folder whose page (derived.site_page) is PAGE; "" when none is: a page of another name, one at the top
    of the login's home, or a path the writer refuses (target_refusal)."""
    from . import derived

    folder, _, name = page.rpartition("/")
    if not folder or name != derived.PAGE:
        return ""
    return (
        "" if target_refusal({"publish": {"html": {"dest": page}}}, "dest") else folder
    )


def read_requests(cfg: dict, run=subprocess.run) -> tuple[str, str | None]:
    """`rk web-requests`: the web host's priority requests file (`publish.html.requests`), read with the key read here
    (the writer's half of `pull_requests`; `rk web-requests` asks `target_refusal` first): (its text, "" when there is
    none yet; None, or why it could not be read).
    """
    pub = (cfg.get("publish") or {}).get("html") or {}
    if not (pub.get("host") and pub.get("user") and pub.get("requests")):
        return "", "publish.html names no web host, login and requests file"
    with tempfile.TemporaryDirectory() as d:
        dest = pathlib.Path(d) / "requests.jsonl"
        why = _rsync(cfg, _host(pub, pub["requests"]), str(dest), run, missing_ok=True)
        if why:
            return "", why
        try:
            return dest.read_bytes().decode("utf-8", errors="replace"), None
        except FileNotFoundError:
            return "", None
        except OSError as exc:
            return "", f"{type(exc).__name__}: {exc}"


STATUS = "publish_status.txt"  # in state/: the last publish's outcome, so a change of it is journaled once


def configured(cfg: dict) -> bool:
    """Would `html` send the page anywhere: the team dashboard on, served here or with a web host named."""
    from . import features

    if not features.on(cfg, "team-dashboard"):
        return False
    if mode(cfg) == "serve":
        return True
    return bool(((cfg.get("publish") or {}).get("html") or {}).get("host"))


def blocked(cfg: dict, st: dict | None) -> str | None:
    """Why the team dashboard is not published now (None when it may be): on a mirror (it would overwrite the live
    monitor's team dashboard), or while an rk stop or rk kill is in force (nothing goes out until rk start).
    """
    from . import mirror
    from .store import stopped

    if mirror.on(cfg):
        return "this monitor is a mirror (config mirror.enabled): the team dashboard is not published"
    if st is not None and stopped(st):
        return "the monitor is stopped (rk start resumes): the team dashboard is not published"
    return None


PAGE_WHAT, PAGE_FOR = "the team dashboard's page", "the team dashboard's web host"


def held(cfg: dict, st: dict | None, store, path: str):
    """The one outward gate (post.outward_gate) for the push of the written page at PATH to the web host: None when it
    goes out; else the page kept as the unsent page item (state_store.PAGE, its file PATH) in STORE's state, and the
    gate's post.Held that says so. The page is the monitor's own, whoever wrote it. Served here, it is never held: it
    leaves no machine."""
    from . import post, state_store

    if mode(cfg) == "serve":
        return None
    try:
        post.outward_gate(
            cfg,
            st,
            PAGE_WHAT,
            ("team-dashboard",),
            post.unsent_item(state_store.PAGE, PAGE_FOR, file=str(path)),
            own=True,
            store=store,
        )
    except post.Held as kept:
        return kept
    return None


def in_the_way(store, path: str, reason: str):
    """The written page at PATH kept as the unsent page item in STORE's state (post.keep), as the file at the
    destination is not this deployment's page (REASON: what the push found there; its why state_store.IN_THE_WAY):
    the post.Held that says so, as the gate's does (`kept_line`)."""
    from . import features, post, state_store

    item = post.unsent_item(state_store.PAGE, PAGE_FOR, file=str(path))
    item.update(
        feature=features.CAPABILITIES["team-dashboard"].feature,
        why=state_store.IN_THE_WAY,
        reason=reason,
    )
    return post.Held(kept_line(reason), post.keep(item, store))


def kept_line(reason: str) -> str:
    """The line of the page kept as the unsent page item for REASON, the file at the destination not this
    deployment's page (`in_the_way`)."""
    from . import post

    return (
        f"{post.UNSENT}: {PAGE_WHAT} for {PAGE_FOR}, kept as an unsent item: {reason}"
    )


def _outcome(why) -> str:
    """The outcome STATUS keeps: "published", or "not published: " and WHY, the reason or the post.Held's line."""
    return f"not published: {why}" if why else "published"


def team(cfg: dict, st: dict | None, store, path: str) -> str | None:
    """Publish the written page at `path` (`html`) unless `blocked`, or `held`: None when it was done, kept as the
    unsent page item, or nothing is configured; otherwise the one-line reason. A page the push did not write, as the
    file at the destination is not this deployment's page (NotOurs), is kept as the unsent page item (`in_the_way`).
    Each change of the outcome (published, kept, blocked, failed) is one journal line, so the record says when
    publishing started, stopped and why, without a line per tick (a ledger line would make every next tick full). A
    page kept as a new unsent page item has the gate's line (post.keep), and no second one.
    """
    if not configured(cfg):
        return html(cfg, path)  # nothing to send it to: html says so, or does nothing
    why = blocked(cfg, st)
    kept = None if why else held(cfg, st, store, path)
    if not (why or kept):
        why = html(cfg, path)
        if isinstance(why, NotOurs):
            kept, why = in_the_way(store, path, why), None
    outcome = _outcome(why or kept)
    f = pathlib.Path(store.dir) / STATUS
    try:
        last = f.read_text(encoding="utf-8").strip()
    except OSError:
        last = ""
    if last != outcome:
        if not (kept and kept.new):
            store.journal("publish", f"team dashboard {outcome}"[:300])
        from . import paths, whole_file

        try:
            whole_file.write(
                f, outcome + "\n", paths.worker_module("perms").SHARED_FILE_MODE
            )
        except OSError:
            pass
    return why


def refusal(state_dir) -> str:
    """Why the last publish kept the page rather than write over the file at the destination, which is not this
    deployment's page: the reason of the newest unsent page item (state_store.IN_THE_WAY's) while it is the last
    outcome STATUS keeps in STATE_DIR; "" otherwise."""
    from . import state_store

    pages = [
        i
        for i in state_store.unsent_items(state_dir)
        if i.get("type") == state_store.PAGE
    ]
    if not pages or pages[-1].get("why") != state_store.IN_THE_WAY:
        return ""
    reason = str(pages[-1].get("reason") or "")
    try:
        last = (pathlib.Path(state_dir) / STATUS).read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    return reason if last == _outcome(kept_line(reason)) else ""


def pull_requests(cfg: dict, dest: str, run=subprocess.run) -> str | None:
    """Copy the web host's priority requests file to `dest` (rsync sends only what changed; through the writer, `dest`
    is written whole with the writer's answer, empty when the web host's file is empty or not there), or, when this
    monitor serves the team dashboard, the requests its server took (state/team_requests.jsonl, beside `dest`). None
    when it was copied, when there is none yet (nobody has asked), or when nothing is configured; otherwise a one-line
    reason. Published to the web host, the requests are read only while the team dashboard is live by its settings
    (features.live: in standby too); in prototype priority requests are taken in where the page is served.
    """
    if mode(cfg) == "serve":
        src = requests_file(pathlib.Path(dest).parent)
        try:
            if src.exists():
                shutil.copyfile(src, dest)
        except OSError as exc:
            return f"{type(exc).__name__}: {exc}"
        return None
    pub = (cfg.get("publish") or {}).get("html") or {}
    if not pub.get("host") or not pub.get("requests"):
        return None
    from . import features

    if not (
        features.live(cfg, "dashboards.team") and features.active(cfg, "team-dashboard")
    ):
        return None
    if not key_here(cfg):
        from . import writer

        p = writer.through(
            [writer.WEB_REQUESTS], timeout_s=RSYNC_TIMEOUT_S + writer.START_S
        )
        if p.returncode != 0:
            return writer.said(p).removeprefix(NOT_READ)[:300]
        try:
            pathlib.Path(dest).write_text(p.stdout or "", encoding="utf-8")
        except OSError as exc:
            return f"{type(exc).__name__}: {exc}"
        return None
    return _rsync(cfg, _host(pub, pub["requests"]), dest, run, missing_ok=True)

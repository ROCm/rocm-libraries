# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""git's login to GitHub: the monitor's own git reads the watched repository with the read login.

GitHub asks git for a login only for a private repository (a public one is read with none, so the same settings serve
both), and git then asks its credential helpers. `entries(cfg)` gives git one helper, for GitHub's addresses (URL)
alone: gh's own (`gh auth git-credential`), run with the read login's folder and gh binary (gh.settings) and no token
variable, after an empty helper that drops any other one git's own settings name. The token stays in the read login's
folder: git asks gh for it each time.

The settings go in a process's environment (git's GIT_CONFIG_COUNT, GIT_CONFIG_KEY_<n> and GIT_CONFIG_VALUE_<n>, after
the entries already there: `env`), with GIT_TERMINAL_PROMPT=0, never into a git settings file. rk sets them for
itself and everything it starts while a command runs (`configure`, beside gh.configure): its clone and fetches, the
partial clone's fetches of the blobs a read lacks, its jobs; the Claude session gets them beside its read login
(orchestrator.logins_env), so its agents' git has them too. With a clone address that is not GitHub's (clone_url names
a mirror or a local path), and in the write broker, there are none.

PR code never gets them: worker/pr_env.py's list of what PR code's environment may hold has none of git's settings
variables, and a PR runner's slot sets its own (docker/rk_prcode.py job_env: the trees git may take as safe).

`failure(text)`: git's words for a login GitHub did not take, read in one place, as a Cause: what went wrong in plain
words and its fix (`Cause.fix(repo, environ)`), which names the read login (provision's clone, gitops' errors).
"""

from __future__ import annotations

import os
import re
import shlex
from typing import Callable, NamedTuple

from .derived import GITHUB as URL  # the addresses the helper answers for
from . import gh
from .gh import (
    TOKEN_VARS,
)  # read by gh before its folder's login: never passed on to the helper

KEY = f"credential.{URL}.helper"
COUNT = "GIT_CONFIG_COUNT"
# Set to 0 beside the helper: a login git cannot get fails at once, never waits on a prompt no one answers.
PROMPT = "GIT_TERMINAL_PROMPT"
_PROMPT_BEFORE: dict = (
    {}
)  # configure's environments: the PROMPT each had before it set it (None: none)


def github(address: str) -> bool:
    """Whether ADDRESS (a clone address) is GitHub's (URL)."""
    return address.startswith(URL + "/")


# GitHub's address in git's words: a URL of its own, or GitHub's alone (quoted, or at the end)
NAMED = re.compile(re.escape(URL) + r"(?:/|'|$)", re.M)


def helper(binary: str, folder: str) -> str:
    """The helper's command: gh (BINARY) answering git's credential request with the login in FOLDER (gh's own
    folder when it is ""), no token variable read first."""
    where = (
        f"GH_CONFIG_DIR={shlex.quote(folder)} " if folder else "unset GH_CONFIG_DIR; "
    )
    return f"!f() {{ unset {' '.join(TOKEN_VARS)}; {where}exec {shlex.quote(binary)} auth git-credential \"$@\"; }}; f"


def entries(cfg: dict, environ=None) -> list[tuple[str, str]]:
    """git's settings for the read login, (key, value) in order: none when the clone address is not GitHub's, nor in
    the write broker (gh.BROKERED in ENVIRON, default this process's environment), whose gh folder is the write login's
    (gh.login_dirs): its git gets no login of gh's."""
    from . import deploy  # a call-time import: deploy is large

    if (os.environ if environ is None else environ).get(gh.BROKERED) == "1":
        return []
    if not github(deploy.clone_url(cfg)):
        return []
    binary, env = gh.settings(cfg)
    return [(KEY, ""), (KEY, helper(binary, env.get("GH_CONFIG_DIR", "")))]


def _settings(base: dict) -> list[tuple[str, str]]:
    """The settings BASE's environment gives git (GIT_CONFIG_COUNT entries), in order; none when it gives a count
    git refuses."""
    try:
        n = int(base.get(COUNT) or 0)
    except ValueError:
        return []
    return [
        (base.get(f"GIT_CONFIG_KEY_{i}", ""), base.get(f"GIT_CONFIG_VALUE_{i}", ""))
        for i in range(max(n, 0))
    ]


def with_settings(base: dict, settings: list[tuple[str, str]]) -> dict:
    """The GIT_CONFIG_* variables that give git BASE's settings but KEY's, then SETTINGS: its earlier entries for the
    helper replaced, so that it is given once whatever gave it before."""
    kept = [(k, v) for k, v in _settings(base) if k != KEY] + list(settings)
    out = {COUNT: str(len(kept))}
    for i, (k, v) in enumerate(kept):
        out[f"GIT_CONFIG_KEY_{i}"], out[f"GIT_CONFIG_VALUE_{i}"] = k, v
    return out


def env(cfg: dict, base: dict | None = None) -> dict:
    """The variables to set over BASE (default this process's environment) so that git logs in to GitHub with the
    read login: see the module's docstring. {} when the clone address is not GitHub's.
    """
    settings = entries(cfg)
    if not settings:
        return {}
    return {
        **with_settings(os.environ if base is None else base, settings),
        PROMPT: "0",
    }


def configure(cfg: dict, environ=None) -> None:
    """ENVIRON (default this process's environment) with `env(cfg)` set, for git in this process and everything it
    starts from here on, as gh.configure does for gh; with {} (or a configuration whose clone address is not
    GitHub's), with the helper's entries taken out again and GIT_TERMINAL_PROMPT as it was, the other git settings
    kept.
    """
    e = os.environ if environ is None else environ
    try:
        settings = entries(cfg, e) if cfg else []
    except (
        Exception
    ):  # noqa: BLE001 - a configuration that names no repository or folders: no helper
        settings = []
    new = with_settings(e, settings)
    for k in [k for k in e if k.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_"))]:
        if k not in new:
            del e[k]
    if new[COUNT] == "0":
        new.pop(COUNT)
        e.pop(COUNT, None)
    e.update(new)
    if settings:
        _PROMPT_BEFORE.setdefault(id(e), e.get(PROMPT))
        e[PROMPT] = "0"
    elif id(e) in _PROMPT_BEFORE:
        before = _PROMPT_BEFORE.pop(id(e))
        if before is None:
            e.pop(PROMPT, None)
        else:
            e[PROMPT] = before


class Cause(NamedTuple):
    """A login GitHub did not take: what git says (PATTERN), in plain words (WORDS), and the fix (FIX(repo,
    environ))."""

    pattern: re.Pattern
    words: str
    fix: Callable


def _private_read(repo: str, environ):
    from . import ghlogins

    return ghlogins.private_read_fix(environ)


def _sso(repo: str, environ):
    from . import ghlogins

    return ghlogins.read_access_fix(repo, environ)


def _not_found(repo: str, environ):
    from . import ghlogins

    return ghlogins.probe_not_found_fix(repo, environ, issue=False)


# In the order they are tried. GitHub asks for a login for a private repository, and for one it has no repository of
# that name; git then has none to give when the read login is not set, or gh has none in its folder.
CAUSES = (
    Cause(
        re.compile(
            r"could not read (?:username|password)|terminal prompts disabled", re.I
        ),
        "GitHub asked for a login, as for a private repository, and git had none: the read login is not set, or gh "
        "has no login in its folder",
        _private_read,
    ),
    Cause(
        re.compile(
            r"authentication failed|invalid username or (?:password|token)|returned error: 401",
            re.I,
        ),
        "GitHub did not take the read login: its token has expired or was revoked",
        _private_read,
    ),
    Cause(
        re.compile(
            r"saml|single sign-on|\bsso\b|returned error: 403|403 forbidden", re.I
        ),
        "GitHub keeps the repository from the read login: its organization's single sign-on, or the login cannot "
        "read it",
        _sso,
    ),
    Cause(
        re.compile(r"repository not found|repository '[^']*' not found", re.I),
        "GitHub shows the read login no such repository: repository.name names another, or the login cannot read it",
        _not_found,
    ),
)


NO_LOGIN, REFUSED, BARRED, NOT_FOUND = CAUSES


def failure(text: str) -> Cause | None:
    """The first of CAUSES whose pattern git's words TEXT match; None for a failure that is no login's."""
    return next((c for c in CAUSES if c.pattern.search(text or "")), None)

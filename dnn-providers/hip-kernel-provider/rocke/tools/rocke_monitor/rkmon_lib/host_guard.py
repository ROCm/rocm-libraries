# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""What this deployment puts on a host is provably its own, and it changes nothing that is not: the mark it puts on
what it makes on the team dashboard's web host, and the README section every refusal of a clash names (`see`: what the
package puts on each host, and the rule).

The rule: before the package starts, installs or writes anything on a host, it looks at what is there. When its action
would stop, disable, replace, take over or overwrite something it did not put there itself, it refuses, changes
nothing, says what it found, and names the two ways forward: share what runs there, with its owners' agreement, or use
another host, port or folder. Taking over someone else's service is for its owners to do, never the package.

- KEY: the configuration name of the internal state key that keeps this deployment's mark (team_dashboard's
  deployment_mark in schema/internal_state.schema.json): 32 hex digits (PATTERN), made at random the first time
  something needs it (`made`). It is no one's decision, so no settings file holds it; rkmon adopt leaves an earlier
  monitor's mark behind and keeps this deployment's own (rkmon_lib/adopt.py).
- `read(cfg) -> str`: the mark the running configuration CFG holds (the internal state's, merged at load); "" while
  there is none, when nothing on a host carries it yet.
- `made(home) -> str`: the mark in the internal state of the monitor's home HOME, made first when there is none, under
  the state's lock, so that two processes that make it at once keep one; the monitor and the writer share the file.
  state_store.StateError, with nothing written, when the state cannot be read or written (its fix the state's own).
- `line(mark) -> str`: the line that carries MARK on the web host: LINE_START, then the mark. The request service's
  mark file holds it, and its unit file holds it as a comment (tools/webhost_remote.py reads it back, by its own copy
  of the line's form, which a test holds to this one).
- `page_tag(mark) -> str`: the tag that carries MARK in the team dashboard's page, in its head: a generator tag whose
  content is MARK's line. PAGE_TAG_START, the tag up to the mark, tells another deployment's page (rkmon_lib/publish.py,
  whose push replaces only a page that carries this deployment's tag, or one it can prove its own otherwise).
- `see() -> str`: the words that name the README section, last in the fix of a refusal.
- `web_host_fix(environ=os.environ, older=False) -> checks.Steps`: the two ways forward when something on the web host
  is in the way and is not this deployment's: share it, with its owners' agreement, or set another web host, port or
  site folder in the deploy settings file (doctor.settings_file), then the README section (`see`). It never leads to
  stopping or replacing what is there: that is for its owners to do. OLDER, an older package's service for the page
  among what is in the way: its owner's own way too, which they choose, never the package: the install that replaces
  that service, it alone (web_host_install.install_command with replace_older).
- `page_fix(environ=os.environ) -> checks.Steps`: the two ways forward when the file at the page's place on the web
  host is not this deployment's page: its owners agree that the page goes there, and move their file aside
  themselves, as the package never removes it; or set another web host or site folder in the deploy settings file,
  then the README section.

The Claude session can write the state file, as it can the web host's own keys (rkmon_lib/host_keys.py), and so the
mark: a mark it changes makes what this deployment put on the web host look like another's, which the install and the
page's push then refuse, and changes nothing there.
"""

from __future__ import annotations

import os
import re
import secrets

KEY = "publish.html.mark"
PATTERN = re.compile(r"[0-9a-f]{32}")
LINE_START = "rocKE monitor mark: "
PAGE_TAG_START = "<meta name='generator' content='" + LINE_START


def read(cfg: dict) -> str:
    """The mark the running configuration CFG holds, "" for none: see the module's docstring."""
    from . import registry

    mark = str(registry.value(cfg, KEY) or "")
    return mark if PATTERN.fullmatch(mark) else ""


def made(home) -> str:
    """The mark in the internal state of HOME, made first when there is none: see the module's docstring."""
    from . import config, registry, state_store

    try:
        with state_store.locked_in(config.state_dir(home)):
            mark = registry.get(state_store.read(home), KEY)
            if not (isinstance(mark, str) and PATTERN.fullmatch(mark)):
                mark = secrets.token_hex(16)
                state_store.set(home, KEY, mark, held=True)
    except OSError as exc:
        raise state_store.unwritable(home, exc) from None
    return mark


def line(mark: str) -> str:
    """The line that carries MARK on the web host: see the module's docstring."""
    return LINE_START + mark


def page_tag(mark: str) -> str:
    """The tag that carries MARK in the team dashboard's page: see the module's docstring."""
    return f"{PAGE_TAG_START}{mark}'>"


def see() -> str:
    """The words that name the README section, last in a refusal's fix."""
    return '(README.md, "What the package puts on each host")'


def web_host_fix(environ=os.environ, older=False):
    """The two ways forward when something on the web host is in the way and is not this deployment's: see the
    module's docstring."""
    from . import checks, doctor, web_host_install

    owner = ()
    if older:
        owner = (
            "; or, when the older package's service is yours, replace it:",
            web_host_install.install_command(environ, replace_older=True),
        )
    return checks.Steps(
        (
            "agree with its owners to share it, or set another web host, port or site folder in",
            *doctor.settings_file(environ),
            *owner,
            see(),
        )
    )


def page_fix(environ=os.environ):
    """The two ways forward when the file at the page's place is not this deployment's page: see the module's
    docstring."""
    from . import checks, doctor

    return checks.Steps(
        (
            "when its owners agree that the page goes there, they move their file aside themselves, and the next push "
            "writes the page; or set another web host or site folder in",
            *doctor.settings_file(environ),
            see(),
        )
    )

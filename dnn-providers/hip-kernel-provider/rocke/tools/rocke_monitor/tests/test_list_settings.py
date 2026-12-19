# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Every setting of the deploy settings file that is a list (each array in schema/deploy_settings.schema.json, found
there as the test runs, so a list added later is in), given two items: in the configuration rkmon check reads and in
the one the monitor runs, each configuration key the setting feeds (rkmon_lib/deploy_tree.py) holds the two items, and
each reader of that key sees two items, never one that joins them: check 6's settings and rows
(rkmon_lib/ticket_fields.py), for each setting they read, and each other reader (READERS).
"""

import copy
import itertools
import json
import pathlib
import re
import shlex
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True

from rkmon_lib import (  # noqa: E402
    agentic,
    breakage,
    config,
    deploy_tree,
    file_types,
    gpu,
    runtime_config,
    settings_file,
    tickets,
)
from rkmon_lib import ticket_fields as tf  # noqa: E402
from rkmon_lib.store import Store, empty_state  # noqa: E402

# An invented project key, built at run time (the privacy check looks for <KEY>-<n>), and an invented site.
PROJ = "TK" + "T"
SITE = "example-site"
# The rest of the file each list setting is given in: ticket creation on, filing in PROJ on SITE.
BASE = {
    "features": {
        "ticket_creation": {
            "found_issue_tickets": {"enabled": True},
            "mode": "prototype",
            "project_key": PROJ,
        }
    },
    "integrations": {"atlassian_cli": {"jira_url": f"https://{SITE}.atlassian.net"}},
}
# What a list's two items are: the first two of these that its schema takes together (settings_file.fits).
CANDIDATES = ("item-one", "item-two", 1, 2)
# Each list setting where two items are wrong by design, by its key, with the reason in a comment beside it.
SKIPPED = frozenset()
COMMANDS = ROOT / "agentic" / "skills" / "rocke-monitor" / "commands.md"


def list_settings() -> list:
    """The key of each list setting of the deploy settings file, in the schema's order (settings_file.schema_keys)."""
    out = {}
    for path, node, _required in settings_file.schema_keys(file_types.DEPLOY.load()):
        kinds = node.get("type")
        if "array" in (kinds if isinstance(kinds, list) else [kinds]):
            out[path] = None
    return list(out)


def two_items(path: str) -> list:
    """Two items the list setting PATH takes: see CANDIDATES."""
    doc = settings_file.Document(file_types.DEPLOY, file_types.DEPLOY.version, {})
    for pair in itertools.combinations(CANDIDATES, 2):
        if settings_file.fits(doc, path, list(pair)):
            return list(pair)
    raise AssertionError(f"{path} takes no two of {CANDIDATES}: add two it takes")


def configurations(values: dict) -> dict:
    """The configurations a deploy settings file's VALUES make, by who reads them: rkmon check's (deploy_tree.read's,
    deploy_tree.to_config) and the monitor's (runtime_config.from_settings, what its container runs).
    """
    return {
        "rkmon check's": deploy_tree.to_config(values),
        "the monitor's": runtime_config.from_settings(values).values,
    }


def held(internal: str, value) -> list:
    """The items the configuration key INTERNAL's VALUE holds, as the file gave them: read back where the deploy tree
    reads it back (deploy_tree.file_value), else each entry of the list it is, or VALUE as one item.
    """
    try:
        return list(deploy_tree.file_value(internal, value))
    except ValueError:
        return list(value) if isinstance(value, list) else [value]


def options(words: list) -> dict:
    """The labels and the components a `jira issue create` command's WORDS give, as the CLI takes each: the text of
    --labels split at each comma, each part as it is, spaces kept; and the names in the JSON of --field-json
    components=. The skill's command leaves out each of the two options while it reads "(not set up)".
    """
    out = {"labels": [], "components": []}
    for flag, value in zip(words, words[1:]):
        if flag == "--labels" and value != agentic.NOT_SET:
            out["labels"] = value.split(",")
        elif flag == "--field-json" and value.startswith("components="):
            field = value[len("components=") :]
            if field != agentic.NOT_SET:
                out["components"] = [c["name"] for c in json.loads(field)]
    return out


def filed(cfg: dict) -> dict:
    """`options` of the command the filer runs under CFG (tickets.add, then tickets.file_ticket) for a proposed ticket
    that names no labels or components of its own."""
    draft = tickets.parse(
        "---\ntitle: A case is skipped on every runner\npriority: P2\nsummary: one case reports SKIPPED\n---\n"
        "What happens: it is skipped.\n"
    )
    calls = []

    def run(cmd):
        calls.append(cmd)
        return 0, json.dumps({"key": f"{PROJ}-1"})

    with tempfile.TemporaryDirectory() as tmp:
        store = Store(pathlib.Path(tmp) / "state")
        store.save(empty_state())
        with store.locked(wait=True):
            st = store.load()
            added, why, tid = tickets.add(cfg, st, store, draft)
            store.save(st)
        assert added, why
        tickets.file_ticket(cfg, tickets.find(store.load(), tid), "op", run=run)
    [cmd] = calls
    return options(cmd)


def commanded(cfg: dict) -> dict:
    """`options` of the skill's File a ticket command (agentic/skills/rocke-monitor/commands.md), its placeholders
    filled with CFG's values as the render fills them (agentic.values, agentic.fill)."""
    text = COMMANDS.read_text(encoding="utf-8")
    [row] = [line for line in text.splitlines() if line.startswith("| File a ticket |")]
    [command] = re.findall(r"`(<RK> atlassian [^`]*)`", row)
    return options(shlex.split(agentic.fill(command, agentic.values(cfg))))


def check_rows(cfg: dict, items: list) -> list:
    """Check 6's rows under CFG, over a project whose new "Task" takes labels and allows exactly ITEMS as its
    components."""
    meta = f"/rest/api/3/issue/createmeta/{PROJ}/issuetypes"
    allowed = [{"id": str(n), "name": item} for n, item in enumerate(items)]
    fields = [
        {"fieldId": "summary", "name": "Summary", "required": True},
        {"fieldId": "labels", "name": "Labels", "required": False},
        {"fieldId": "components", "name": "Components", "allowedValues": allowed},
    ]
    answers = {
        meta: {"issueTypes": [{"id": "10001", "name": "Task", "subtask": False}]},
        f"{meta}/10001": {"fields": fields},
    }

    def run(words):
        answer = answers.get(words[words.index("--path") + 1].partition("?")[0])
        return (0, json.dumps(answer)) if answer else (1, "HTTP 404")

    return tf.checked(cfg, "~/rkmon-deploy.yaml", run, lambda: True, "rkmon").rows


# Each reader of a configuration key a list setting feeds, by that key, but check 6 (the test reads its settings and
# rows for each setting they take): its name -> the items it sees in a configuration. A reader that only shows the
# items to people (summary.py's rows, the admin dashboard's, a placeholder in the skill's prose) is not one: people
# read a text with commas between the items as the list.
READERS = {
    "scope.labels": {"config.scope": lambda cfg: list(config.scope(cfg).labels)},
    "gpu.accounts": {"gpu.settings": lambda cfg: gpu.settings(cfg)["accounts"]},
    "gpu.exclude": {"gpu.settings": lambda cfg: gpu.settings(cfg)["exclude"]},
    "incident_issue.labels": {"breakage.extra_labels": breakage.extra_labels},
    "jira.labels": {
        "the filer": lambda cfg: filed(cfg)["labels"],
        "the skill's File a ticket command": lambda cfg: commanded(cfg)["labels"],
    },
    "jira.component": {
        "the filer": lambda cfg: filed(cfg)["components"],
        "the skill's File a ticket command": lambda cfg: commanded(cfg)["components"],
    },
}


class TestEveryListSetting(unittest.TestCase):
    def test_two_items_are_two_for_every_reader(self):
        """Each list setting, given two items in a file of BASE: in each configuration the file makes, every key it
        feeds holds them (a list with each item an entry of its own, or a text the deploy tree reads back as them),
        check 6's settings give them and its rows pass over a project that allows exactly them, and each reader of
        the key sees them."""
        found = list_settings()
        self.assertIn("features.ticket_creation.components", found)
        self.assertLessEqual(SKIPPED, set(found))
        fed = set()
        for path in (p for p in found if p not in SKIPPED):
            items = two_items(path)
            values = copy.deepcopy(BASE)
            deploy_tree.put(values, path, items)
            internals = [i for p, i in deploy_tree.feeds() if p == path]
            fed.update(internals)
            for where, cfg in configurations(values).items():
                with self.subTest(setting=path, configuration=where):
                    self.assertTrue(internals, "it feeds no configuration key")
                    for internal in internals:
                        got = held(internal, deploy_tree.get(cfg, internal))
                        self.assertEqual(
                            [x for x in got if x in items], items, internal
                        )
                        for name, reader in READERS.get(internal, {}).items():
                            self.assertEqual(reader(cfg), items, f"{internal}: {name}")
                    key = path[len(tf.SECTION) + 1 :]
                    if path.startswith(tf.SECTION + ".") and key in tf.settings_of(cfg):
                        self.assertEqual(tf.settings_of(cfg)[key], items, "settings_of")
                        rows = check_rows(cfg, items)
                        self.assertEqual(
                            [r.status for r in rows], ["PASS"], [r.found for r in rows]
                        )
        self.assertLessEqual(set(READERS), fed)  # READERS names keys list settings feed

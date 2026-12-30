# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The digest of a coverage-cache entry follows the order of the keys in its rows.

A build writes the form rows it is given as text and records the sha256 of that text, so rows
that differ only in the order of their keys are other rows to it. An entry must give the rows
as they were probed, or miss. The probes are the stand-ins of ``test_coverage_cache``. CPU only.
"""

import hashlib
import json

import pytest
from kintsugi.advisor.zeroshot import coverage

from .test_coverage_cache import ARCH, fake, files, rewrite  # noqa: F401 - fake is the fixture


def text(rows):
    """``rows`` as the driver writes the form rows of a build."""
    return json.dumps(rows, indent=1) + "\n"


def _row_keys(record):
    record["rows"] = [dict(reversed(row.items())) for row in record["rows"]]


def _verdict_keys(record):  # of each layout of a matrix row
    for row in record["rows"]:
        row["layouts"] = {name: dict(reversed(v.items())) for name, v in row["layouts"].items()}


def _layout_order(record):  # of each form row
    for row in record["rows"]:
        row.update({name: dict(reversed(row[name].items())) for name in ("layouts", "reasons")})


def _sorted_keys(record):  # as a tool that sorts the keys of every object writes the file
    return json.loads(json.dumps(record, sort_keys=True))


def reorder(path, edit):
    """Apply ``edit`` to the entry at ``path`` and leave its digest alone. Returns the rows the
    entry then holds, which are the values that were stored, with keys in another order."""
    before = json.loads(path.read_text())
    rewrite(path, edit, sign=False)
    after = json.loads(path.read_text())
    assert after["rows_sha256"] == before["rows_sha256"]
    assert after["rows"] == before["rows"] and text(after["rows"]) != text(before["rows"])
    return coverage._decode(after["rows"])


@pytest.mark.parametrize("edit", [_row_keys, _verdict_keys, _sorted_keys])
def test_matrix_rows_with_keys_in_another_order_are_probed_again(
    fake, monkeypatch, edit  # noqa: F811 - the fixture
):
    calls, _, cache = fake
    first = coverage.matrix(ARCH)
    (path,) = files(cache)
    stored = path.read_text()
    assert reorder(path, edit) == first  # equal rows, only the order of their keys differs
    monkeypatch.setattr(coverage, "_MATRIX", {})
    second = coverage.matrix(ARCH)
    assert text(second) == text(first)
    assert calls["probe"] == 8 and path.read_text() == stored  # a miss, probed and replaced


@pytest.mark.parametrize("edit", [_row_keys, _layout_order, _sorted_keys])
def test_form_rows_with_keys_in_another_order_are_probed_again(
    fake, monkeypatch, edit  # noqa: F811 - the fixture
):
    calls, _, cache = fake

    def variants(arch, rows):  # the fixture's stand-in lists one layout, and order needs two
        calls["variants"] += 1
        return [
            {
                "type": row["type"],
                "variant": "v",
                "class": "c",
                "layouts": {"NN": "refused", "NT": "scoped"},
                "reasons": {"NN": "r", "NT": "s"},
                "status": "scoped",
            }
            for row in rows
        ]

    monkeypatch.setattr(coverage, "variants", variants)
    first = coverage.variant_rows(ARCH)
    (path,) = files(cache, "variants")
    stored = path.read_text()
    assert reorder(path, edit) == first
    monkeypatch.setattr(coverage, "_VARIANTS", {})
    second = coverage.variant_rows(ARCH)
    assert text(second) == text(first)  # the text of the build's forms file, and so its sha256
    assert calls["variants"] == 2 and path.read_text() == stored


def test_the_digest_of_an_entry_is_that_of_its_rows_as_text_in_their_order(
    fake,  # noqa: F811 - the fixture
):
    _, _, cache = fake
    coverage.variant_rows(ARCH)
    for kind in ("matrix", "variants"):
        (path,) = files(cache, kind)
        record = json.loads(path.read_text())
        ordered = hashlib.sha256(json.dumps(record["rows"]).encode()).hexdigest()
        assert record["rows_sha256"] == ordered == coverage._payload_digest(record["rows"])


@pytest.mark.parametrize("digest", ["over the rows with their keys sorted", "today's"])
def test_an_entry_of_the_schema_whose_digest_ignored_key_order_is_probed_again(
    fake, monkeypatch, digest  # noqa: F811 - the fixture
):
    """The schema says what ``rows_sha256`` covers. An entry of the earlier one is not read as
    today's, either as that schema wrote it or with today's digest under the earlier id."""
    calls, _, cache = fake
    first = coverage.matrix(ARCH)
    (path,) = files(cache)
    stored = path.read_text()

    def earlier(record):
        record["schema"] = "kintsugi.coverage-cache/2"
        if digest != "today's":
            canonical = json.dumps(record["rows"], sort_keys=True, separators=(",", ":"))
            record["rows_sha256"] = hashlib.sha256(canonical.encode()).hexdigest()

    rewrite(path, earlier, sign=False)
    monkeypatch.setattr(coverage, "_MATRIX", {})
    assert coverage.matrix(ARCH) == first
    assert calls["probe"] == 8 and path.read_text() == stored

# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Beta-free conversion bodies/identities, without changing stock helpers.

Feature: gate the executable beta/C read on UseBeta for BespokeNarrowing
solutions and distinguish their beta-off helper symbols. Restoring
unconditional beta emission / shared names breaks it.
Feature: a UseBeta:false solution without BespokeNarrowing keeps the helpers the
stock generator emits for it (the stock generator ignores UseBeta here, so they
equal its beta-on helpers, compared in the same run); the host does not guard it,
so it must still apply a runtime beta. Applying the beta-free body to keyless
solutions breaks it.
Preservation: complete stock helper sources are anchored in the stock source snapshots.
"""
import re

import pytest

from conversion_helper_common import DATA, beta_variant, conversion_helpers

pytestmark = pytest.mark.unit
RECIPES = ("gfx950_TN_pgr2.yaml", "gfx950_NN_pgr0.yaml")


def executable(source):
    # Comments cannot satisfy or trip a code-path assertion.
    return re.sub(r"/\*.*?\*/|//[^\n]*", "", source, flags=re.S)


@pytest.fixture(scope="module", params=RECIPES, ids=lambda name: name[:-5])
def stock_helpers(request):
    _, helpers = conversion_helpers(DATA / request.param)
    return request.param, helpers


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda name: name[:-5])
def test_beta_off_conversion_has_no_c_read(tmp_path, recipe):
    path = beta_variant(DATA / recipe, tmp_path / "beta_off.yaml", False, bespoke=True)
    solution, helpers = conversion_helpers(path)
    assert solution["ProblemType"]["UseBeta"] is False
    for name, source in helpers.items():
        code = executable(source)
        assert not re.search(r"\barg\.C\b|\bptr\s*\[\s*idxC\b", code), \
            f"beta-off conversion {name} still contains a C read"
        assert not re.search(r"if\s*\(\s*arg\.beta\s*!=", code), \
            f"beta-off conversion {name} still contains the runtime beta branch"


def test_beta_off_conversion_names_do_not_alias_beta_on(tmp_path, stock_helpers):
    recipe, stock_helpers = stock_helpers
    path = beta_variant(DATA / recipe, tmp_path / "beta_off.yaml", False, bespoke=True)
    _, bespoke = conversion_helpers(path)
    assert len(stock_helpers) == len(bespoke)
    assert set(stock_helpers).isdisjoint(bespoke), \
        f"beta-on/off conversion helper symbol collision: {sorted(set(stock_helpers) & set(bespoke))}"


def test_keyless_beta_off_conversion_keeps_stock_helpers(tmp_path, stock_helpers):
    recipe, stock_helpers = stock_helpers
    path = beta_variant(DATA / recipe, tmp_path / "keyless_beta_off.yaml", False, bespoke=False)
    solution, helpers = conversion_helpers(path)
    assert solution["ProblemType"]["UseBeta"] is False
    assert helpers == stock_helpers, \
        "keyless UseBeta:false conversion helper names/source differ from the stock beta-on helpers"

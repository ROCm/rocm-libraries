#!/usr/bin/env python3
# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Writes TestGfx942AttentionDenseScoreGoldens.inc, the rocKE side of the cold score's
policy arms in packs/Gfx942AttentionDenseNative.cpp, which
TestGfx942AttentionDenseMatchers.cpp checks the C++ against:

  * POLICY_GOLDENS: per (dtype, head size, grid kind), what an unset use_cfvst and
    use_exp2_fast resolve to (default_use_cfvst, default_use_exp2_fast), restated by
    gfx942AttentionDenseCfvstPolicy and gfx942AttentionDenseExp2FastPolicy;
  * SCORE_GOLDENS: every kernel of hipkernel:Gfx942AttentionDense's full enumeration
    (registry_enumerator over configs/gfx942_attention_dense.engine.yaml), with its cell,
    the KMD fields the score reads, and whether it is its cell's policy arm on the
    one-CTA-per-block grid (the gfx942_dense_qbminor base spec, the cell default) or on
    the persistent grid (the gfx942_dense_persist_aot base spec, D128 cells without an
    additive bias: the persistent pin does not serve a bias, so a bias cell has no
    persistent arm). A kernel's use_additive_bias, right_bound and causal_bottom_right are
    part of its row. The band cells (the manifest's enumerate.also sections: lookahead,
    left-only and two-sided windows, bottom-right causal) are numbered after the primary
    cells; each ships its tile sweep on the one-CTA-per-block grid only, so none has a
    persistent arm.

    cd projects/hipdnn/tools/IngestorGenerator
    .venv/bin/python ../../../../dnn-providers/hip-kernel-provider/src/tests/engines/\\
kernel_ingestor_engine/packs/gen_gfx942_attention_dense_score_goldens.py [--check]

--check writes nothing and exits 1 when the checked-in table has drifted from the rendered
one in a way ALLOWED_DRIFT does not name; IngestorGenerator's
tests/test_attention_dense_goldens.py runs the same check.

The check is a row diff, not a text comparison, so it fails only for what the C++ test
relies on. SCORE_GOLDENS rows are keyed by the kernel (every field but the cell index and
the two policy-arm flags). Always a failure: POLICY_GOLDENS differing, a kernel whose
policy-arm flags changed (the property the C++ test checks), or a cell whose kernels split
or merge. A failure unless an ALLOWED_DRIFT entry names it: a kernel the enumeration added
that the table lacks, or a table row the enumeration no longer has. Each entry names the
change and why the table may lag it; regenerating the table instead empties the drift.
"""

from __future__ import annotations

import ast
import itertools
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[7]
GEN = REPO / "projects/hipdnn/tools/IngestorGenerator"
sys.path.insert(0, str(GEN))
sys.path.insert(0, str(GEN / "tools"))

import registry_enumerator as enumerator  # noqa: E402

OUT = Path(__file__).with_name("TestGfx942AttentionDenseScoreGoldens.inc")
MANIFEST = GEN / "configs/gfx942_attention_dense.engine.yaml"
PERSIST_PIN = "gfx942_dense_persist_aot"
# The shape every catalog record is built at; the C++ test's records carry the same. The
# bottom-right band section seeds its build at seqlen_q 256 (its kernel reads the diagonal
# offset at runtime); the score never reads seqlen_q, so it is not compared.
CANONICAL = {
    "batch": 1,
    "seqlen_kv": 512,
    "num_query_heads": 8,
    "num_kv_heads": 8,
}

# SCORE_GOLDENS columns, in ScoreGolden's order: the cell index, the kernel's KMD fields
# (its identity in the drift check) and the two policy-arm flags.
KMD_FIELDS = (
    "dtype",
    "head_size",
    "causal",
    "sliding_window",
    "emit_lse",
    "block_m",
    "block_n",
    "lds_row_pad",
    "pv_priority",
    "persistent",
    "num_persistent",
    "persist_decode",
    "nonpersist_decode",
    "lds_num_buffers",
    "v_reg_prefetch",
    "causal_diag_split",
    "o_store_width",
    "pv_loop_order",
    "use_cfvst",
    "use_exp2_fast",
    "lds_k_group_pad",
    "use_additive_bias",
    "right_bound",
    "causal_bottom_right",
)
_STRING_FIELDS = frozenset(
    {"dtype", "persist_decode", "nonpersist_decode", "pv_loop_order"}
)


@dataclass(frozen=True)
class AllowedDrift:
    """One named change the checked-in table may lag: rows of ``kind`` ("added": in the
    enumeration, not the table; "removed": in the table, not the enumeration) for which
    ``matches(kmd)`` holds, ``kmd`` being the row's KMD fields by name."""

    name: str
    reason: str
    kind: str
    matches: Callable[[dict], bool]


# Empty while the table is current. Add an entry, rather than regenerating, when a change
# adds or retires kernels that the C++ property does not need to see yet; say why.
ALLOWED_DRIFT: tuple[AllowedDrift, ...] = ()


def policy_rows():
    from kernels.gfx942.attention_dense import default_use_cfvst, default_use_exp2_fast

    rows = []
    for dtype, head_size, persistent in itertools.product(
        ("bf16", "fp16"), (64, 128), (False, True)
    ):
        rows.append(
            (
                dtype.upper(),
                head_size,
                persistent,
                default_use_cfvst(head_size, dtype),
                default_use_exp2_fast(head_size, dtype, persistent),
            )
        )
    return rows


def score_rows():
    manifest = enumerator.load_manifest(str(MANIFEST))
    enumerator.bind_provider(manifest.get("provider_root"))
    registry = enumerator.Registry(manifest)
    enumeration = enumerator.enumerate_space(manifest, registry)
    config = enumerator.build_config(manifest, registry, warn=lambda _: None)
    kernels = config["packs"][0]["kernels"]
    assert len(kernels) == len(enumeration.rows)

    persist = [p for p, _ in registry.extra_pins if p["spec_id"] == PERSIST_PIN]
    assert len(persist) == 1, registry.extra_pins
    # The primary section's cells first, so their indices are the persistent pin's, then
    # each enumerate.also section's.
    cells = registry.cells()
    all_cells = [cell for section in registry.sections() for cell in section.cells()]
    # The persistent pin declines a bias cell (the persistent grid has no bias form), so
    # only the cells without one have a persistent arm.
    persist_base = {
        index: registry.base_spec(cell, persist[0])
        for index, cell in enumerate(cells)
        if cell["hdim_q"] == 128 and not cell["use_attn_bias"]
    }

    def cell_index(cell):
        return next(i for i, c in enumerate(all_cells) if c == cell)

    rows = []
    seen_persist = set()
    for (cell, spec, is_default), kernel in zip(enumeration.rows, kernels):
        md = kernel["metadata"]
        assert all(md[k] == v for k, v in CANONICAL.items()), kernel["name"]
        index = cell_index(cell)
        persistent_policy = persist_base.get(index) == spec
        if persistent_policy:
            assert index not in seen_persist, kernel["name"]
            seen_persist.add(index)
        rows.append((index, md, is_default, persistent_policy))
    assert seen_persist == set(persist_base), sorted(set(persist_base) - seen_persist)
    return rows


def table_rows() -> list[tuple]:
    """SCORE_GOLDENS for the current manifest enumeration: ``(cell, *KMD_FIELDS,
    grid_policy, persistent_policy)`` per kernel."""
    return [
        (index, *(md[name] for name in KMD_FIELDS), bool(grid), bool(persistent))
        for index, md, grid, persistent in score_rows()
    ]


def render() -> str:
    """The .inc text for the current rocKE policies and manifest enumeration."""
    # Bind the manifest's rocKE before policy_rows imports it, so both halves of the
    # table come from the same tree whatever is first on sys.path.
    enumerator.bind_provider(
        enumerator.load_manifest(str(MANIFEST)).get("provider_root")
    )
    return render_table(policy_rows(), table_rows())


def _c(name: str, value) -> str:
    if name in _STRING_FIELDS:
        return f'"{value}"'
    return str(value)


def render_table(policies: Sequence[tuple], scores: Sequence[tuple]) -> str:
    """The .inc text for ``policies`` (policy_rows) and ``scores`` (table_rows)."""
    lines = [
        "// Copyright © Advanced Micro Devices, Inc., or its affiliates.",
        "// SPDX-License-Identifier:  MIT",
        "",
        "// Generated by gen_gfx942_attention_dense_score_goldens.py from rocKE and the",
        "// gfx942_attention_dense manifest's full enumeration. Do not edit.",
        "// clang-format off",
        "",
    ]

    def b(value):
        return "true" if value else "false"

    lines.append(
        f"inline constexpr std::array<PolicyGolden, {len(policies)}> POLICY_GOLDENS{{{{"
    )
    lines += [
        f'    {{"{dtype}", {head_size}, {b(persistent)}, {b(cfvst)}, {b(exp2)}}},'
        for dtype, head_size, persistent, cfvst, exp2 in policies
    ]
    lines += [
        "}};",
        "",
        "// cell, dtype, head_size, causal, sliding_window, emit_lse, block_m, block_n,",
        "// lds_row_pad, pv_priority, persistent, num_persistent, persist_decode,",
        "// nonpersist_decode, lds_num_buffers, v_reg_prefetch, causal_diag_split,",
        "// o_store_width, pv_loop_order, use_cfvst, use_exp2_fast, lds_k_group_pad,",
        "// use_additive_bias, right_bound, causal_bottom_right, grid policy arm,",
        "// persistent policy arm",
        f"inline constexpr std::array<ScoreGolden, {len(scores)}> SCORE_GOLDENS{{{{",
    ]
    for row in scores:
        kmd = ", ".join(_c(name, value) for name, value in zip(KMD_FIELDS, row[1:-2]))
        lines.append(f"    {{{row[0]}, {kmd}, {b(row[-2])}, {b(row[-1])}}},")
    lines += ["}};", "", "// clang-format on", ""]
    return "\n".join(lines)


def _block(text: str, name: str) -> list[str]:
    """The row lines of the ``name`` array in ``text``."""
    start = text.index(f" {name}{{{{")
    body = text[text.index("\n", start) + 1 : text.index("\n}};", start)]
    return [line.strip() for line in body.splitlines() if line.strip()]


def _parse_row(line: str) -> tuple:
    inner = line.removeprefix("{").removesuffix("},")
    inner = inner.replace("true", "True").replace("false", "False")
    return ast.literal_eval(f"({inner},)")


def parse_table(text: str) -> tuple[list[tuple], list[tuple]]:
    """``(policies, scores)`` as render_table writes them."""
    return (
        [_parse_row(line) for line in _block(text, "POLICY_GOLDENS")],
        [_parse_row(line) for line in _block(text, "SCORE_GOLDENS")],
    )


def _kmd(row: tuple) -> dict:
    return dict(zip(KMD_FIELDS, row[1:-2]))


def drift(
    checked_in: str,
    policies: Sequence[tuple] | None = None,
    scores: Sequence[tuple] | None = None,
    allowed: Sequence[AllowedDrift] = ALLOWED_DRIFT,
) -> list[str]:
    """What the checked-in table gets wrong about the enumeration that ``allowed`` does
    not excuse; empty when the C++ test still checks the current property. ``policies``
    and ``scores`` default to the current rocKE and manifest."""
    if policies is None or scores is None:
        enumerator.bind_provider(
            enumerator.load_manifest(str(MANIFEST)).get("provider_root")
        )
        policies = policy_rows() if policies is None else policies
        scores = table_rows() if scores is None else scores
    old_policies, old_scores = parse_table(checked_in)
    problems = []
    if [tuple(p) for p in old_policies] != [tuple(p) for p in policies]:
        problems.append("POLICY_GOLDENS differs from rocKE's cfvst / exp2-fast policy")

    def keyed(rows, side):
        out = {}
        for row in rows:
            key = tuple(row[1:-2])
            if key in out:
                problems.append(f"{side} lists one kernel twice: {_kmd(row)}")
            out[key] = row
        return out

    old, new = keyed(old_scores, "the table"), keyed(scores, "the enumeration")
    common = old.keys() & new.keys()
    for key in sorted(common, key=repr):
        if old[key][-2:] != new[key][-2:]:
            problems.append(
                f"policy arm moved (grid, persistent) {old[key][-2:]} -> "
                f"{new[key][-2:]}: {_kmd(new[key])}"
            )
    # Cells are compared as groupings: the numbers may shift when cells are added.
    pairs = {(old[key][0], new[key][0]) for key in common}
    for side, index in (("table", 0), ("enumeration", 1)):
        seen = {}
        for pair in sorted(pairs):
            other = seen.setdefault(pair[index], pair[1 - index])
            if other != pair[1 - index]:
                problems.append(
                    f"{side} cell {pair[index]} splits or merges across cells "
                    f"{other} and {pair[1 - index]}"
                )
    for kind, keys, rows in (
        ("added", new.keys() - old.keys(), new),
        ("removed", old.keys() - new.keys(), old),
    ):
        rules = [rule for rule in allowed if rule.kind == kind]
        unexplained = [
            rows[key]
            for key in sorted(keys, key=repr)
            if not any(rule.matches(_kmd(rows[key])) for rule in rules)
        ]
        if unexplained:
            shown = "; ".join(str(_kmd(row)) for row in unexplained[:3])
            problems.append(
                f"{len(unexplained)} kernel(s) {kind} that no ALLOWED_DRIFT entry names "
                f"(regenerate the table or add an entry): {shown}"
            )
    return problems


def main(argv=None):
    check = "--check" in (sys.argv[1:] if argv is None else argv)
    if check:
        problems = drift(OUT.read_text(encoding="utf-8"))
        for problem in problems:
            print(f"{OUT.name}: {problem}", file=sys.stderr)
        if problems:
            return 1
        print(f"{OUT.name} has no unexplained drift")
        return 0
    OUT.write_text(render(), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

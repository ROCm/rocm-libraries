"""The gfx950 dense attention bundle cases and the shipped catalog name the same head
sizes, and the catalog keys on head size rather than on head counts.

The shared SdpaFwd sweeps vary one axis at a time off a baseline cell. Before the catalog
collapse each (head size, Hq, Hkv) was its own entry, so the cases had to reach every one
of them. One kernel now serves every head configuration, because the kernel reads both
head counts as kernargs from the graph, so head counts are no longer a coverage axis and
the only configuration axis left for the bundles to reach is the head size.

The additive-bias kernels are a second axis: one per (dtype, head size, causal). The
fp32 attn_mask sweep is the only bundle that binds a mask, so its claimed cases have to
reach exactly those classes.

Nothing at run time enforces either property: a head size added to the catalog simply has
no end-to-end bundle, and the knob suite's own catalog check runs only on gfx950 hardware.
A claimed case whose head size the catalog lacks is the opposite drift, and surfaces only
as a broken support claim on a gfx950 runner. This compares the two host-side, from the
shipped descriptor and the sweep JSON, so every runner that builds the packaging tests
sees both. Only cases support.json claims for the engine on gfx950 count: the sweeps are
shared, and another engine's cases are not this catalog's to cover.
"""

import json

import pytest

from bundle_coverage import (
    REPO,
    SWEEPS,
    catalog_path,
    claimed_cases,
    load_catalog,
)

pytestmark = pytest.mark.quick

ARCH = "gfx950"
CATALOG = catalog_path("gfx950_attention_dense", "gfx950_attention_dense.kdp.json")
ENGINE = "hipkernel:Gfx950AttentionDense"

# Metadata fields the collapse removed. One kernel now serves every head configuration, so
# a catalog carrying either has gone back to packing one entry per configuration, and this
# file's head-size rule is too weak to catch that on its own.
HEAD_COUNT_FIELDS = ("num_query_heads", "num_kv_heads")

# The hand-authored sweep that binds an fp32 attn_mask, and how its graphs name the
# data types the catalog calls BF16 and FP16.
MASK_SWEEP = (
    REPO
    / "dnn-providers/integration-tests/integration-test-bundles/quick/SdpaFwd/BshdAttnMask"
)
CATALOG_DTYPE = {"bfloat16": "BF16", "half": "FP16"}


def catalog_head_sizes(kdp):
    """Head sizes the descriptor packs, from the metadata the matcher compares."""
    return {kernel["metadata"]["head_size"] for kernel in kdp["kernelDescriptors"]}


def sweep_head_sizes(sweep_dir):
    """Head size of every claimed case, from its Q dims ([B, H, S, D])."""
    return {q[3] for _, q, _ in claimed_cases(sweep_dir, ENGINE, ARCH)}


def catalog_bias_classes(kdp):
    """(dtype, head size, causal) of every additive-bias kernel the descriptor packs."""
    return {
        (
            kernel["metadata"]["dtype"],
            kernel["metadata"]["head_size"],
            bool(kernel["metadata"]["causal"]),
        )
        for kernel in kdp["kernelDescriptors"]
        if kernel["metadata"]["use_additive_bias"]
    }


def mask_sweep_classes():
    """(dtype, head size, causal) of every mask case support.json claims for the engine."""
    sweep = json.loads((MASK_SWEEP / "sweep.json").read_text(encoding="utf-8"))
    io_type = {case["id"]: case["values"]["io_data_type"] for case in sweep["cases"]}
    causal = {
        case["id"]: case["values"]["attributes"]["attributes__right_bound"] == 0
        for case in sweep["cases"]
    }
    return {
        (CATALOG_DTYPE[io_type[case["id"]]], q[3], causal[case["id"]])
        for case, q, _ in claimed_cases(MASK_SWEEP, ENGINE, ARCH)
    }


def test_the_catalog_keys_on_head_size_not_head_counts():
    kdp = load_catalog(CATALOG, ARCH)
    kernels = kdp["kernelDescriptors"]
    # An unreadable or emptied catalog would otherwise pass as "nothing carries them".
    assert kernels, f"no kernels read from {CATALOG}"
    carriers = {
        field: sum(1 for kernel in kernels if field in kernel["metadata"])
        for field in HEAD_COUNT_FIELDS
    }
    assert not any(carriers.values()), (
        "the catalog's metadata carries head counts, so it is back to one entry per head "
        f"configuration: {carriers}"
    )


def test_the_sweeps_reach_exactly_the_catalogs_head_sizes():
    catalog = catalog_head_sizes(load_catalog(CATALOG, ARCH))
    # An unreadable or emptied catalog would otherwise pass as "nothing missing".
    assert catalog, f"no kernels read from {CATALOG}"
    swept = set().union(*(sweep_head_sizes(d) for d in SWEEPS))
    unreached, unknown = catalog - swept, swept - catalog
    assert not unreached, f"catalog head sizes with no bundle case: {sorted(unreached)}"
    assert (
        not unknown
    ), f"bundle cases on head sizes the catalog lacks: {sorted(unknown)}"


def test_the_mask_sweep_binds_an_attn_mask():
    template = json.loads(
        (MASK_SWEEP / "graph.template.json").read_text(encoding="utf-8")
    )
    assert template["nodes"][0]["inputs"]["attn_mask_tensor_uid"] is not None


def test_the_mask_sweep_reaches_exactly_the_catalogs_bias_kernels():
    catalog = catalog_bias_classes(load_catalog(CATALOG, ARCH))
    # An unreadable or bias-free catalog would otherwise pass as "nothing missing".
    assert catalog, f"no additive-bias kernels read from {CATALOG}"
    swept = mask_sweep_classes()
    unreached, unknown = catalog - swept, swept - catalog
    assert not unreached, (
        f"additive-bias kernels (dtype, head size, causal) with no claimed mask case: "
        f"{sorted(unreached)}"
    )
    assert (
        not unknown
    ), f"claimed mask cases on classes the catalog lacks: {sorted(unknown)}"

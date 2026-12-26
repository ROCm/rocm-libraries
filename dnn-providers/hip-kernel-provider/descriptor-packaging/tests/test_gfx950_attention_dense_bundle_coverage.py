"""The gfx950 dense attention bundle cases and the shipped catalog name the same head
sizes, and the catalog keys on head size rather than on head counts.

The shared SdpaFwd sweeps vary one axis at a time off a baseline cell. Before the catalog
collapse each (head size, Hq, Hkv) was its own entry, so the cases had to reach every one
of them. One kernel now serves every head configuration, because the kernel reads both
head counts as kernargs from the graph, so head counts are no longer a coverage axis and
the only configuration axis left for the bundles to reach is the head size.

The additive-bias kernels are a second axis: one per (dtype, head size, causal). The
fp32 attn_mask sweep is the only masked sweep this engine claims, and the one this test
reads, so its claimed cases have to reach exactly those classes. Each claimed case also
has to bind a mask the engine serves: an fp32 tensor over the right-aligned score
dims, unit stride along Skv, with causality written as right_bound 0.

Nothing at run time enforces these properties: a head size or bias class added to the
catalog simply has no end-to-end bundle, and the knob suite's own catalog check runs only
on gfx950 hardware. A claimed case whose head size or bias class the catalog lacks, or
whose mask the engine would decline, is the opposite drift, and surfaces only as a broken
support claim on a gfx950 runner. This compares them host-side, from the shipped
descriptor and the sweep JSON, so every runner that builds the packaging tests sees all
three. Only cases support.json claims for the engine on gfx950 count: the sweeps are
shared, and another engine's cases are not this catalog's to cover.
"""

import json

import pytest

from bundle_coverage import (
    KMD_DTYPE,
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

# The hand-authored sweep that binds an fp32 attn_mask.
MASK_SWEEP = (
    REPO
    / "dnn-providers/integration-tests/integration-test-bundles/quick/SdpaFwd/BshdAttnMask"
)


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
        if kernel["metadata"].get("use_additive_bias", 0)
    }


def mask_class(case, mask_uid, q, k):
    """(dtype, head size, causal) of one claimed mask case, after checking its mask.

    The engine declines a case whose bias is not an fp32 tensor with unit stride along
    Skv, or whose dims do not broadcast to the scores [B, Hq, Sq, Skv]. The bias kernels
    only see it then, so a claim on a case that breaks any of these would show up only
    as CLAIM_BROKEN on a gfx950 runner.
    """
    where = f"{MASK_SWEEP.name}: claimed case {case['id']}"
    tensors = {tensor["uid"]: tensor for tensor in case["values"]["tensors"]}
    assert mask_uid in tensors, f"{where} has no attn_mask tensor (uid {mask_uid})"
    mask = tensors[mask_uid]
    assert (
        mask["data_type"] == "float"
    ), f"{where}: attn_mask is {mask['data_type']}, the engine serves only float"
    scores = [q[0], q[1], q[2], k[2]]
    assert len(mask["dims"]) == 4 and all(
        m in (1, s) for m, s in zip(mask["dims"], scores)
    ), f"{where}: attn_mask dims {mask['dims']} do not broadcast to {scores}"
    assert mask["dims"][3] == k[2], f"{where}: attn_mask is not full along Skv"
    assert mask["strides"][3] == 1, f"{where}: attn_mask has no unit stride along Skv"
    attributes = case["values"]["attributes"]
    # The engine also folds in these deprecated flags, which the causal reading below
    # does not, so a case written in that form would be misclassified.
    assert not (
        attributes["attributes__causal_mask"]
        or attributes["attributes__causal_mask_bottom_right"]
    ), f"{where} sets a deprecated causal flag; use right_bound"
    causal = attributes["attributes__right_bound"] == 0
    return KMD_DTYPE[case["values"]["io_data_type"]], q[3], causal


def mask_sweep_classes():
    """(dtype, head size, causal) of every mask case support.json claims for the engine."""
    template = json.loads(
        (MASK_SWEEP / "graph.template.json").read_text(encoding="utf-8")
    )
    mask_uid = template["nodes"][0]["inputs"]["attn_mask_tensor_uid"]
    assert mask_uid is not None, f"{MASK_SWEEP.name} template binds no attn_mask"
    return {
        mask_class(case, mask_uid, q, k)
        for case, q, k in claimed_cases(MASK_SWEEP, ENGINE, ARCH)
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

# fwd_prefill_flydsl: FlyDSL's CDNA generic attention forward (prefill)

`flydsl_sdpa_cdna` is a jitkc implementation of FlyDSL's generic MFMA attention forward for CDNA (gfx90a,
gfx942, gfx950): one workgroup per (batch, query tile, query head), K and V staged in LDS per 64-key tile, an online
softmax in exp2, and FlyDSL's features (bias, attention sink, Philox dropout, causal and sliding-window masks,
per-batch and packed sequence lengths, GQA/MQA, MLA, LSE). The kernel file's header describes the algorithm and the
paths each target takes.

It is a drop-in for FlyDSL's prebuilt objects: the same kernel symbol (`flash_attn_generic_kernel_0`), the same
70-argument, 932-byte kernel-argument list, the same launch geometry and the same metadata fields, plus jitkc's own
tuning knobs as metadata fields (so each catalog variant has a metadata tuple of its own). The hip kernel provider's
FlyDSL CDNA engine (`hipkernel:flydsl_sdpa_cdna`) can therefore launch it unchanged, and does so as the separately
selectable engine `jitkc:flydsl_sdpa_cdna`, compiled at plan build
([hipDNN integration](../../../docs/hipdnn-integration.md)).

## Origin

Derived from FlyDSL `kernels/attention/flash_attn_generic.py` at `89ad52fbbb9e252396829a8a44b12e18b7acd970`.

| | |
|---|---|
| Upstream kernel | FlyDSL `kernels/attention/flash_attn_generic.py`, with the helpers it uses from `flash_attn_utils.py` |
| Upstream commit | ROCm/FlyDSL `89ad52fbbb9e252396829a8a44b12e18b7acd970` (v0.3.4.1+19) |
| Ported from | the hip kernel provider's vendored copy, `flydsl/kernels_src/kernels/attention_cdna/`, including its numbered modifications (listed in that directory's `README.md`; the kernel file cites them as "mod N") |
| Instance set | FlyDSL's own: `flydsl/generators/_instances.py`, `sdpa_cdna_instances(arch)` |

## Files

| File | What it is |
|---|---|
| `flydsl_sdpa_cdna.jitkcd.json` | The descriptor: FlyDSL's argument list, knobs, constraints, applicability, launch, the hipDNN engine, and the operation it computes (`sdpa_fwd`) with every argument bound to it as the hip kernel provider's engine packs a dense problem. Written by `gen_descriptor.py`; edit the generator, not the file |
| `flydsl_sdpa_cdna.jitkc` | The kernel |
| `flydsl_sdpa_cdna.catalog.json` | The variants per target: one entry per FlyDSL object (its name, priority and knob vector). Written by `gen_catalog.py` |
| `flydsl_sdpa_cdna.golden.json` | Recorded codegen statistics (`tools/golden.py`) |
| `gen_descriptor.py` | Writes the descriptor: `python3 gen_descriptor.py` |
| `gen_catalog.py` | Writes the catalog from FlyDSL's instance lists: `python3 gen_catalog.py --flydsl <hip-kernel-provider>/flydsl`; `--check` reports drift |

The GPU test is `../tests/test_flydsl_sdpa_cdna.cpp`, run by hand on a CDNA device with FlyDSL instance specs: it checks
the argument layout against FlyDSL's, compares O and LSE bit for bit with FlyDSL's prebuilt object when one is given,
and checks both against a double-precision CPU reference. Without a GPU, `../tests/check_flydsl_sdpa_cdna_binding.py`
packs the kernel arguments for real-model attention shapes from the descriptor's operation binding alone
(`jitkc-tools run --dry-run`) and compares them byte for byte with what the engine passes for the same graphs.

---
name: jitkc-lds-banks
description: Predict LDS bank conflicts for an access pattern on any jitkc target, pick a conflict-free LDS layout (std.lds swizzle = "auto"), and extend or verify a target's LDS model with the lds_banks probe. Use for "will this LDS access conflict", "which pad or XOR swizzle", "why are there bank-conflict cycles", or adding a target's LDS model.
---

# LDS bank conflicts in jitkc

Derived from rocKE's `lds-bank-conflict-expert` skill (platform/dsl_docs/optimization/utilities/skills/) and its
models (platform/python/rocke/analysis/lds/), both under `dnn-providers/hip-kernel-provider/rocke/` in the public
ROCm/rocm-libraries repository. `B` = jitkc root.

## The model: one source

The LDS block of `B/std/target.lua` ("LDS bank-conflict models") has one row per processor and one entry per
access class (`read_b32` .. `write_b128`, `read2_b32` / `write2_b32`, `read2_b64` / `write2_b64` (RDNA:
`ds_load_2addr_b64` / `ds_store_2addr_b64`), `read2st64_b32` / `write2st64_b32`, on CDNA also `read2st64_b64` /
`write2st64_b64`, the sub-dword `read_b8` / `read_b16` / `write_b8` / `write_b16`, and gfx950's `read_tr16_b64` /
`read_tr8_b64` / `read_tr4_b64` / `read_tr6_b96`): the lane masks that split a wave into phases, the conflict period
in bytes, the passes, and a floor (the fewest cycles an instruction takes: CDNA stores have one, so their conflicts
below it are free). Each entry carries its evidence label. An entry marked `pending = true` is an assumed rule listed
for the probe and not measured yet (always UNVERIFIED); `std.lds` forms no pair or split access from it, and
`check_lds_emitted.py --report` prints the label of any UNVERIFIED entry it prices with. Both
`tools/jitkc_lds.py` and `std.lds` read that block; do not restate a period or phase rule anywhere else.

- **VERIFIED(probe ...)**: measured with `gpu/probes/lds_banks/`; the recorded times are in
  `tools/jitkc_lds_data.json` and `jitkc_lds.py --self-test` checks that the entry explains every one.
- **SOURCED(...)**: from a named source (rocKE's profiles, a KB counter measurement).
- **UNVERIFIED(...)**: assumed, usually a family-mate's rules (named). `jitkc_lds.py` refuses to price it unless
  `--allow-unverified`; `std.lds` uses it (a layout choice changes speed, never results).

## Workflow

1. **Price an access** (no GPU): `python3 B/kb/tools/jitkc_lds.py --arch gfx950 --cls read_b128 --lane-addr "lane * 144"`.
   Give one instruction's per-lane byte addresses (`--addrs` takes a JSON list, `null` for an inactive lane). The
   result: cycles, the conflict-free cycles of the class, the deepest bank, the model entry and its label.
2. **Pick a layout in a kernel**: describe the accesses and let the model choose
   (`kb/language/modules.md`, std.lds header):
   `lds.layout{rows, cols, elem, swizzle = "auto", accesses = {lds.frag_access(W), lds.copy_access{...}}}`.
   `L.derived` reports the choice, its predicted cycles against the plain layout's and the weakest label used.
   On CDNA, LLVM joins two 8-byte accesses from one base into `ds_read2_b64` / `ds_read2st64_b64` / `ds_write2_b64`;
   `lds.layout_prices` prices those pairs (each offset one pass of the pair class) and `frag_access` lists two K steps
   for 8-byte runs so `derive` sees them. A pair conflicts on its own rule: on gfx950 a `ds_read2_b64` follows the
   128-byte rule although a single `ds_read_b64` has a 256-byte period.
   To confirm the priced accesses are the emitted ones, `tests/lds_emitted/check_lds_emitted.py --report DESC --target T`
   prices every `ds_*` instruction of a compiled kernel from its ISA (no GPU).
   Check the result on the GPU like any layout change (`playbooks/optimization-loop.md`); on CDNA,
   `SQ_LDS_BANK_CONFLICT` per MFMA (`gpu/cdna-profiling.md`).
3. **Compare targets**: run the same addresses with each `--arch`; a shared result does not make one target's row
   stand for another's.
4. **Add or verify a target** (on a machine with that GPU):
   - `jitkc_lds.py --probe-bundle DIR --jitkc BUILD/jitkc --targets gfxN` compiles the probe's code objects and
     writes its pattern files (CPU only);
   - on the GPU: build `gpu/probes/lds_banks/host.cpp` against the node's ROCm and run
     `host DIR/co DIR/patterns out.jsonl` (about 1-3 minutes a target; `gpu/probes/README.md`);
   - to measure only some classes, add `--classes read2_b64,...` to `--probe-bundle`; `--ingest` then adds those
     classes to the target's data (each with its own date) and keeps the rest;
   - `jitkc_lds.py --ingest out.jsonl --write` records the medians in `tools/jitkc_lds_data.json` (no machine names);
   - `jitkc_lds.py --fit gfxN` searches the phase masks, period and passes that explain the data and prints the
     current row's fit beside the best;
   - write the row in `std/target.lua`, label it `VERIFIED(probe lds_probe: kb/tools/jitkc_lds_data.json)`, and run
     `jitkc_lds.py --std-golden` and `--self-test`. A row that fails its data stays SOURCED or UNVERIFIED, with the
     misfit recorded in the target's KB page.

## Boundaries

- A prediction is a model's cost for one instruction of one wave. It is not a measured time and says nothing about
  how waves overlap.
- Predicted LDS-cycle savings become wall time only where LDS is the limiter. Conv kernels whose loop LDS cycles the
  model cut by 45-48% ran 1-3% faster, and a 16-bit GEMM tile whose model cut came from replacing `ds_write_b128`
  stores with `ds_write2_b64` (8-byte row padding) ran 0.92-0.98x on compute-bound gfx942 layers, although the probe
  times both stores the same at those pitches, alone and between MFMAs (below). Profile first
  (`gpu/cdna-profiling.md`: LDS busy, `SQ_LDS_BANK_CONFLICT`, MFMA utilisation) and expect a gain only where LDS is
  on the critical path.
- CDNA (gfx90a, gfx942, gfx950): a `ds_write2_b64` costs what the `ds_write_b128` it replaces costs at the 16-byte
  copy-store pitches of 16-bit tiles (rows 40 / 48 / 72 / 80 / 136 / 144 bytes, probe patterns `copy16_p*`): 13
  cycles clean, 16 at a 2-way conflict, within 3% of the model on every pattern, and the same ratio when every store
  is followed by an MFMA. `SQ_LDS_BANK_CONFLICT` per instruction is 8 at a 2-way conflict and 0 clean for both forms,
  as the model's per-half rule says.
- Same-dword reads are one access (broadcast); write patterns with two lanes on one dword are not modelled, except
  sub-dword writes to different bytes of one dword, which share it (measured). On gfx1200 / gfx1201 a 2- or 4-way
  conflict of a sub-dword write costs about 1.5x / 2x the conflict-free write rather than 2x / 4x (8-way and above
  linear): no phase / period rule fits, so those entries stay UNVERIFIED.
- The phase masks and period are the observed conflict rules, not a claim about the physical bank count.
- RDNA wave64 is outside jitkc's targets (jitkc compiles RDNA kernels wave32); no row models it.

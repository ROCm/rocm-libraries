---
name: jitkc-lds-banks
description: Predict LDS bank conflicts for an access pattern on any jitkc target, pick a conflict-free LDS layout (std.lds swizzle = "auto"), and extend or verify a target's LDS model with the lds_banks probe. Use for "will this LDS access conflict", "which pad or XOR swizzle", "why are there bank-conflict cycles", or adding a target's LDS model.
---

# LDS bank conflicts in jitkc

Derived from rocKE's `lds-bank-conflict-expert` skill (platform/dsl_docs/optimization/utilities/skills/) and its
models (platform/python/rocke/analysis/lds/). `B` = jitkc root.

## The model: one source

The LDS block of `B/std/target.lua` ("LDS bank-conflict models") has one row per processor and one entry per
access class (`read_b32` .. `write_b128`, `read2_b32` / `write2_b32`, on CDNA also `read2_b64` / `read2st64_b64` /
`write2_b64`, and gfx950's `read_tr16_b64` / `read_tr8_b64` / `read_tr4_b64` / `read_tr6_b96`): the lane masks that split a
wave into phases, the conflict period in bytes, the passes, and a floor (the fewest cycles an instruction takes: CDNA
stores have one, so their conflicts below it are free). Each entry carries its evidence label. Entries marked
`pending = true` are assumed rules listed for the probe, not measured yet, always UNVERIFIED: `read2st64_b32` /
`write2st64_b32` (every target), `write2st64_b64` (CDNA), `read2_b64` / `write2_b64` on RDNA (`ds_load_2addr_b64` /
`ds_store_2addr_b64`) and the sub-dword `read_b8` / `read_b16` / `write_b8` / `write_b16`. `std.lds` forms no pair or
split access from a pending entry; `check_lds_emitted.py --report` prices with it and prints its label. Both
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
- Same-dword reads are one access (broadcast); write patterns with two lanes on one dword are not modelled, except
  sub-dword writes to different bytes of one dword (the pending `write_b8` / `write_b16` entries price the dword once;
  the probe's sub-dword patterns measure it).
- The phase masks and period are the observed conflict rules, not a claim about the physical bank count.
- RDNA wave64 is outside jitkc's targets (jitkc compiles RDNA kernels wave32); no row models it.

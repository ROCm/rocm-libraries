# attention_dropout_dump

The dropout dump of rocKE's attention engines, `hipkernel:AttentionDropoutDump`: one kernel that writes a Philox
dropout's keep mask to a graph's `rng_dump` tensor (FLOAT `[B, Hq, Sq, Skv]`, packed, 1 kept and 0 dropped). hipDNN
checks every element of the dump, also those the attention kernels never visit (skipped causal or window tiles, rows
and keys past ragged lengths), so the whole plane is drawn by a kernel of its own with the attention kernels' Philox
helpers (SdpaSemanticsRegister SEM-015). Built by rocKE (`kernels/common/attention_dropout_dump.py`, builder
`build_attention_dropout_dump`, spec `block_threads`).

## Coverage

- Architectures: gfx942 and gfx950, one kernel entry built per arch shard with that arch's Philox instruction forms
  (the mask bits are the same on both).
- The engine serves no graph: its native symbols (`packs/AttentionDropoutDumpNative.cpp`) decline every graph. The
  dense and unified 2D attention engines (`hipkernel:Gfx9{42,50}AttentionDense`, `hipkernel:Gfx9{42,50}AttentionUnified2D`)
  admit an `rng_dump` beside a Philox dropout, find this pack from their own kernel's directory and launch it on the
  same stream after the attention kernel (`packs/AttentionDropoutDump.hpp`). A candidate in a shard without this pack
  is not matched to a graph with an `rng_dump`.
- Launch: one workgroup of `block_threads` (KMD, 256) per row `(b * Hq + h) * Sq + i`.
- A graph that writes a dump is saved without its plan (no plan-serialization note in its engine details,
  `core/ApplicabilityManager.hpp`): a saved plan restores one launch.

## Files

| File | In | Notes |
|---|---|---|
| `attention_dropout_dump.kdp.json` | git | 1 KB, the one kernel entry (gfx942, gfx950) |
| `attention_dropout_dump.{kmd,ued,udd,uhd}.json`, `kernel_dtype_matches_graph.umd.json` | git | generated |

## Notes

- Generated from `projects/hipdnn/tools/IngestorGenerator/configs/attention_dropout_dump.yaml` (no engine manifest).
  The C++ native and the census suite `TestAttentionDropoutDumpPacks.cpp` came from the same run; the native's
  symbols were then written by hand.

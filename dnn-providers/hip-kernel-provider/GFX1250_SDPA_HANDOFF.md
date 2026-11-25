# gfx1250 SDPA remote handoff

## Start here

Continue on **remote GPU3 only** (`ctheliosr-rck-g02-e15-03.rck.dcgpu`). The local reservation ended; no local GPU work. Confirm the remote reservation and `gpu-guard status 3` before launching. Do not kill someone else's job or overlap benchmarks. Keep outputs under `$HOME`, not `/tmp`. The remote `~/rocm-libraries` checkout has unrelated CK/MIOpen changes; use the separate `~/gfx1250-sdpa-handoff` worktree.

Branch: `users/sgundabo/gfx1250-flydsl-sdpa-fwd`. This is hipDNN provider work, not MIOpen. The original goal was to import an existing gfx1250-capable kernel and match feature coverage; the local AOTriton gfx1250 forward baseline was Triton, and AITER supplied dedicated FlyDSL prefill sources. Both FWD and BWD are now in scope. The branch contains FlyDSL prefill/decode, AOTriton-derived fallback/direct-tail/decode, and native algorithm paths. Read `README.md`, `flydsl/REGEN.md`, and the corresponding `.SOURCE.md` files before changing generators or rebuilding. A candidate run does not establish production dispatch or feature parity.

## Remote artifacts and recovery

| Remote path (relative to `$HOME`) | Contents |
| --- | --- |
| `gpu3-cutover/gfx1250-sdpa-tuning` | Migrated scripts, full backward corpus/receipts, source-built catalogs, HSACOs, historical local checkpoints and new GPU3 receipts |
| `gpu3-cutover/aotriton/.git` | Pinned AOTriton `0.15b^{}` = `ebcd732348ed216d98e71a18c0ae341c7742a935`; bare object store for `git show` |
| `gpu3-cutover/gfx1250-sdpa-tuning/artifacts/backward-wide-verified` | Existing frozen remote BWD backend/provider prefix (via symlink) |
| `gpu3-cutover/gfx1250-sdpa-tuning/env` | Existing remote runtime (via symlink); Python 3.12 and `parity-msgpack-cp312` are usable for execution |
| `gpu3-cutover/descriptor-recovery` | Snapshot of provider descriptor tree, including locally generated payloads not in Git |
| `stock-corpus/provider-two-node-sweep/remote/fwd-gpu3-fresh-20261125T180826Z` | Actual remote FWD run manifest and all raw receipts, including decode retry |

No DVC push is needed to resume **on this remote host**. For a source rebuild in the handoff worktree, fill missing descriptor payloads without overwriting checked-in metadata:

```bash
cd ~/gfx1250-sdpa-handoff
rsync -a --ignore-existing ~/gpu3-cutover/descriptor-recovery/ \
  dnn-providers/hip-kernel-provider/src/engines/kernel_ingestor_engine/descriptors/
```

Check manifests, ELF ABI, object hashes, and generator input digests before using regenerated packages. A frozen prefix is not proof that the handoff commit builds from scratch. Remote disk is not a durable publication mechanism: DVC or another approved distribution route is still needed if CI or a different host must fetch newly shipped objects. Do not push experimental payloads as release artifacts.

## Resume backward qualification

The migrated GPU3 smoke graph `4f50ad43b5a97791` passed at 1.063× pinned stock. A remote seed-2 campaign was launched, padded first and dense second. Check for a live owned campaign before resuming; existing per-graph `seed2.json` receipts are reused. If interrupted with a partial receipt, inspect it and preserve it under a different filename before an intentional retry. Do not assume moving a checkpoint gives a new measurement or combine GPU0 and GPU3 seeds to claim same-device repeatability.

```bash
r=$HOME/gpu3-cutover/gfx1250-sdpa-tuning
source "$r/environment.sh"
p=$r/artifacts/backward-wide-verified
export ROCR_VISIBLE_DEVICES=3
export PYTHONPATH="$HOME/dnn-benchmarking/src:$SDPA_TUNE_ENV/parity-msgpack-cp312:$PYTHONPATH"
export LD_LIBRARY_PATH="$p/lib:${LD_LIBRARY_PATH#*:}"
unset HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL LD_PRELOAD LD_AUDIT \
  HIPDNN_DESCRIPTOR_DIR HIPDNN_DESCRIPTOR_RUNTIME_DIR HIPDNN_DESCRIPTOR_PATH
"$SDPA_GPU_PYTHON" -B "$r/dense_parity_campaign.py" race --physical-gpu 3 --padded \
  --out "$r/results/padded-parity-campaign" --seed 2 --screened
"$SDPA_GPU_PYTHON" -B "$r/dense_parity_campaign.py" race --physical-gpu 3 \
  --out "$r/results/dense-parity-campaign" --seed 2 --screened
```

The driver guards each graph and stops on a timeout. `--screened` uses the transferred seed-0 results to prioritize cases; it does not cover losses. `backward_parity_ledger.py` reconciles the historical union and separates incumbent versus private results, but its two-seed criterion does not separate devices: use remote seeds 2 and 3 with the same catalog/arm and keep the historical ledger distinct. Stage only on CPU with device visibility empty; the compiler runs used Triton 3.9.0. Verify the compiler and packer paths remotely before compiling new objects; the transferred catalogs do not require recompilation for replay.

## Evidence and remaining work

- **FWD frozen provider**: 586/586 timed; 399 comparable vs pinned stock, 2.271× geomean and 1.698× median; 322 faster, 50 within the multiplicative 5% band, 27 slower. Same GPU/shard comparison: 198 matches, 2.243× fresh versus 2.244× prior. Exclusions: 67 stock unsupported, 120 identical `o_padded` mismatches; don't advertise the 120 as correctness passes. The Llama `0cb51c218fd06f23` setup timeout was recovered with a 360 s worker allowance (30.3 vs 130.6 µs). D512 `407af9a09234c15f` timed on provider only. Use `run.json` to identify the FWD build, rather than assuming it is this branch tip.
- **BWD first pass, local historical evidence**: 231/234 dense and 76/88 padded candidate graphs met parity; all 322 have private timings, not all have repeatable wins. `results/{dense,padded}-parity-campaign/seed0.json` lists misses. `results/backward-parity-checkpoint.csv` separates latest default dispatch from private evidence. Exact fixture IDs and archived results live under the migrated `results/stock-corpus/provider-two-node-sweep/backward`; never substitute another graph with the same nominal shape.
- **Finish BWD losses and repeatability**: review three dense and twelve padded seed-0 misses first, then weak and inconsistent winners. Padded misses concentrate in single-visible-query D59/D111 MHA, plus a few larger odd-pitch cases. Check `local_bwd_mha_decode.py` for scoped decode arms and `padded_backward_source_race.py` for 32-row prep/resource limits. Lower prep spill did not consistently recover parity across seeds. For long causal jobs inspect `dense_causal_backward.py`, `long_plain_backward.py`, and `bwd_br_split_dq.py`; do not retry rejected high-spill variants unchanged. Use GPU3-only pairs vs default stock, eager and graph replay correctness for all active gradients, padded-tail checks, pinned identities, and stable controls. Treat failures, unsupported cases, and noise around parity separately.
- **Promote and verify**: package only reproducible wins behind narrow runtime gates. Verify selected kernel IDs, workspace, descriptor/launch ABI, fallback behavior for rejected contracts, and numerical parity. Preserve incumbents. Reconcile every previously trailing graph on the resulting build; private code-object replay does not replace provider dispatch testing. Include unresolved BWD coverage and the FWD padded-tail contract in the regression plan. Rerun the exact 586-graph paired corpus and representative integration/conformance bundles after implementation confirmation; broader conformance is separate from the 586-graph benchmark. Do not declare exhaustive conformance or publication complete from this handoff.

# Full-chain paired m13 evidence

Run `python3 drivers/verify_artifacts.py` from this case-study directory to verify every current row in both PLSIN modes, source hashes, paired arithmetic, three-order coverage, per-kernel 2% drift, GPU activity gates, input rotation and artifact limits. The implementation is drivers/review1-full-20261215/verify.py and requires only the Python standard library.

Current primary medians and deltas come exclusively from drivers/review1-full-20261215/timing. Its manifest records exact launch grids, blocks, layout, workgroup arguments and source hashes. Every tuned-to-final row, default and FlyDSL appears in the same three paired processes on physical GPU2 of m13-29. Earlier timing sets under timing/ and alignment-20261215/ are archival and are not used by any primary row or delta.

The accepted generation specs, strict/determinism/stress, negative, head/tail guard and hazard evidence are retained because kernel bytes are unchanged. The current environment is the complete CI 49362767512 attempt2 prefix at /opt/rocm, hipBLASLt SHA2560bece06b809bab5905759a4ccf51a726ff2d204405dbc23e701a704a3bcbfcf0, clean AITER 78f41670, TheRock Torch 2.16 and FlyDSL 0.4.0. Older evidence records its own original runtime. Quantization and layout preparation are excluded from every timed call.

Current compact-scale reproduction and final evidence are documented in [fmtall-20261215/README.md](fmtall-20261215/README.md). Use its frozen complete configs and current timer for the new chain. The instructions below are preserved historical v20 workflows and hardware assignments are superseded.

# Retained develop measurement evidence

Run `python3 drivers/verify_artifacts.py` from this case-study directory to check source hashes, literal tag links, both PLSIN modes, row order, all numeric fields against the retained paired orders, and validation gates. This requires only the Python standard library and uses no GPU.

`specs/generation.json` contains the exact generator configurations and expected source hashes for every row/mode. `specs/measured-manifest.json` preserves the exact launch grids, blocks, layout, Stream-K/workgroup arguments and source hashes used in the measured set. Its /workspace paths and the paths in raw timing argv describe the original execution, while packaged source paths are resolved from results.json.

`timing/` retains the three accepted paired orders and their activity gates. `validation/` retains strict FP32,20x determinism,300 stress launches, wrong-scale negative and head/tail guards. `default/` retains the plain hipb_mm capture metadata and mapped library identity. `evidence/` retains static hazards, source-prefix identity and all-off baseline identity. The default disassembly is kernels/default.disasm, chain tuned configuration is kernels/tuned-plsin{1,0}.s and independent stock develop tuned controls are kernels/stock-tuned/.

The fixed runtime is develop9e4b647c6c8 CI49362767512 at /opt/rocm, hipBLASLt c9c5470d46daf47785598fd9576e5d57b52ba267e0aebfa8b86ad6f549412771, PyTorch2.16 ROCm10.3, AITER78f4167 and FlyDSL0.4.0. Measurements exclude quantization. Reproduction on GPUs requires a new GPU assignment and an equivalent pinned runtime; these artifacts do not launch GPU work.

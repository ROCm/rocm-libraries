# Native kernels

This directory is a kernel tree of native candidate kernels: kernels written for jitkc, grouped by operation
family. Which of them ship (the production set) is not decided yet. Kernels brought in from other projects (the
hip kernel provider's HIP kernels) are in `../ported/` until they move to their family here, with their origin
recorded beside them.

The tree is built against jitkc like any kernel tree outside this repository, through the jitkc CMake
package only, and would eventually move out to the libraries that ship its kernels.

| Family | Algorithms |
|---|---|
| `attention/` | `fwd_prefill_flydsl/` (derived from FlyDSL's CDNA generic prefill) |
| `conv/` | `direct/`, `grouped/`, `zring/` (more convolution kernels are ports, in `../ported/hipdnn/`) |
| `norm/` | `rmsnorm/` |

Each family has a `NOTES.md` (findings, techniques and the decision journal for every algorithm in the family) and
a `tests/` directory with its GPU tests. Each algorithm directory holds its kernels: a descriptor
(`<name>.jitkcd.json`) and a kernel file (`<name>.jitkc`), with the kernel's own catalog, test file (`<name>.test.json`),
recorded codegen statistics (`<name>.golden.json`) beside them. Each descriptor names the operation its kernel
computes (`op`), defined once in jitkc's operation library (`ops/`), which `jitkc-tools run` checks it against. A
kernel imports only the standard library and its own family's code.

## Building and testing

The jitkc build adds this tree when it builds its tests (`JITKC_BUILD_KERNEL_TREES`, on by default); its tests
carry the label `kernels`. To build it on its own against an installed jitkc:

```bash
cmake -S kernels -B build-kernels -G Ninja -DCMAKE_PREFIX_PATH=<jitkc install prefix>
ninja -C build-kernels
ctest --test-dir build-kernels -L nogpu
ctest --test-dir build-kernels -L '^gpu$'
```

The tests: each family's `tests/test_<name>.cpp` against a CPU reference, resource budgets and the codegen change
report (`golden.py`), cross-process determinism (`check_determinism.py`), a dry run of every kernel and `jitkc-tools run`
against the reference for one kernel per family (`run_cases.py`, `tests/run_cases.json`), the tree's layout and
notes (`check_kernel_tree.py`), and `flydsl_sdpa_cdna`'s operation binding against the packing of the hip kernel
provider's engine (`attention/tests/check_flydsl_sdpa_cdna_binding.py`). `tools/bench_vs_torch.py` times a convolution
kernel against PyTorch.

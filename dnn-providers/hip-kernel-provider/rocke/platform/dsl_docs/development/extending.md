# Extending The DSL

This page is a recipe book for the most common ways to extend `rocke`:

1. Adding a new IR operation.
2. Adding a new helper that emits a CK Tile-like pattern.
3. Adding a new instance builder (a new kernel).
4. Adding a new fusion pattern.
5. Adding a new MFMA atom or a new dtype.
6. Adding a new optimization lever to the autotuner.

Each recipe is a concrete checklist. Tests in `tests/test_rocke.py` are pinned to the IR / LLVM shape; the recipes describe what to add and what to assert.

## 1. Adding A New IR Operation

Layer order matters. A new op has seven touchpoints; do them in this order:

1. **Python IRBuilder + purity** — the builder method and, for a pure op, the `PURE_OP_NAMES` entry in `core/ir.py` (§1.1).
2. **C++ IRBuilder + opcode tables** — `rocke_b_<op>` in `cpp/core/ir/*.cpp`, the extern-C decl and the `rocke_opcode_t` enumerator in `cpp/include/rocke/ir.h`, plus the three parallel per-opcode tables: the name and purity tables in `cpp/core/ir/core_types.cpp` and the arity classifier in `cpp/core/verify.cpp` (§1.2).
3. **Python LLVM lowering** — the `_op_<name>` handler (and any intrinsic decl) in `core/lower_llvm.py` (§1.4).
4. **C++ LLVM lowering** — the mirrored handler, intrinsic decl in `cpp/core/lower_llvm/data.cpp`, and dispatch registration under `cpp/core/lower_llvm/` (§1.4).
5. **Optional HIP debug lowering** — `core/lower_hip.py` (§1.5).
6. **Serialization** — nothing to do; the serializer is generic and walks ops/attrs by shape, so a new op round-trips for free (it round-trips through the `rocke_opcode_names[]` string added in touchpoint 2).
7. **Tests + byte-identity** — `tests/test_rocke.py` plus the `tools/check_byte_identity.py` differential (§1.6).

Both IRBuilders (Python and C++) must be able to author the op, and both LLVM lowerers must emit byte-identical IR, or the differential byte-identity check fails.

### 1.1 Builder method in `core/ir.py`

Add an `IRBuilder` method. Decide:

- result type(s);
- operand SSA value(s) and any compile-time attrs;
- whether the op is pure or side-effecting.

For a new pure scalar op:

```python
def my_op(self, a: Value) -> Value:
    return self._op(
        "math.my_op",
        [a],
        [a.type],
        result_name_hint="my",
    ).result
```

**Purity is an allowlist, not an inference.** `Op.is_pure` honors an explicit `attrs["pure"]` if present, otherwise falls back to `is_pure_op_name(name)` — membership in the `PURE_OP_NAMES` set near the bottom of `core/ir.py`. A name absent from the set is treated as side-effecting. So:

- **Pure op** (most math/arith): add its dotted name to `PURE_OP_NAMES`, or it will be conservatively treated as side-effecting (blocking DCE / reordering). This is a required touchpoint for pure ops, and it has a C++ mirror (`rocke_opcode_pure[]`, §1.2).
- **Side-effecting op** (e.g. a new memory op): add nothing — absence from the set already means side-effecting. Set `attrs["pure"] = False` only if you want it explicit at the call site.

### 1.2 C++ IRBuilder method in `cpp/core/ir/`

The C++ engine has its own IRBuilder, and it must author the same op or the byte-identity differential (§1.4) has nothing to compare against. Add an extern-C `rocke_b_<op>` function that mirrors the Python builder method from §1.1 and delegates to the generic op constructor.

- **Implementation** goes in the matching bucket file under `cpp/core/ir/`: `ir_arith.cpp` for arith/math, `ir_mem.cpp` for memory ops, `ir_tile.cpp` for tile ops, and so on.
- **Declaration** goes in `cpp/include/rocke/ir.h`, next to the peer op decls.

Most scalar ops reduce to the `rocke_i_unop` / `rocke_i_binop` shorthands, which wrap the generic constructor:

```cpp
// cpp/core/ir/ir_arith.cpp
rocke_value_t* rocke_b_my_op(rocke_ir_builder_t* b, rocke_value_t* a)
{
    return rocke_i_unop(b, ROCKE_OP_MATH_MY_OP, a, "my");
}
```

```c
/* cpp/include/rocke/ir.h */
rocke_value_t* rocke_b_my_op(rocke_ir_builder_t* b, rocke_value_t* a);
```

For ops with no unop/binop shorthand (extra operands, attrs, or multiple results), call the generic `rocke_b_op` directly — it is the C++ mirror of Python's `IRBuilder._op` and creates the result Values, builds the Op, and emits it. Add the opcode to the `rocke_opcode_t` enum in `cpp/include/rocke/ir.h` if it does not already exist. Guard against a failed/NULL builder with `rocke_i_live(b)` exactly as the surrounding methods do.

**Three parallel per-opcode tables must be kept in enumerator order.** The C++ engine indexes several arrays directly by the `rocke_opcode_t` value, so a new enumerator has to be inserted at the *same relative position* in each table — a position mismatch silently returns a neighbor's entry rather than erroring:

- `cpp/core/ir/core_types.cpp` — `rocke_opcode_names[]`: the dotted op-name string. It **must** be byte-identical to the Python `op.name`; the serializer round-trips through `rocke_opcode_name()` (this is what makes serialization "free" — touchpoint 6).
- `cpp/core/ir/core_types.cpp` — `rocke_opcode_pure[]`: the C++ mirror of Python's `PURE_OP_NAMES` (`true` for a pure op). Consumed by `rocke_opcode_is_pure()`.
- `cpp/core/verify.cpp` — the arity classifier. Add the enumerator to the matching `case` list (e.g. the unary group for a one-operand op) or the verifier rejects the op.

These three tables plus the enum are why touchpoint 2 is more than "one builder method": all four are indexed by the same enumerator and drift silently if any is missed. The byte-identity differential (§1.4) catches most drift, but only for ops actually exercised by a parity family.

### 1.3 Optional textual printer in `core/ir_print.py`

If you want a clean MLIR-style print, add an entry to the op-name dispatcher. Not required for compilation; only for inspection.

### 1.4 LLVM lowering in `core/lower_llvm.py` (and its C++ mirror)

Two things to add:

1. Add the intrinsic declaration to `_INTRINSIC_DECLS` (or use an existing one):

   ```python
   _INTRINSIC_DECLS["my.op"] = (
       "declare <ret_type> @llvm.amdgcn.my.op(<arg_types>)"
   )
   ```

   If the LLVM 21+ toolchain takes a different signature for the same intrinsic, add a matching entry to `_INTRINSIC_DECLS_LLVM22_OVERRIDES` and branch on `self._flavor` inside the `_op_*` handler. `_op_tile_buffer_rsrc` and `_lower_mfma_fp8_bf8` are worked examples. Newer declaration ABI generations inherit older generations' overrides (`_decls_for_flavor` resolves the chain in `_LlvmDeclarationAbi` order), so an entry goes only in the table of the generation where the signature changed; mirror it in the C++ array of the same generation (`cpp/core/lower_llvm/data.cpp`).

2. Add an `_op_<dotted_name>` handler in `_Lowerer`. For `math.my_op`:

   ```python
   def _op_math_my_op(self, op: Op) -> None:
       self._need("my.op")
       (a,) = op.operands
       self._current().emit(
           f"  {op.result.name} = call <ret_type> @llvm.amdgcn.my.op("
           f"<arg_type> {self._operand(a)})"
       )
   ```

The dispatch picks `_op_<op.name.replace(".", "_")>`. Missing handlers raise `NotImplementedError`.

There are two peer lowering engines: the native Python lowerer in `core/lower_llvm.py` and a C++ engine under `cpp/` (which mirrors this tree, e.g. `cpp/core/lower_llvm/`). They are required to emit byte-identical LLVM-IR, and the C++ engine is the default backend (`ROCKE_BACKEND=cpp`; it auto-falls back to the Python lowerer if its extension is not built). A new op/intrinsic must be added to **both** engines, or the differential byte-identity check (`ROCKE_BACKEND=both`, and the harness under `tests/instances/differential/`) will fail. Add the Python handler here, mirror it in the C++ engine, and confirm with `tools/check_byte_identity.py`.

### 1.5 Optional HIP debug lowering in `core/lower_hip.py`

Add a matching handler. Use `__builtin_amdgcn_*` if available; otherwise emit a shim in the `HIP_PROLOGUE` (`include_prologue=True`).

### 1.6 Tests

Add at least:

- A `TestCoreIR` test that builds a tiny kernel using the new op and asserts the LLVM text contains the expected intrinsic call.
- If the op is exposed through a helper, a `TestHelpers` test.

Example minimal test:

```python
def test_my_op_lowers_to_llvm(self):
    b = IRBuilder("my_op_smoke")
    b.param("A", PtrType(F32, "global"))
    v = b.const_f32(1.0)
    _ = b.my_op(v)
    ll = lower_kernel_to_llvm(b.kernel, arch="gfx950")
    self.assertIn("@llvm.amdgcn.my.op", ll)
```

Then run `tools/check_byte_identity.py` (or the `tests/instances/differential/` harness with `ROCKE_BACKEND=both`) to confirm the Python and C++ engines emit byte-identical IR for a kernel exercising the new op. Serialization needs no test of its own — it is generic (see touchpoint 6).

## 2. Adding A New Helper

Helpers live in `helpers/`. The bar is: at least two instance builders would otherwise reimplement the same pattern. Below that bar, prefer to inline.

Template:

```python
# helpers/my_helper.py
from dataclasses import dataclass
from ..core.ir import IRBuilder, Value
from .geometry import WarpGrid

@dataclass(frozen=True)
class MyHelper:
    block_size: int
    # ... other compile-time config ...

    @classmethod
    def from_grid(cls, *, grid: WarpGrid) -> "MyHelper":
        return cls(block_size=grid.block_size)

    def emit_thing(self, b: IRBuilder, *, tid: Value) -> Value:
        # ... IR emission ...
        return result
```

Register in `helpers/__init__.py`:

```python
from .my_helper import MyHelper
__all__.append("MyHelper")
```

Re-export at the top of `rocke/__init__.py` if it's part of the canonical public surface.

Add tests in `TestHelpers` that build a tiny kernel using the helper, lower it, and assert the IR shape.

## 3. Adding A New Instance Builder

This is the most common extension. The recipe is exactly what every shipped instance does.

### 3.1 Files

```text
instances/my_op.py
python/rocke/examples/<NN>_my_op/gen.py          # optional, if you want CK-Tile parity tests
python/rocke/examples/<NN>_my_op/expected.json   # optional, for test_rocke_examples.py gate
```

### 3.2 Spec dataclass

```python
@dataclass(frozen=True)
class MyOpSpec:
    # problem fields
    n_per_block: int
    # configuration fields
    block_size: int = 256
    vec: int = 8
    dtype: str = "f16"
    name: str = "my_op"

    def kernel_name(self) -> str:
        from ..helpers.spec import kernel_name_join
        return kernel_name_join(self.name, self.dtype,
                                f"N{self.n_per_block}",
                                f"b{self.block_size}",
                                f"v{self.vec}")
```

### 3.3 `is_valid_spec`

```python
def is_valid_spec(spec: MyOpSpec) -> Tuple[bool, str]:
    from ..helpers.spec import IOSpecRule, validate_io
    return validate_io(IOSpecRule(
        dtype=spec.dtype,
        block_size=spec.block_size,
        vec=spec.vec,
        n_per_block=spec.n_per_block,
        max_elems_per_thread=64,
    ))
```

### 3.4 Argument signature

```python
def my_op_signature(spec: MyOpSpec):
    from ..helpers.spec import SignatureBuilder
    return (SignatureBuilder()
        .ptr("X", spec.dtype)
        .ptr("Y", spec.dtype)
        .scalar("M", "i32")
        .scalar("N", "i32")
        .build())
```

### 3.5 Grid

```python
def my_op_grid(M: int, spec: MyOpSpec) -> Tuple[int, int, int]:
    from ..helpers.spec import ceil_div_grid
    return ceil_div_grid(M, 1, 1)
```

### 3.6 Builder

A builder takes **exactly `(spec, *, arch)`** — the spec object and the target
arch, and nothing else. An arch-specific knob is a **field on the spec** (on an
arch-specific subclass of the shared spec, when it only applies to one arch),
never an extra builder parameter.

This is not style. A third parameter is invisible to anything that has to
*describe* a kernel without calling it — the kernel-descriptor format and the
downstream packager both hydrate a spec from a file and then call the builder.
An extra parameter has nowhere to live in that file, so it forces a separate
descriptor format per arch, and the breakage surfaces far from the commit that
caused it. Keeping one signature everywhere means the specs may differ freely in
*content* between arches while staying identical in *shape*.

The spec's *shape* is a compatibility surface for the same reason. "Hydrate" above
is literal: the packager reads the fields out of the descriptor file and calls
`MyOpSpec(**fields_from_the_file)`. A descriptor written today lists only today's
fields, so **a spec field added later must carry a default** — the value that ships
today, or `None` where a policy function resolves it. `None` is the stronger choice:
a descriptor that omits the field then auto-tracks whatever ships, instead of
freezing the value that happened to be the default the day it was written. Only the
problem shape — the fields without which there is no kernel to describe — may be
required. Note that Python catches just one corner of this by accident: a dataclass
rejects a non-defaulted field declared *after* a defaulted one, so appending breaks
loudly, while inserting the same field higher up is legal and breaks every existing
descriptor silently.

If a new field genuinely *is* problem shape — there is no kernel to describe without
it — then old descriptors cannot be rescued, because they describe a problem the spec
no longer expresses. That is a breaking change, not a test to route around: add the
field to `REQUIRED_FIELDS`, regenerate the descriptors and AOT packs for that spec,
and say in the PR that the existing ones are invalidated. Reach for it only after
ruling out a `None` default resolved by policy.

[`library/tests/test_builder_signature_contract.py`](../../../library/tests/test_builder_signature_contract.py)
enforces both for `library/kernels`: the signature, and a frozen required-field set
per spec class.

```python
def build_my_op(spec: MyOpSpec, *, arch: str = "gfx950") -> KernelDef:
    ok, why = is_valid_spec(spec)
    if not ok:
        raise ValueError(f"invalid MyOpSpec: {why}")

    b = IRBuilder(spec.kernel_name())
    b.kernel.attrs["max_workgroup_size"] = spec.block_size

    X = b.param("X", PtrType(F16, "global"), noalias=True, readonly=True, align=16)
    Y = b.param("Y", PtrType(F16, "global"), noalias=True, writeonly=True, align=16)
    M = b.param("M", I32)
    N = b.param("N", I32)

    # ... kernel body ...

    return b.kernel
```

### 3.7 Re-exports

Add `MyOpSpec`, `build_my_op`, `my_op_signature`, `my_op_grid` to `instances/__init__.py`.

### 3.8 Tests

Add to `TestInstances`:

```python
def test_my_op_builds(self):
    spec = MyOpSpec(n_per_block=4096)
    kernel = build_my_op(spec)
    ll = lower_kernel_to_llvm(kernel, arch="gfx950")
    self.assertIn("@my_op", ll)
```

### 3.9 Optional CK Tile parity example

For end-to-end gating, add `python/rocke/examples/<NN>_my_op/gen.py`:

```python
import argparse
from pathlib import Path
from rocke.helpers import compile_kernel, make_simple_op_manifest, write_artifact
from rocke.instances import MyOpSpec, build_my_op, my_op_signature

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()

    spec = MyOpSpec(n_per_block=4096)
    artifact = compile_kernel(build_my_op(spec))
    manifest = make_simple_op_manifest(
        artifact=artifact,
        kind="my_op_fp16",
        op="my_op",
        dtype="f16",
        threads_per_block=spec.block_size,
        default_shape=[512, spec.n_per_block],
        args_signature=my_op_signature(spec),
    )
    write_artifact(artifact, args.output_dir, manifest)
```

`expected.json`:

```json
{
  "kind": "my_op_fp16",
  "shapes": [{"M": 512, "N": 4096}]
}
```

`test_rocke_examples.py` will pick it up automatically.

## 4. Adding A New Fusion Pattern

`helpers/fuse.py` is the entry point. Steps:

1. If the pattern needs a new epilogue op, subclass `EpilogueOp`:

   ```python
   @dataclass(frozen=True)
   class MyActivation(EpilogueOp):
       def emit(self, b, dtype, v):
           # IR emission for v -> activation(v)
           return result
   ```

   Register it in `__all__` and the top-level helpers export.

2. Add a pattern entry to the table walked by `compile_graph` (and so by `compile_fn`). Each entry describes:

   - the FX subgraph to match;
   - the base `UniversalGemmSpec` to use;
   - the `FusedEpilogue` op chain;
   - the `args_builder` callable that marshals the user's tensors into the kernel's arg dict.

3. Test with `explain_fn(fn)` to see what the planner picked, and with `compile_fn(fn)` to JIT-compile a CK DSL kernel.

`helpers/fusion_validation.py::FusionMatrixRunner` is the matrix test runner that exercises several fusion combinations against torch reference.

## 5. Adding A New MFMA Atom Or Dtype

### 5.1 MMA catalog row

Add the atom as a row of each target's MMA catalog that has it
(`core/arch/data/arch_specs.json` and `cpp/core/arch/data.cpp`); a kernel issues
it with `IRBuilder.mma(op_id, ...)`. Every MMA lowering route refuses an op_id
the target's catalog does not list (`ISABackend.require_catalog_lists`, C++
`rocke_isa_mma_catalog_refusal`). Operands reach the instruction only through
the shared operand layer (`platform/AGENTS.md`, Hard rules), never through a
cast written in a handler.

An instruction whose call is plain data -- the A, B and C operands in fixed
register types plus literal immediates -- needs no handler. Describe it as a
`MatrixCall` in `MATRIX_CALLS` (`core/isa/matrix_calls.py`) and as the same row
in the C++ table (`cpp/core/isa/matrix_calls.cpp`). Each operand and the result
take one form (`core/isa/matrix_operand_forms.py`):

| Form | The operand the kernel holds | What reaches the instruction |
|---|---|---|
| `AsIs(t)` | `t`, or the same bits in another shape | unchanged, or one `bitcast` |
| `ZeroPadded(<m x i32>, n)` | exactly its `n` packed words as `<n x i32>`, or the whole `<m x i32>` register | the words, then m - n zero words; the register unchanged |
| `EvenHalves(<2n x h>)` | n 16-bit values | the values in the even half-slots |

A register type that changed at a newer LLVM flavor is a `FlavorType`. The
`declare` line is derived from the forms and added to every flavor's
declaration table, so no `_INTRINSIC_DECLS` entry is written; a `decl_key` that
names an existing entry must derive exactly its text.

### 5.2 `helpers/atoms.py`

Add a new `MfmaAtom` class method and register it in `MFMA_F16_ATOMS` (or a new `MFMA_BF16_ATOMS`, etc.). Critically, fill in `lane_to_output(b, lane, i)` — this is the per-atom mapping that the epilogue depends on. Bad lane mapping is the single most common atom-extension bug.

### 5.3 Tests

Asserts:

- a small kernel using the atom lowers to the expected intrinsic call;
- `MfmaAtom.lane_to_output` for a few specific lanes returns the expected `(row, col)` SSA values when materialized (compare LLVM text against expected arithmetic).

### 5.4 Adding a dtype

One fact, one home. Work through the list in order; a step that does not apply
(for example, a 4-bit format has no LLVM register type) is skipped, not faked.

1. **Format** -- `core/dtypes.py`: a `(name, bits)` row under its category in
   `_DTYPE_INFO`, and every accepted spelling in `_DTYPE_ALIASES`. This table is the
   home of a format's bit width; `type_bits` and the packing helpers read it.
2. **IR type** -- `core/ir.py`: the `Type` constant and its `dtype_to_ir_type`
   entry; export it from `core/__init__.py` and `rocke/__init__.py` if kernels name it.
3. **Reference width** -- `tests/core/test_dtypes.py`: add the width to
   `_IR_SCALAR_BITS`, written by hand. Its completeness test fails until you do,
   so the format table is always checked against an independent source. The
   same map checks the C++ engine's widths (`rocke_ir_types --scalar-bits`), whose
   name list in `tests/core/test_ir_types.cpp` fails to compile until the new
   scalar kind is named there.
4. **Register form** -- `core/lower_llvm.py::_llvm_type` if values of the type live
   in registers as an LLVM type. Sub-byte formats have none: they travel packed in
   32-bit registers (`core/storage.py::register_packing`).
5. **Memory and constants** -- loads, stores, `zero_vec`, and the LDS element-byte
   tables, only for the widths the type needs.
6. **Conversions** -- explicit `cvt_<src>_to_<dst>` primitives, each one
   instruction; no existing cast widens to the new type implicitly.
7. **MMA** -- catalog rows in `core/arch/data/arch_specs.json` if an instruction
   takes the type as an operand or accumulator, and the tiling MMA catalog's
   (section 5.5).
8. **Manifest** -- `helpers/spec.py::ptr_type_str` canonicalization.
9. **C++ engine** -- mirror the change in the same change (`cpp/core/dtypes.cpp`,
   `cpp/core/ir/core_types.cpp`, `cpp/core/lower_llvm/`, `cpp/core/lower_hip/`):
   both engines emit the same IR and refuse the same input with the same text.
10. **Docs** -- the type's row in [dtype support](../reference/dtype_support.md).
11. **Tests** -- a lowering test that passes
    `rocke.tests.ir_validity.assert_target_accepts`, and a numeric test that names
    the architectures it supports (`rocke.tests.gpu.run_on_device`). Lower through
    `lower_kernel_to_llvm`, so a `ROCKE_BACKEND=both ROCKE_CPP_STRICT=1` run
    compares the engines, and state a refusal with
    `rocke.tests.engines.assert_both_engines_reject`.

### 5.5 The tiling MMA catalog and its backend coverage record

The tiling package keeps its own MMA catalog
(`helpers/tiling/traits/data/mma_traits.json`) and a record of which catalog
instructions the backend issues on each target
(`helpers/tiling/traits/data/backend_coverage.json`).
`tests/helpers/tiling/traits/test_mma_backend_coverage.py` re-measures the record
from `ArchTarget.mma.ops` and requires it to equal the committed file, so adding,
removing or rewiring an MMA op in `core.arch` fails that test -- even for an op no
catalog row uses, which the record lists under `backend_ops_without_row` -- until
the record is regenerated in the same change. From `platform/`:

```bash
python -m rocke.tests.helpers.tiling.traits.test_mma_backend_coverage --write
```

It needs a clang that targets every catalog target (`ROCKE_LLVM_BIN=<llvm>/bin`
picks one), and runs from a source checkout only. An instruction the catalog
does not list yet gets a row first (`helpers/tiling/traits/README.md`, Editing
the catalog).

## 6. Adding A New Optimization Lever To The Autotuner

```python
from rocke.helpers import Autotuner, AutotuneConfig
from rocke.instances import UniversalGemmSpec, TileSpec, TraitSpec
from rocke.helpers import gemm_args_signature

configs = []
for tile in [(128,128,32), (256,128,32), (128,256,32)]:
    for atom in [(32,32,16), (32,32,8)]:
        for wpe in [None, 2, 4]:
            spec = UniversalGemmSpec(
                name="hero",
                tile=TileSpec(*tile, warp_m=2, warp_n=2,
                              warp_tile_m=atom[0], warp_tile_n=atom[1],
                              warp_tile_k=atom[2]),
                trait=TraitSpec(pipeline="compv4", waves_per_eu=wpe),
            )
            configs.append(AutotuneConfig(
                name=f"t{tile[0]}x{tile[1]}x{tile[2]}_a{atom[0]}x{atom[1]}x{atom[2]}_wpe{wpe}",
                spec=spec,
            ))

@Autotuner(
    configs=configs,
    key_fn=lambda M, N, K, dtype: (M, N, K, dtype),
    cache_path="~/.cache/rocke_autotune.json",
    build_fn=build_universal_gemm,
    signature_fn=lambda spec: gemm_args_signature(),
    prepare_args=prepare_gemm_args,
)
def launch_gemm(M, N, K, dtype, A, B, C):
    ...
```

The autotuner builds and benchmarks each config with `time_launches`, picks the median winner per `key_fn` tuple, and persists the cache to disk.

## Hygiene

Every extension PR should land with:

- a test that lowers the new path and asserts the LLVM / IR shape;
- a doc entry under `dsl_docs/` (this tree) if the new primitive is part of the public surface;
- a manifest schema update in `helpers/manifest.py` if the new kernel needs a new `kind`;
- an `expected.json` gate if you want CI to keep the kernel honest;
- a `runbook_compliance.md` row if the extension is a new performance lever.

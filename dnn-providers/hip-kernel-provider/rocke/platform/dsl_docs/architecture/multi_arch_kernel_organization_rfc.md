# RFC: Multi-Architecture Kernel Organization

| | |
|---|---|
| **Status** | Proposed |
| **Scope** | `platform/python/rocke`, `platform/cpp`, `library/` |
| **Type** | Code organization, enforcement rules, migration |
| **Relates to** | [`multi_arch_data_layout.md`](multi_arch_data_layout.md), [`adding_an_arch.md`](adding_an_arch.md), [`../../python/rocke/dispatch/ARCHITECTURE.md`](../../python/rocke/dispatch/ARCHITECTURE.md) §8 |
| **Pilot family** | GEMM |
| **Owner** | rocKE team |

---

## 0. Summary

rocKE describes hardware facts in one place (`ArchTarget`). The kernel code
above that layer does not consistently use it. Kernel code compares arch strings,
uses `"gfx950"` as a default argument, and spreads one kernel family over many
arch-named directories.

This RFC proposes five changes:

1. **Split every kernel family into five layers.** The layers are hardware
   facts, atoms, pipelines, tuning tables, and dispatch. Only hardware facts
   and tuning tables name a gfx target.
2. **Organize directories by family first.** Arch-divergent code is a leaf
   inside the family, not a top-level directory.
3. **Name variants by hardware feature, not by gfx target.** A variant named
   `async_lds_plr` serves every target that has the feature.
4. **Store tuning as per-arch data.** Tile sizes and pipeline knobs that a
   measurement selected live in `tuning/<gfx>.py`, not in builder code.
5. **Enforce the rules with AST lint tests.** Each test has a
   `KNOWN_VIOLATIONS` list that only shrinks.

GEMM is the pilot. Attention and conv follow after the GEMM rules are stable.

---

## 1. Problem

### 1.1 Arch literals in kernel code

The table counts gfx string literals and `arch: str = "gfx..."` default
parameters in tracked, non-test `.py` files. Commit: `c91cf58a508`. Appendix A
gives the command.

| Tree | gfx literals | Default `arch` parameters |
|---|---:|---:|
| `platform/python/rocke/core` | 18 | 1 |
| `platform/python/rocke/helpers` | 52 | 27 |
| `platform/python/rocke/instances` | 127 | 79 |
| `platform/python/rocke/dispatch` | 16 | 0 |
| `platform/python/rocke/heuristics` | 16 | 5 |
| `library/kernels` | 2813 | 197 |
| `library/dispatch` | 154 | 0 |
| `library/builders` | 77 | 7 |

Some literals are legitimate. Examples are test arch lists, dispatch
`Capability(arches=...)` tuples, and docstrings. Many are not legitimate:

- **Default arguments.** A default `arch="gfx950"` hides a missing argument. The
  kernel then builds gfx950 code for a gfx942 caller.
- **Structural branches.** Code such as `tile_k=16 if req.arch == "gfx942" else 32`
  in `dispatch/gemm/fp16_rcr.py` encodes a hardware fact (the widest f16 MFMA K).
  `ArchTarget.mma` already holds that fact.

### 1.2 One family, many directories

GEMM source files (excluding tests, goldens, and docs) are in about 30
directories. The largest groups are:

| Directory | GEMM files |
|---|---:|
| `platform/cpp/instances/common` | 32 |
| `platform/cpp/include/rocke` | 28 |
| `platform/python/rocke/instances/common` | 12 |
| `platform/python/rocke/examples/gfx950/gemm*` | 32 |
| `platform/python/rocke/examples/gfx1250/gemm` | 9 |
| `library/kernels/common` | 7 |
| `platform/python/rocke/dispatch/gemm` | 6 |
| `platform/python/rocke/instances/gfx{950,1151,1201,1250}` | 10 |
| `platform/python/rocke/helpers/tiling/kernels` | 2 |

A reviewer who changes GEMM must search all of these directories. A reviewer
who adds an arch must know which of them to touch.

### 1.3 Parallel variants with no shared base

`dispatch/ARCHITECTURE.md` §8 records this state. `instances/gfx1151`,
`instances/gfx1201`, and `instances/gfx1250` each define their own
`WmmaGemmSpec` and `build_wmma_gemm`. They have no shared base. Dispatch reaches
none of them.

These three builders share most of their algorithm. They differ in MMA atom,
wave size, and memory features. The arch-first layout gave each target its own
copy, so the copies drifted.

### 1.4 The gfx950 tiling GEMM

The tiling GEMM in `helpers/tiling/kernels/tiling_gemm_general.py` and
`tiling_gemm_general_f8.py` shows the same problem in one file:

- **Location.** It is a kernel family, but it is under `helpers/`.
- **Default target.** Every builder has `arch: str = "gfx950"`.
- **Implicit features.** The builders use gfx950 features with no capability
  check:
  - `permlane32_swap` in the wide C store;
  - 4-dword `async_buffer_load_lds` (gfx942 has 1 dword);
  - the `16x16x32` f16 MFMA atom;
  - an LDS swizzle derived from the gfx950 `ds_read_b128` lane grouping;
  - LDS slab sizes that assume the gfx950 LDS capacity.
- **Tuning in code.** `select_config()` returns tile sizes, `dma_waves`,
  `group_m`, and schedule names. A gfx950 measurement selected these values.
  The function has no arch argument.

On gfx942 these builders fail late, inside the AMDGPU backend or at launch.

### 1.5 Late capability checks

`core/arch/domain.py` refuses an intrinsic that a target cannot lower. That check
runs at lowering time. A builder cannot ask the same question before it chooses
an algorithm. Kernel families add their own pre-checks, for example
`library/kernels/common/attention_arch.py`. That module infers wide-K MFMA
support from `has_ds_read_tr` because the catalog is incomplete. Each family
repeats this work.

---

## 2. Goals and non-goals

### 2.1 Goals

- **G1.** Adding a portable arch to a family touches arch data and one tuning
  table. It touches no builder.
- **G2.** All code for one family is in one directory per tree (Python
  platform, C++ platform, library).
- **G3.** A builder selects its mechanisms from `ArchTarget` facts. It raises a
  structured error before IR construction when no mechanism fits.
- **G4.** Lint tests enforce the rules, not review alone.
- **G5.** The C++ engine mirrors the layout one-to-one. One atom is one file
  in each engine.

### 2.2 Non-goals

- **N1.** This RFC does not change IR, lowering, or `ISABackend`.
  `multi_arch_data_layout.md` owns those layers.
- **N2.** This RFC does not change the dispatch registry model. Dispatch keeps
  explicit gfx lists (§9.2).
- **N3.** This RFC does not require one builder for all arches. A family can keep
  several pipelines when the algorithms differ.
- **N4.** This RFC does not change byte-identity rules. Every migration step must
  keep the IR bytes, or re-bless the goldens in the same change.

---

## 3. The five layers

| Layer | Contents | Names a gfx target? |
|---|---|---|
| **1. Hardware facts** | `ArchTarget`, `arch_specs.json` | Yes. The only source of hardware facts. |
| **2. Atoms** | Replaceable mechanisms: global-to-LDS copy, LDS swizzle, MMA atom choice, epilogue, schedule | No. Each atom declares `supported(target, spec)`. |
| **3. Pipelines** | The K-loop structure. A pipeline composes atoms. | No. |
| **4. Tuning tables** | Per-arch rules that map a problem to knob values | Yes. Data only. |
| **5. Dispatch** | Candidates and their verified coverage | Yes, as an explicit coverage list. |

### 3.1 Layer 1: hardware facts

`ArchTarget` stays the single source. This RFC adds feature bits for every
mechanism that an atom checks (§7). An atom reads a feature bit. It never
reads a gfx name.

### 3.2 Layer 2: atoms

An atom is the smallest unit that differs between arches. Examples from the
tiling GEMM:

| Concern | Atoms |
|---|---|
| Global-to-LDS copy | `register_staged`, `async_lds` (width from `async_lds_max_dwords`), `tdm` |
| LDS layout | `swizzle_xor` (formula from the LDS bank model), `padded` |
| MMA atom | `MfmaAtom`, `WmmaAtom`, chosen by `select_mma_atom` (reads `ArchTarget.mma`) |
| Epilogue | `direct_store`, `permlane_wide_store`, `lds_staged_store` |
| Schedule | `plr`, `sched_group`, `none` |

Atoms shared by two or more families live in `rocke/tiling/atoms/`.
Atoms that one family uses live in `kernels/<family>/atoms/`.
`rocke/tiling/` is the tiling language: layout transforms, atoms, pipeline
support, and gates (§4.1). It is not part of `helpers/`.

#### 3.2.1 The MMA atom is one kind of atom

The rocKE code used the word "atom" before this RFC. It meant one matrix
instruction, for example `mfma_f32_16x16x16_f16`. This RFC uses "atom" for every
layer 2 mechanism. The MMA atom is one kind of atom. The copy, the LDS layout,
the epilogue, and the schedule are the other kinds.

The old and new meanings collide. A reader cannot tell if `atom_k` is the K size
of an instruction or a field of a layer 2 atom. These rules remove the collision:

1. **Bare `atom` means any layer 2 atom.** The word has no instruction meaning.
2. **Write "MMA atom" in prose.** Write `mma_atom` in a variable name and
   `MmaAtom` in a class name. `MfmaAtom` and `WmmaAtom` are kinds of MMA atom.
3. **Every other kind has its own prefix.** Use `copy_atom`, `lds_atom`,
   `epilogue_atom`, and `schedule_atom`.
4. **A name that holds an MMA fact must say `mma`.** `atom_k` becomes
   `mma_atom_k`. `k_atoms` becomes `k_mma_atoms`. `m_in_atom` becomes
   `m_in_mma_atom`.
5. **The module `helpers/atoms.py` becomes `helpers/mma_atoms.py`.** The name
   `atoms` is for the directory that holds all kinds (§4).
6. **The word `atomic` is a different word.** Rule R7 (§8) ignores it.

Examples of the rename:

| Current name | New name |
|---|---|
| `helpers/atoms.py` | `helpers/mma_atoms.py` |
| `atom_select` (RFC draft) | `select_mma_atom` |
| `select_bwd_atom`, `bwd_atoms`, `wide_k_atom_available` | `select_bwd_mma_atom`, `bwd_mma_atoms`, `wide_k_mma_atom_available` |
| `AtomFacts`, `atom_facts` | `MmaAtomFacts`, `mma_atom_facts` |
| `mfma_atom_for_dtype` | no change (already names the kind) |
| `MfmaAtom`, `WmmaAtom`, `rocke_mfma_atom_t` | no change (already name the kind) |

The migration (§10, Phase 0, Phase 1, and Phase 3) applies these rules to all current code
and docs.

### 3.3 Layer 3: pipelines

A pipeline owns the control flow: prologue, steady-state loop, drain, and
epilogue call. It asks each atom to emit its part. It contains no
`if arch == ...`.

**Fork the pipeline, share the atoms.** Write a second pipeline only when
the loop structure differs. Examples are warp specialization, stream-K, or a
different number of pipeline stages in flight. A change of instruction is a new
atom, not a new pipeline.

### 3.4 Layer 4: tuning tables

A tuning table maps (problem shape, dtype, layout) to knob values for one arch.
It is data. It contains no IR construction. A table can name atoms, for
example `"epilogue": "permlane_wide_store"`. The builder still checks
`supported()` for each named atom.

### 3.5 Layer 5: dispatch

Dispatch keeps the model in `dispatch/ARCHITECTURE.md`. A candidate lists the
gfx targets on which the family passed its on-GPU numeric gate. That list is a
coverage record, not a hardware fact (§9.2).

---

## 4. Directory layout

### 4.1 Platform Python

```text
platform/python/rocke/
  core/arch/                      # Layer 1 (exists). Add feature bits (§7).
  tiling/                         # The tiling language. Imports rocke.core only.
    layout/     TensorDesc, TileDesc, transform graphs, swizzle derivation
    address/    address split (uniform, lane, constant)
    atoms/                        # Atoms shared by two or more families.
      copy/     register_staged.py  async_lds.py  tdm.py  lane_swap.py
      mma/      MMA atoms, K-pack
      sync/     tokens, wait, barrier, fence
      lds/      swizzle.py
      epilogue/ direct_store.py  permlane_wide_store.py  lds_staged_store.py
      schedule/ plr.py  sched_group.py
    pipeline/   TilePipeline
    grid/       block map (group_m, XCD remap)
    analysis/   gates: LDS conflicts, coalescing, budgets (no IR, no GPU)
    probes/     GPU probes that measure the gates on hardware
  helpers/                        # Existing helpers stay. No new atoms here.
    tiling/                       # Re-export of rocke.tiling for one release.
  kernels/
    gemm/
      __init__.py                 # Public surface: specs and build_* functions.
      spec.py                     # GemmSpec. No arch fields except `arch`.
      pipeline.py                 # Default pipeline.
      pipelines/                  # Extra pipelines, named by algorithm.
        async_lds_plr.py
        warp_specialized.py
      atoms/                 # Atoms only GEMM uses.
      policy.py                   # Validity rules over ArchTarget facts.
      tuning/
        gfx942.py  gfx950.py  gfx1151.py  gfx1201.py  gfx1250.py
      tests/                      # Parametrized over arches.
    attention/ ...
    conv/ ...
  dispatch/gemm/                  # Layer 5 (exists). Imports kernels/gemm only.
  instances/                      # Kept as a re-export package during migration.
```

### 4.2 Platform C++

`platform/cpp/kernels/<family>/` mirrors the Python tree file for file:
`spec.cpp`, `pipeline.cpp`, `pipelines/*.cpp`, `atoms/*.cpp`,
`tuning/<gfx>.cpp`. `platform/cpp/tiling/` mirrors `rocke/tiling/`.

### 4.3 Library

`library/kernels/<family>/` follows the same shape. The one-way dependency
`library → platform` and the internal order
`kernels → dispatch → builders → benchmarks` do not change. Builders and
benchmarks move from `builders/<gfx>/<family>/` to `builders/<family>/`, with an
arch argument.

### 4.4 Examples

`examples/<family>/` holds arch-neutral harnesses that take `--arch`. A
directory `examples/<family>/<gfx>/` is allowed only for a showcase of one
target's feature. The existing rule in `multi_arch_data_layout.md` stays: share
harnesses, keep only the spec or feature demo per arch.

### 4.5 Why family first

- **Reading.** One directory holds every variant of a family. A reviewer sees all
  arch behavior in one place.
- **Changing.** A fix to a shared atom shows up once. In an arch-first tree,
  the same fix must be found and applied in each arch copy.
- **Adding an arch.** A new target is a new tuning file and, if needed, a new
  atom. No new directory tree appears.
- **Ownership.** `CODEOWNERS` can assign a family to one team.

---

## 5. Atom contract

### 5.1 Interface

```python
from dataclasses import dataclass
from typing import ClassVar, Protocol

from rocke.core.arch import ArchTarget


@dataclass(frozen=True)
class Support:
    ok: bool
    reason: str = ""


class Atom(Protocol):
    name: ClassVar[str]

    def supported(self, target: ArchTarget, spec: "GemmSpec") -> Support:
        """Return whether this atom can build `spec` on `target`."""

    def resources(self, target: ArchTarget, spec: "GemmSpec") -> "Resources":
        """Return LDS bytes, VGPR estimate, and wait-counter use."""
```

Each concern adds its own emit methods. For example, a global-to-LDS copy
atom adds `emit_issue(b, ctx, slab)` and `emit_wait(b, ctx, keep)`.

### 5.2 Selection

```python
def select(
    candidates: tuple[Atom, ...],
    target: ArchTarget,
    spec: "GemmSpec",
    pinned: str | None = None,
) -> Atom:
    """Return the pinned atom, or the first supported one in order."""
```

- **Order.** The family lists candidates from most to least preferred.
- **Pin.** A tuning table or a spec knob can pin an atom by name. A pinned
  atom that is not supported raises an error. The builder does not fall back
  silently.
- **Error.** When no candidate is supported, `select()` raises an error that
  lists each candidate and its `reason`. No IR is built.

### 5.3 Pipeline use

```python
def build_gemm(spec: GemmSpec, arch: str) -> KernelDef:
    target = ArchTarget.from_gfx(arch)
    g2l = select(G2L_CANDIDATES, target, spec, spec.g2l)
    lds = select(LDS_CANDIDATES, target, spec, spec.lds_layout)
    epi = select(EPILOGUE_CANDIDATES, target, spec, spec.epilogue)
    check_budget(target, spec, (g2l, lds, epi))
    return _emit(spec, target, g2l, lds, epi)
```

---

## 6. Tuning tables

### 6.1 Format

```python
# kernels/gemm/tuning/gfx950.py
from ..tuning_table import Rule, TuningTable

TABLE = TuningTable(
    arch="gfx950",
    dtype="f16",
    layout="RCR",
    rules=(
        Rule(when="K % 64 != 0", config={"g2l": "register_staged", "tile": (256, 256, 64)}),
        Rule(when="tiles(256, 256) >= 192", config={"g2l": "async_lds", "tile": (256, 256, 64), "dma_waves": 4}),
        Rule(when="M * N >= 2048 * 2048", config={"g2l": "async_lds", "tile": (128, 64, 64)}),
        Rule(when="True", config={"g2l": "async_lds", "tile": (64, 64, 64)}),
    ),
)
```

The real `when` predicates are Python callables. The strings above only make the
example short.

### 6.2 Rules for tables

- **R-T1.** A table contains data only. It imports no IR builder.
- **R-T2.** Each rule names its source in a comment: a sweep script and its
  arguments. The comment contains no measured values. Measured values go to an
  approved internal record (see `platform/AGENTS.md` §"Compliance").
- **R-T3.** A table test builds every config in the table for its arch. A config
  that fails `select()` fails the test.
- **R-T4.** A missing table is not an error. The family then uses a default rule
  set that is valid on every supported target.
- **R-T5.** Tables produce knob values for `dispatch/tuning`. A tuned candidate
  reads its default stack from the table. The sweep machinery stays in
  `dispatch/tuning`.

---

## 7. New hardware feature bits

The GEMM pilot needs these facts in `arch_specs.json` and in
`cpp/core/arch/data.cpp`. Names are proposals.

| Bit | Group | Used by |
|---|---|---|
| `has_permlane32_swap` | `lane_ops` | `permlane_wide_store`, wave64 reductions |
| `has_permlane16_swap` | `lane_ops` | wave32 equivalents |
| `lds_bank_count` | `lds` | `swizzle_xor` |
| `lds_bank_width_bytes` | `lds` | `swizzle_xor` |
| `ds_read_b128_lane_phases` | `lds` | `swizzle_xor` (lanes served together by one `ds_read_b128`) |

These bits already exist and stay: `wave_size`, `lds_capacity_bytes`,
`vmcnt_bits`, `has_async_lds`, `async_lds_max_dwords`, `has_async_global_lds`,
`has_tdm`, `has_ds_read_tr`, `buffer_load_max_dwords`.

### 7.1 Catalog completeness

`attention_arch.py` uses `has_ds_read_tr` as a proxy for wide-K MFMA because the
gfx950 catalog lists the `32x32x16` bf16 MMA atom as absent. Fix the catalog row.
Then delete the proxy. An atom must read the fact it needs, not a correlated
fact.

### 7.2 Build-time op check

`IRBuilder` methods for arch-gated ops (`permlane32_swap`, `buffer_load_lds_async`
with a width above 1 dword, `ds_read_tr*`) check the matching feature bit when the
builder has a target. A failed check raises at build time with the op name and
the target. The lowering-time check in `core/arch/domain.py` stays as the final
check.

---

## 8. Rules and enforcement

Each rule has an AST lint test under `platform/tests/` or `library/tests/`. The
model is `library/tests/test_library_layering.py`. Each test has a
`KNOWN_VIOLATIONS` list. Remove entries. Never add entries.

| ID | Rule | Allowed locations |
|---|---|---|
| **R1** | No gfx string literal. | `core/arch/`, `*/tuning/`, `dispatch/` coverage tuples, tests, docstrings |
| **R2** | No default value for a parameter named `arch` or `target`. | None |
| **R3** | No comparison of an arch value against a string (`==`, `in`, `startswith`). | `core/arch/` |
| **R4** | Every class in a `atoms/` directory implements `supported()`. | None |
| **R5** | `tuning/` modules import only `tuning_table` and the standard library. | None |
| **R6** | `kernels/<family>/` imports no other `kernels/<family2>/`. Shared atoms go to `rocke/tiling/atoms/`. Other shared code goes to `helpers/`. | None |
| **R7** | An identifier with the segment `atom` or `atoms` must also have the segment `mma`, `mfma`, `wmma`, `copy`, `lds`, `epilogue`, or `schedule`. The segment test ignores `atomic`. | `atoms/` directories, where a class implements the contract in §5 |
| **R8** | Every `rocke.*` import in `rocke/tiling/` resolves into `rocke.core`, `rocke.tiling`, or `rocke.analysis.lds` (the CPU-only LDS predictor, which imports nothing outside itself). Third-party and standard-library imports are free. | `rocke/tiling/probes/` can also import `rocke.runtime`, `rocke.helpers.compile`, `rocke.helpers.spec`, and `rocke.analysis`. Known violations: 3 imports of `helpers.mma_io` and 1 of `helpers.magic_division`. Both have C++ twins, so they move to `rocke.core` together with the twins. |

### 8.1 Compile matrix

CI builds every (family, arch) pair in each family's arch list to ISA. It needs no
GPU. A developer with only a gfx950 machine then sees a gfx942 or gfx1250 build
failure in CI. Numeric gates stay on real hardware, per `adding_an_arch.md` §5.

---

## 9. Reconciliation with existing documents

### 9.1 `multi_arch_data_layout.md`, "Code Organization (Hybrid Layout)"

| Topic | Hybrid layout | This RFC |
|---|---|---|
| Lower stack | Polymorphic, no gfx directories | Same |
| Shared algorithm | `instances/common/` | `kernels/<family>/pipeline.py` |
| Divergent algorithm | `instances/<gfx>/` | `kernels/<family>/pipelines/<feature>.py` |
| Variant name | gfx target | Hardware feature |
| Tuning | Not specified | `kernels/<family>/tuning/<gfx>.py` |
| Enforcement | Review rules | Lint tests R1 to R6 |

The rule "no `if arch == ...` around structural control flow" stays. This RFC
extends it to all kernel code and enforces it.

### 9.2 `dispatch/ARCHITECTURE.md` §8

Dispatch requires explicit gfx lists, never a `cdna` or `rdna` label. This RFC
keeps that rule. The two mechanisms answer different questions:

- **Atom selection** answers "can this target run this mechanism?" A
  hardware fact answers it. A new target with the feature gets the mechanism.
- **Dispatch coverage** answers "did this candidate pass its numeric gate on this
  target?" Only a test run answers it. A new target joins the list after it
  passes.

The rule "silo when the builder differs" maps to pipelines. A dispatch lane
`dispatch/gemm/<gfx>.py` exists only when a pipeline is used on one target only.

### 9.3 `adding_an_arch.md`

Section 3 ("Kernels") changes. For a portable family, the new arch needs a tuning
file. For a divergent family, the new arch needs a new atom, and a new
pipeline only if the loop structure differs.

---

## 10. Migration plan

Each phase is one or more PRs. Each PR keeps byte-identity GREEN at every LLVM
flavor, or re-blesses the goldens in the same PR with a reason.

### Phase 0: rules and inventory

1. Merge this RFC.
2. Add lint tests R1 to R8 with the current violations in `KNOWN_VIOLATIONS`.
   R7 lists every bare `atom` identifier (§3.2.1).
   R8 starts with 4 known violations (see the R8 row).
3. Add the compile matrix job for GEMM.

### Phase 1: GEMM pilot

1. Add the feature bits in §7 to both engines.
2. Fix the gfx950 `32x32x16` bf16 catalog row.
3. Create `kernels/gemm/` with `spec.py`, `pipeline.py`, and `tuning_table.py`.
4. Move `helpers/tiling/` (without `kernels/`) to `rocke/tiling/`. Keep
   `helpers/tiling/` as a re-export for one release. Move the GPU probe code
   of `lds_conflict.py` and `coalescing_probe.py` to `rocke/tiling/probes/`.
5. Extract atoms from `helpers/tiling/kernels/tiling_gemm_general.py` into
   `rocke/tiling/atoms/`:
   - `register_staged` from `build_general_gemm`;
   - `async_lds` from `build_dma_gemm`, with the width from
     `async_lds_max_dwords`;
   - `swizzle_xor` from `_swizzled_lds_reader`, with the formula from the LDS
     bank model;
   - `permlane_wide_store` from `_wide_store`, plus `direct_store` as the
     portable epilogue;
   - `plr` from the `plr2` and `plr3` schedules.
6. Move `select_config()` from both tiling GEMM files to
   `kernels/gemm/tuning/gfx950.py`.
7. Keep the f8 "f16 view" reuse. It is a pipeline-level composition and needs no
   separate f8 pipeline.
8. Remove `arch="gfx950"` defaults from the moved code.
9. Apply §3.2.1 to the files that Phase 1 touches. Rename `helpers/atoms.py` to
   `helpers/mma_atoms.py`. Keep `helpers/atoms.py` as a re-export for one release.
   `helpers/atoms.py` imports `helpers/distribution.py`, so it stays in
   `helpers/` under R8. The tiling MMA atom resolves through `TileMma` and
   `core.arch`, and tiling uses its own `WarpDistributionEncoding`
   (`tiling_multi_arch_substrate_design.md` §6).

**Exit test.** Add `kernels/gemm/tuning/gfx942.py` and change no other file.
The gfx942 build must select `async_lds` at 1 dword or `register_staged`, the
`16x16x16` MMA atom, and `direct_store`. It must pass the gfx942 numeric gate. If a
pipeline edit is necessary, the atom boundaries are wrong. Fix the boundaries
before Phase 2.

### Phase 2: merge the WMMA GEMM copies

1. Move `instances/gfx{1151,1201,1250}/wmma_gemm.py` onto the GEMM pipeline as
   atoms and tuning tables.
2. Add the planned dispatch lanes only for pipelines that stay target-specific.

### Phase 3: other families

Migrate in this order: conv (one builder already), MoE, attention. Attention is
last because it has the most arch-divergent pipelines and the largest test
surface.

Apply §3.2.1 to each family in the same change that migrates the family. Rename
every bare `atom` identifier that holds an MMA fact. Update the docs of the family
in the same change. The commands in Appendix A list the current bare names.
A rename must keep the IR bytes. If an identifier appears in emitted text, such
as `rocke_mfma_atom_t`, re-bless the goldens in the same change (N4).

### Phase 4: remove the old paths

1. Remove the `instances/` re-exports after one release with deprecation
   warnings.
2. Empty every `KNOWN_VIOLATIONS` list that a phase touched.
3. Remove the `helpers/atoms.py` re-export. R7 must have an empty
   `KNOWN_VIOLATIONS` list.

---

## 11. Alternatives considered

### 11.1 Keep the arch-first layout

**Benefit.** Each arch owner works in one directory. A change cannot affect another
arch.

**Cost.** Copies drift (§1.3). A fix to a shared mechanism must be found in each
copy. A new arch starts as a copy of the closest arch. **Rejected.**

### 11.2 One polymorphic builder per family

**Benefit.** One file per family.

**Cost.** Divergent algorithms need flags inside the loop. The builder becomes
hard to read, and a change for one arch risks every arch. **Rejected** as a
rule. A family uses one pipeline when the algorithms agree, and more when they do
not.

### 11.3 Compile-time traits in the style of C++ template libraries

**Benefit.** A familiar pattern from CK Tile.

**Cost.** rocKE builds IR at run time in Python and C++. Run-time atom objects
give the same separation without template machinery, and both engines can
mirror them one-to-one. **Rejected** for rocKE. The atom split in §3 follows
the same idea.

---

## 12. Risks

| Risk | Mitigation |
|---|---|
| Atom interfaces grow flags to cover every arch. | Fork the pipeline instead (§3.3). Review any interface change that adds a parameter used by one atom only. |
| Byte-identity breaks during extraction. | Extract one atom per PR. Run `tools/check_byte_identity.py` at every flavor. |
| C++ mirror lags the Python tree. | `test_cpp_engine_lowers_every_arch_python_wires` and the byte-identity gate fail on a missing mirror. Add a file-list parity test for `kernels/<family>/`. |
| Tuning tables go stale on a new toolchain. | R-T3 builds every table entry. The sweep scripts named in R-T2 regenerate the tables. |
| Import paths change for callers. | Keep `rocke.instances` re-exports through Phase 4. |

---

## 13. Open questions

1. **Package name.** `kernels/` is also the name of the library package. Use
   `rocke.kernels` in the platform tree, or a different name such as
   `rocke.families`?
2. **Shared atom threshold.** Move an atom to `rocke/tiling/atoms/` at the second user,
   or at the third?
3. **Tuning table form.** Python modules (shown) or JSON files? Python allows
   callables in `when`. JSON is easier for the C++ engine to read at build time.
4. **Examples.** Move the `examples/<gfx>/gemm*` scripts in Phase 1, or leave them
   until Phase 4?

---

## Appendix A: inventory commands

Run from the rocKE component root (the directory that contains `platform/` and
`library/`).

```bash
P='["'"'"']gfx(9|1[0-2])[0-9a-z-]*["'"'"']'
for d in platform/python/rocke/core platform/python/rocke/helpers \
         platform/python/rocke/instances platform/python/rocke/dispatch \
         platform/python/rocke/heuristics library/kernels library/dispatch \
         library/builders; do
  files=$(git ls-files "$d" | grep '\.py$' | grep -v '/tests/')
  lit=$(echo "$files" | xargs grep -cE "$P" | awk -F: '{s+=$2} END{print s}')
  dflt=$(echo "$files" | xargs grep -cE 'arch: *str *= *"gfx' | awk -F: '{s+=$2} END{print s}')
  echo "$d literals=$lit default_params=$dflt"
done
```

```bash
git ls-files | grep -iE 'gemm' \
  | grep -vE '/tests?/|\.md$|_goldens|\.json$|\.ll$' \
  | sed -E 's#/[^/]+$##' | sort | uniq -c | sort -rn
```

Bare `atom` inventory (§3.2.1). The word-boundary pattern skips `atomic`.

```bash
# Files that contain the word atom or atoms.
git ls-files '*.py' '*.cpp' '*.h' '*.hpp' | xargs grep -lE '\batoms?\b' | wc -l
git ls-files '*.md' | xargs grep -lE '\batoms?\b' | wc -l

# Compound identifiers such as atom_k, k_atoms, m_in_atom.
git ls-files '*.py' '*.cpp' '*.h' '*.hpp' \
  | xargs grep -ohE '\b[A-Za-z0-9_]*_atoms?(_[A-Za-z0-9_]+)?\b|\batoms?_[A-Za-z0-9_]+\b' \
  | sort | uniq -c | sort -rn

# Importers of the module that §3.2.1 renames.
git ls-files | xargs grep -lE 'helpers(\.|/)atoms|from \.atoms|import atoms'
```

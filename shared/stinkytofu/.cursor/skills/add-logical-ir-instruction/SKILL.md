---
name: add-logical-ir-instruction
description: >-
  Guide for adding a new instruction to the stinkytofu logical IR path, covering
  the IR definition, arch mapping, the rocisa->logical bridge, composite
  (expanded) instructions, and testing.
---

# Adding a New Instruction to the Logical IR Path

This guide explains how to fully integrate a new instruction into the stinkytofu logical IR path. Use this when:

- A new ISA introduces a hardware instruction that needs logical IR representation
- An existing rocisa instruction has no matching logical opcode yet, so the rocisa->logical bridge throws `no logical opcode for rocisa::XXX`

## Architecture Overview

KernelWriter builds **rocisa** instructions (imported through the `tensilelite/ir.py` facade).
`toStinkyTofuModule` — compiled into `_rocisa` — walks that rocisa tree and converts each
instruction into a `LogicalInstruction` in C++ (the **rocisa->logical bridge**,
`createLogicalFromRocisa` in `ToStinkyTofuUtils.cpp`), then the logical module is lowered to asm
IR. The whole bridge is C++ inside `_rocisa`; there is **no Python adaptor layer**.

> **`LowerViaLogicalIR` is load-bearing.** `toStinkyTofuModule` only takes the logical path
> (`lowerRocisaModuleViaLogical` -> `createLogicalFromRocisa` -> the logical lowering pipeline)
> when `ModuleOptions::LowerViaLogicalIR` is **true**. This option is **off by default** in a bare
> `ModuleOptions{}`; in production it is flipped by the global `StinkyTofuLowerViaLogicalIR`
> switch (gfx1250). When it is false, `toStinkyTofuModule` runs the **native** path
> (`createStinkyInstructionsFromRocisa`, rocisa -> asm directly) which has **no logical handling**
> at all — feeding it an unexpanded composite crashes with SIGSEGV. Any end-to-end test that
> exercises the logical path **must** pass `options={"LowerViaLogicalIR": True}`.

### Two instruction categories

- **Normal** instruction — has a 1:1 hardware mnemonic on the target arch. Needs the arch mapping
  (Step 3). Lowered directly by `ToStinkyAsmPass`.
- **Composite** instruction — expands into *several* instructions and has **no hardware mnemonic
  of its own**. It is **always expanded** by `CompositeInstructionLoweringPass` before asm
  lowering, so it **skips Step 3** entirely and must **not** go into `SKIP_LOWERING`. See the
  dedicated "Composite instructions" section below. The 8+ existing composites (SAddU64,
  VAddNCU64, VMovB64, VLShiftLeftOrB32, VAddPKF32, VMulPKF32, VAddLShiftLeftU32,
  VLShiftLeftAddU32, VReadfirstlaneB32Crosslane) are the template to copy.

```mermaid
flowchart TD
    KW["Tensile KernelWriter\nrocisa API calls\n(imported via tensilelite/ir.py facade)"]
    TT["toStinkyTofuModule(LowerViaLogicalIR)\nrocisa -> logical -> asm\n(compiled into _rocisa)"]
    BR["rocisa -> logical bridge\nToStinkyTofuUtils.cpp:\nlogicalOpcodeFor / fillLogicalOperands\n(Step 4)"]
    LI["LogicalInstruction\nopcode enum + factory\n(Step 1 defines, Step 2 generates)"]
    CP["CompositeInstructionLoweringPass\nexpands composites\n(Steps C1/C2)"]
    AM["Arch mapping\nGfx125xRocisaMaps.hpp\nGfx1250Instructions.def\n(Step 3, normal only)"]
    TA["ToStinkyAsmPass\n(Step 5, optional)"]
    ASM["StinkyInstruction\nhw mnemonic + operands"]
    TEST["Unit test\nLogicalToAsmMultiArchTest\n(Step 6)"]

    KW --> TT
    TT --> BR
    BR --> LI
    LI --> CP
    CP --> TA
    AM --> TA
    TA --> ASM
    LI -.-> TEST
```

> **Direct logical build (future):** `tensilelite/ir.py` is the import facade through which
> KernelWriter will eventually build logical instructions directly (via the Step 2 Python
> binding) instead of rocisa. Until that migration flips for an instruction, the rocisa->logical
> bridge (Step 4) is the live path.

## Files at a Glance

| Step | File | Action | Normal | Composite |
|------|------|--------|:---:|:---:|
| 1 | `stinkytofu/src/ir/logical/LogicalInstructionDefs.inc` | Add IRInstDef entry (**append at end** — see note) | ✅ | ✅ |
| 2 | (build-time auto-generated, no manual edit) | Verify build succeeds | ✅ | ✅ |
| 3a | `stinkytofu/hardware/src/gfx/common/Gfx125xRocisaMaps.hpp` | Add logical-to-mnemonic mapping | ✅ | ⛔ skip |
| 3b | `stinkytofu/hardware/src/gfx/Gfx1250/Gfx1250Instructions.def` | Add `.logical` reverse mapping | ✅ | ⛔ skip |
| 3b' | `stinkytofu/hardware/src/gfx/Gfx1250v0/Gfx1250v0Instructions.def` | Same as 3b (if this arch variant also supports it) | ✅ | ⛔ skip |
| 4 | `stinkytofu/src/conversion/rocisa/ToStinkyTofuUtils.cpp` | Bridge rocisa->logical: usually automatic by name; add a `logicalOpcodeFor` case / operand handling only if needed | ✅ | ✅ |
| C1 | `stinkytofu/tools/tablegen/GenLogicalIR.cpp` | **Composite only**: add `case logical::XXX:` to the `isComposite()` switch | — | ✅ |
| C2 | `stinkytofu/src/transforms/logical/CompositeInstructionLoweringPass.cpp` | **Composite only**: add an `expandInstruction` branch that emits the lowered sequence | — | ✅ |
| 5 | `stinkytofu/src/transforms/logical/ToStinkyAsmPass.cpp` | (Optional) Special asm lowering for a *normal* opcode | ○ | — |
| 6 | `stinkytofu/tests/unit/logical/LogicalToAsmMultiArchTest.cpp` | Add `createInstruction` case; add to `SKIP_LOWERING` only for a normal opcode with no arch mapping | ✅ | ✅ (no SKIP) |

---

## Step 1: Define the Logical IR Instruction

**File**: `stinkytofu/src/ir/logical/LogicalInstructionDefs.inc`

Add a new `IRInstDef` entry. The nine fields in order are:

```
1. className    — C++ class name / opcode name (e.g. "VAdd3U32")
2. comment      — Instruction description (usually same as className)
3. numSrcs      — Number of source operands
4. hasDest      — Whether it has a destination register (bool)
5. category     — Instruction category string
6. supportsDPP  — Whether it supports DPP modifiers (bool)
7. supportsSDWA — Whether it supports SDWA modifiers (bool)
8. hasDS        — Whether it has DS (LDS) modifiers (bool)
9. flags        — Instruction flags, joined with "|"
(10. numRequiredSrcs — OPTIONAL: number of *required* srcs; the rest become optional
     pointer args. Omit it when all srcs are required.)
```

> **Append at the END of the file — never insert mid-list.** The opcode enum
> (`LogicalOpcodes_generated.inc`) is generated in `.inc` order, so a mid-list insertion
> **renumbers every later opcode**. Under an incremental build where only part of the tree is
> recompiled, stale object files then disagree on enum values and you get silent memory
> corruption / SIGSEGV. Appending keeps all existing values stable. (If you ever must reorder,
> do a clean rebuild of stinkytofu + anything that links it, e.g. rocisa.)

### Example: Ternary vector ALU instruction

```cpp
{"VAdd3U32",
 "VAdd3U32",
 3,          // numSrcs: src0, src1, src2
 true,       // hasDest
 "Vector Arithmetic",
 true,       // supportsDPP
 true,       // supportsSDWA
 false,      // hasDS
 "IF_Commutative|IF_VALU"},
```

### Example: DS load instruction

```cpp
{"DSLoadB64",
 "DSLoadB64",
 1,          // numSrcs: address only
 true,       // hasDest
 "Memory LDS",
 false,      // no DPP
 false,      // no SDWA
 false,      // hasDS (DS offset set via set_ds())
 "IF_DSRead"},
```

### Common Flags Reference

| Flag | Meaning |
|------|---------|
| `IF_VALU` | Vector ALU |
| `IF_SALU` | Scalar ALU |
| `IF_Commutative` | Operands are commutative |
| `IF_DSRead` | DS (LDS) read |
| `IF_DSWrite` | DS (LDS) write |
| `IF_BufferRead` | Buffer (MUBUF) read |
| `IF_BufferWrite` | Buffer (MUBUF) write |
| `IF_FlatRead` | Flat read |
| `IF_FlatWrite` | Flat write |
| `IF_GlobalRead` | Global read |
| `IF_GlobalWrite` | Global write |
| `IF_Branch` | Branch instruction |

### Important: numSrcs Must Be Correct

`numSrcs` determines how many source operand parameters the tablegen-generated factory function accepts, and how many sources the rocisa->logical bridge copies. If set incorrectly, operands are dropped or the factory is called with the wrong number of arguments and fails at runtime.

---

## Step 2: Verify Auto-Generated Artifacts (No Manual Edit)

When building stinkytofu, `tools/tablegen/GenLogicalIR.cpp` reads `LogicalInstructionDefs.inc` and auto-generates three files:

1. **`LogicalOpcodes_generated.inc`** — enum values (e.g. `VAdd3U32 = 10`)
2. **`LogicalInstructions_generated.hpp`** — C++ factory functions
3. **`PythonBindings_generated.inc`** — nanobind Python bindings (used by the direct-build path and tests)

The factory function signature is derived automatically from the `.inc` fields:

- `numSrcs` -> number of source parameters
- `hasDest` -> whether a dest parameter exists
- `supportsDPP` -> whether an `std::optional<DPPModifiers> dpp` parameter is included
- `supportsSDWA` -> whether an `std::optional<SDWAModifiers> sdwa` parameter is included

For example, `VAdd3U32` (numSrcs=3, hasDest=true, DPP=true, SDWA=true) generates:

```cpp
inline LogicalInstruction* VAdd3U32(
    const StinkyRegister& dst,
    const StinkyRegister& src0,
    const StinkyRegister& src1,
    const StinkyRegister& src2,
    std::optional<DPPModifiers> dpp = std::nullopt,
    std::optional<SDWAModifiers> sdwa = std::nullopt,
    const std::string& comment = "");
```

The corresponding Python binding:

```python
stinkytofu.VAdd3U32(dest, src0, src1, src2, dpp=None, sdwa=None, comment="")
```

> **Verification**: After build completes, confirm the three `_generated` files exist under `build/` with no tablegen errors.

---

## Step 3: Architecture Mapping

> **Composite instructions skip this entire step.** A composite has no hardware mnemonic of its
> own — it is expanded into other (already-mapped) instructions by
> `CompositeInstructionLoweringPass`. Go to the "Composite instructions" section instead.

You need to tell stinkytofu which hardware mnemonic this logical opcode maps to on a specific architecture. This requires two places:

### 3a. Rocisa Mapping Table

**File**: `stinkytofu/hardware/src/gfx/common/Gfx125xRocisaMaps.hpp`

Add a `{logical_name, hw_mnemonic}` pair in the map literal:

```cpp
{"VAdd3U32", "v_add3_u32"},
```

This table is used by `ToStinkyAsmPass` to look up the hardware mnemonic from the logical name.

### 3b. Hardware Instruction Definition

**File**: `stinkytofu/hardware/src/gfx/Gfx1250/Gfx1250Instructions.def`
(and `Gfx1250v0/Gfx1250v0Instructions.def` for variants)

Add a `.logical` reverse mapping in the appropriate `DEF_BATCH` block:

```cpp
DEF_BATCH(.format = VOP3_COMMUTATIVE,
    VAdd3U32Inst, "v_add3_u32", .logical = "VAdd3U32",
    // ... other instructions with the same format ...
```

`.def` files group instructions by encoding format using `DEF_BATCH` macros. Each instruction entry has three parts:
- **InstName** — C++ hardware instruction ID (convention: `<LogicalName>Inst`)
- **mnemonic** — assembly mnemonic (`"v_add3_u32"`)
- **.logical** — reverse pointer to the logical opcode name

At build time, `GenLogicalToAsmMapping.cpp` reads all `.def` files to generate `LogicalToAsmMappings_generated.inc`.

---

## Step 4: Bridge rocisa → Logical IR (C++)

**File**: `stinkytofu/src/conversion/rocisa/ToStinkyTofuUtils.cpp`

KernelWriter builds rocisa instructions; `toStinkyTofuModule` walks that tree and converts each
rocisa instruction into a `LogicalInstruction` via `createLogicalFromRocisa`. This bridge is
entirely in C++.

For most instructions, **nothing to do**. `logicalOpcodeFor()` falls through to
`logical::parseOpcode(className)`, which matches the rocisa class name to the logical opcode of
the same name. So if your rocisa class is `VAdd3U32` and you defined logical opcode `VAdd3U32` in
Step 1, it bridges automatically.

Add a special case in `logicalOpcodeFor()` **only** when:
- **Name differs** between rocisa class and logical opcode (e.g. rocisa `SSchedulingFence` -> logical `SchedulingFence`), or
- **Family dispatch by C++ type** (e.g. `MFMAInstruction` / `SMFMAInstruction` / `MXMFMAInstruction`, or the `SWaitCnt` family).

```cpp
// in logicalOpcodeFor(const rocisa::Instruction& inst, const std::string& className)
if (dynamic_cast<const rocisa::SSchedulingFence*>(&inst)) {
    return logical::SchedulingFence;
}
// ...
return logical::parseOpcode(className.c_str());   // default: match by name
```

Operands and modifiers are copied automatically by `fillLogicalOperands()` (dst / srcs) and
`applyLogicalPayload()` (VOP3P / SDWA / DPP / True16 / DS / FLAT / MUBUF / SMEM / memtoken,
dispatched by rocisa type). Add a branch there only if the instruction carries an unusual modifier
not already handled by its category.

---

## Step 5: Special Lowering (Optional, normal opcodes)

**File**: `stinkytofu/src/transforms/logical/ToStinkyAsmPass.cpp`

The logical lowering pipeline lives in `LowerLogicalModulePipeline.cpp` and runs, in order:
`LogicalPeepholePass` (filtered) -> `createCompositeInstructionLoweringPass()` -> `createToStinkyAsmPass()`.
Composites are gone by the time `ToStinkyAsmPass` runs, so this step is for **normal** opcodes only.

Most instruction lowering (logical -> asm IR) follows the generic path: look up the arch mapping for the mnemonic, copy operands and modifiers. However, the following cases require special handling:

### When Special Handling Is Needed

1. **Instruction splitting** — e.g. `VCmpX` on architectures that don't support `v_cmpx` must be split into `v_cmp` + `s_mov_exec`
2. **Implicit operands** — e.g. automatically inserting VCC carry operands
3. **Special metadata** — e.g. MFMA's `MFMAData` (type, m, n, k, etc.) needs to be converted to asm IR modifiers
4. **Conditional mnemonic selection** — e.g. choosing different hw instructions based on data type

### When Special Handling Is NOT Needed

Most ALU, compare, and branch instructions only need to exist in the arch mapping table. The generic path in `ToStinkyAsmPass` handles them automatically.

---

## Composite Instructions (special category)

A **composite** opcode expands into several concrete instructions and has **no hardware mnemonic
of its own**. Examples already in-tree: `SAddU64`, `VAddNCU64`, `VMovB64`, `VLShiftLeftOrB32`,
`VAddPKF32`, `VMulPKF32`, `VAddLShiftLeftU32`, `VLShiftLeftAddU32`, `VReadfirstlaneB32Crosslane`.

Note that composites are **dual-wired**: the rocisa side has its own `CompositeInstruction`
subclass (with `getInstructions()`/`setupInstructions()`), and the logical side has the hooks
below. The two engines are independent — the rocisa engine runs on the native rocisa->asm path,
the logical engine runs on the `LowerViaLogicalIR` path.

Instead of Steps 3 and 5, a composite needs these two logical-side hooks:

### C1. Mark it composite — `GenLogicalIR.cpp`

Add a `case` to the `isComposite()` switch generator (around the existing composite cases):

```cpp
out << "        case logical::VReadfirstlaneB32Crosslane:\n";
```

### C2. Expand it — `CompositeInstructionLoweringPass.cpp`

Add an `expandInstruction` branch that pushes the lowered sequence. It receives the logical
instruction (operands already filled by the bridge) and returns the expansion:

```cpp
else if (irInst->getOpcode() == logical::VReadfirstlaneB32Crosslane) {
    const auto& dst  = irInst->dests[0];
    const auto& src0 = irInst->srcs[0];
    result.push_back(VReadfirstlaneB32(dst, src0, irInst->comment));
}
```

The emitted instructions must be **normal** (already-mapped) opcodes, or themselves composite
(expanded recursively). You may branch on `arch` here, but a deliberate **do-nothing seam** (just
re-emit the single underlying instruction, as above) is a valid placeholder for a hook you want
future contributors to find.

### rocisa operand storage gotcha

The bridge's `fillLogicalOperands` copies `dst`/`srcs` from the rocisa instruction's
`getDstParams()`/`getSrcParams()`. So the rocisa `CompositeInstruction` subclass **must store its
operands in the base `srcs`/`dst`** (pass them to the `CompositeInstruction` base constructor),
not in private members — otherwise the logical instruction arrives with empty operands.

---

## Step 6: Testing

**File**: `stinkytofu/tests/unit/logical/LogicalToAsmMultiArchTest.cpp`

### 6a. Add a Factory Switch Case

In the `createInstruction` function, add a case:

```cpp
case logical::VAdd3U32:
    return VAdd3U32(vgpr(0), vgpr(1), vgpr(2), vgpr(3));
```

The number of arguments = hasDest(1) + numSrcs. Choose vgpr/sgpr based on instruction category.

### 6b. SKIP_LOWERING — only for a *normal* opcode with no arch mapping

The comprehensive `AllInstructionsAllArchitectures` test tries to lower every opcode on every arch.
Add an opcode to the `SKIP_LOWERING` set **only** when it is a **normal** opcode that has **no arch
mapping yet** (Step 3 not done) — otherwise it hits an `UNREACHABLE` in `ToStinkyAsmPass` and
**aborts the entire test binary** (not just fails one case):

```cpp
std::set<logical::Opcode> SKIP_LOWERING = {
    // ...existing entries...
    logical::VAdd3U32,  // no gfx1250 arch mapping yet
};
```

> **Do NOT add a composite to `SKIP_LOWERING`.** The comprehensive test runs
> `createCompositeInstructionLoweringPass()` *before* `createToStinkyAsmPass()`, so a composite is
> already expanded into mapped instructions by the time lowering runs — it lowers fine and should
> stay covered. (The coverage guard in that test also inserts every opcode unconditionally, so a
> missing `createInstruction` case will not fail the guard, but you still want the case so the
> opcode is actually exercised — see 6a.)

### 6c. (Optional) Add Exact Mnemonic Verification

Add an entry in `EXPECTED_LOWERING_GFX1250` (or the corresponding architecture map):

```cpp
{logical::VAdd3U32, "v_add3_u32"},
```

Instructions not listed in this table are still tested (lowering success counts as a pass), but the generated mnemonic is not verified. Adding entries here is recommended for important instructions.

---

## Full Checklist

When adding instruction `XXX`, verify each item:

**Both categories:**
- [ ] Added `{"XXX", ...}` entry **at the end of** `LogicalInstructionDefs.inc` with correct numSrcs
- [ ] Built stinkytofu with no tablegen errors
- [ ] rocisa->logical bridge resolves: either the rocisa class name matches `XXX` (automatic via `parseOpcode`), or a `logicalOpcodeFor` case was added in `ToStinkyTofuUtils.cpp`
- [ ] (If unusual modifiers) handled in `fillLogicalOperands` / `applyLogicalPayload`
- [ ] Added a `createInstruction` switch case in `LogicalToAsmMultiArchTest.cpp` (6a)
- [ ] Full build + `ctest --test-dir build -R LogicalToAsm`
- [ ] End-to-end verification with a YAML or pytest test — **remember `toStinkyTofuModule(..., options={"LowerViaLogicalIR": True})`**, or it runs the native path and SIGSEGVs on an unexpanded composite

**Normal opcode only:**
- [ ] Added `{"XXX", "hw_mnemonic"}` in `Gfx125xRocisaMaps.hpp`
- [ ] Added `.logical = "XXX"` entry in `Gfx1250Instructions.def`
- [ ] Same for `Gfx1250v0Instructions.def` (if the variant also supports it)
- [ ] (If needed) Added special lowering logic in `ToStinkyAsmPass.cpp`
- [ ] (If arch mapping skipped) Added opcode to `SKIP_LOWERING` in `LogicalToAsmMultiArchTest.cpp`

**Composite opcode only:**
- [ ] rocisa `CompositeInstruction` subclass stores operands in the base `srcs`/`dst`
- [ ] Added `case logical::XXX:` to the `isComposite()` switch in `GenLogicalIR.cpp` (C1)
- [ ] Added an `expandInstruction` branch in `CompositeInstructionLoweringPass.cpp` (C2)
- [ ] Did **NOT** add it to `SKIP_LOWERING` (the composite pass expands it before lowering)

## Common Errors

| Symptom | Cause |
|---------|-------|
| `no logical opcode for rocisa::XXX` | rocisa class name has no matching logical opcode: define it in `.inc` (Step 1) with the same name, or add a `logicalOpcodeFor` case (Step 4) |
| `too few operands for instruction` | `numSrcs` set too low; factory/bridge receives insufficient arguments |
| `no mapping for arch` | Missing entry in `Gfx125xRocisaMaps.hpp` or `.def` file |
| `AttributeError: module 'stinkytofu' has no attribute 'XXX'` | stinkytofu Python binding not reinstalled after build (direct-build / test path) |
| `AllInstructionsAllArchitectures` aborts (Subprocess aborted) | Opcode has no arch mapping but is not in `SKIP_LOWERING`; lowering hits UNREACHABLE |
| SIGSEGV deep inside `_rocisa.so` when lowering a composite (not a clean abort) | `toStinkyTofuModule` called without `options={"LowerViaLogicalIR": True}` → native path receives an unexpanded composite it can't handle. Add the option so it takes the logical path. |
| Intermittent SIGSEGV / wrong opcode after editing `.inc` | A mid-list `.inc` insertion renumbered the opcode enum; stale incrementally-built objects disagree. Append at the end and do a clean rebuild of stinkytofu + rocisa. |

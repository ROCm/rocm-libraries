<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.
SPDX-License-Identifier:  MIT
-->

# Regenerating the shipped FlyDSL kernels

The `.hsaco` code objects, their `manifest.json` and `<arch>.SOURCE.md`, and the
descriptor JSON beside them are **generated and committed**, as FlyDSL's bundle
of the provider's production descriptor root:
`src/engines/kernel_ingestor_engine/descriptors/FlyDSL/<op>/<arch>/` (and
`FlyDSL/<op>/` for the descriptors shared across arches). Below, `$CONTENT`
names that `FlyDSL/` folder. The build's shared packer packs and stages them
like every other bundle in that root; it never compiles them.
This file is how you reproduce them, and how you check that a tree you did not
build still matches the toolchain it claims.

Regeneration is **reproducible**: the pinned toolchain in
[`generators/_flydsl_env.py`](generators/_flydsl_env.py) produces byte-identical
objects. Verifying that is the first procedure below, and it is the one to run
after touching anything under `kernels_src/`.

Every manifest records a digest of the bytes of its op's inputs (`inputs_sha256`), and
the build's `--check` fails when they no longer match. So even a **comment-only** edit
to a digested file -- anything under `kernels_src/`, or a shared module under
`generators/` -- needs a regeneration per §3; it should reproduce byte-identical
objects, with only the digest recorded in `manifest.json` and `<arch>.SOURCE.md` moving. Edits to `_instances.py` count only
through the op's own rows, so a comment there does not.

> An object that regenerates to *different* bytes is a **change** to what this
> provider ships, not a refresh. See [When the bytes differ](#when-the-bytes-differ).

---

## 1. Environment

Everything below runs from the provider's `flydsl/` directory.

| Component | Pinned value | Where the pin lives |
|---|---|---|
| Python | 3.12 | — |
| `flydsl` | **0.6.0** (pip wheel; bundled `_mlir/_rocm` + in-process LLD 24.0.0) | `generators/_flydsl_env.py` `FLYDSL_VERSION` |
| FlyDSL kernel sources | commit `89ad52fbbb9e…` (`v0.3.4.1-19-g89ad52f`) | `_flydsl_env.py` `FLYDSL_KERNELS_*`, and vendored under `kernels_src/` |
| ROCm | **10.4.0** (35 manifests: all 5 non-`gfx1250` arches of `sdpa_aiw`, `sdpa_rdna`, `sdpa_rdna_decode`, `sdpa_cdna`, `sdpa_cdna_decode`, `sdpa_cdna_dualwave`, `sdpa_bwd_prep`, `sdpa_bwd_dkdv`, `sdpa_bwd_dq`, `sdpa_bwd_merged`), **10.3.0** (17 manifests: `rmsnorm`, `sdpa_dropout_mask`, `sdpa_head_pad`), and **10.2.0** (12 manifests: `rmsnorm_bwd` and all `gfx1250` manifests; FlyDSL 0.6.0 links objects in-process with its bundled LLD 24.0.0, so `$ROCM_PATH` supplies `llvm-objdump` and the provenance `rocm_version` string recorded in manifests) | read at runtime from `$ROCM_PATH/.info/version` |
| LLVM tools (`llvm-objdump`) | the `sdpa_bwd_*` gate and `tools/analyze.py` take them from `$LLVM_BIN`, else `$ROCM_PATH/llvm/bin` | `tools/analyze.py` `llvm_bin()` |
| `torch` | any CPU or ROCm build (the tree was built with `2.15.0+cpu`) | imported by the vendored kernel sources |
| `msgpack` | any (the tree was built with `1.2.4`) | reads the AMDGPU metadata note out of each object |
| `numpy` | any (the tree was built with `2.5.5`) | imported by `flydsl.expr.numeric` |

`torch`, `msgpack`, and `numpy` are **not** transitive dependencies of the `flydsl`
wheel — install them explicitly. Regeneration packs nothing: the archive is
written by the build's shared packer, so `rocm_kpack` is not needed here.

```bash
python3 -m venv /path/to/flydsl-regen-venv
/path/to/flydsl-regen-venv/bin/pip install 'flydsl==0.6.0' torch msgpack numpy
```

`flydsl` compiles but does not *dispatch* here, so **no matching GPU is
required** — `prepare()` sets `COMPILE_ONLY=1`, which is what lets a gfx942
object be produced on a machine with an RDNA GPU, or none.

### The three settings every command below reads

Set these once per shell. The rest of this file uses them verbatim, so a
procedure you paste runs against your toolchain rather than someone else's:

```bash
PY=${PY:?the interpreter holding the pinned flydsl wheel}
CONTENT=../src/engines/kernel_ingestor_engine/descriptors/FlyDSL
export ROCM_PATH=${ROCM_PATH:-/opt/rocm}   # 10.4.0 (35 SDPA manifests), 10.3.0 (17 manifests), 10.2.0 (12 manifests: rmsnorm_bwd and gfx1250)
export REGEN_OUT=${REGEN_OUT:-/tmp/flydsl-regen}
export REF_ROOT=${REF_ROOT:-/tmp/flydsl-regen-pins}   # the pinned objects, one directory per arch
```

The `sdpa_bwd_{prep,dkdv,dq,merged}` generators also take the pinned objects, one directory
per arch (`$REF_ROOT/<arch>`). `tools/sdpa_bwd_s1.py --from-content` builds it from the pulled
content and the tree's data, with no other input (§2). Objects are extracted directly from
`flyc.compile(..., compile_only=True).binaries()` via `generators/_extract_hsaco.py::hsaco_from_compiled`.

`PY` has no default on purpose: the generators need the pinned `flydsl` wheel,
and a bare `python3` without it would fail later, at the first import, rather
than here. `assert_flydsl_version()` then refuses any wheel but the pinned one.

The tree as committed was produced with Python 3.12.3, `flydsl` 0.6.0 (bundled in-process
LLD 24.0.0), `torch` 2.15.0+cpu, and ROCm 10.4.0 for the 35 non-`gfx1250` SDPA manifests (`rmsnorm`, `sdpa_dropout_mask`, and `sdpa_head_pad` record 10.3.0 across 17 manifests; `rmsnorm_bwd` and `gfx1250` record 10.2.0 across 12 manifests).
Those versions are the contract; where they live on disk is not.
`ROCM_PATH` matters beyond finding the compiler: `rocm_version()` reads
`$ROCM_PATH/.info/version` and writes it into `manifest.json` and `<arch>.SOURCE.md`.
With neither `ROCM_PATH` nor `ROCM_VERSION` set it records the literal
`"unknown"` rather than guessing — an unrecorded toolchain is better than a
wrong one, because a wrong one reads as verified.

### Generators run as modules

`generators/gen_rmsnorm.py` opens `from . import _flydsl_env as env`, so running
it as a script dies with `ImportError: attempted relative import with no known
parent package`. Invoke it from `flydsl/` as `python -m generators.gen_rmsnorm`.
`gen_descriptors.py` is a plain script and takes either form.

### Generators compile in parallel

Every generator compiles its objects in a pool of fresh worker processes
(`generators/_parallel.py`), each prepared as the generator's own process is; the
objects come back in table order and are checked, written and recorded serially, so
the bytes are a serial build's. `FLYDSL_GEN_JOBS` sets the worker count (default:
half the CPUs, since each worker holds a compile in memory; `1` compiles in the
generator's own process). On a 32-thread machine every op and arch regenerates in
about five minutes instead of twenty-five.

---

## 2. Verify the shipped objects reproduce

This writes nothing into the tree. It needs the content directories pulled
([README.md](README.md) *Fetching the objects*). It is the check that backs every claim this
directory makes about its own provenance.

Each target has its own ops; pick one row and set `ARCH` and `OPS` from it:

| `ARCH` | `OPS` | Objects |
|---|---|---|
| `gfx11-generic` | `rmsnorm rmsnorm_bwd sdpa_rdna sdpa_rdna_decode sdpa_dropout_mask sdpa_head_pad sdpa_bwd_prep sdpa_bwd_dsink_reduce sdpa_bwd_dkdv sdpa_bwd_dq` | 1,244 (90 + 63 + 364 + 116 + 1 + 1 + 66 + 3 + 296 + 244; `sdpa_bwd_dq` also writes 11 companions — 3 standalone `dbias_reduce`, 3 `tailzero`, 2 `tailzero_hv`, 3 `split_reduce` — and `sdpa_bwd_dkdv` writes 3 `split_reduce` companions, 14 companion `.hsaco` files on disk that the instance comparison below does not count) |
| `gfx12-generic` | `rmsnorm rmsnorm_bwd sdpa_rdna sdpa_rdna_decode sdpa_aiw sdpa_dropout_mask sdpa_head_pad sdpa_bwd_prep sdpa_bwd_dsink_reduce sdpa_bwd_dkdv sdpa_bwd_dq` | 1,544 (90 + 63 + 230 + 116 + 278 + 1 + 1 + 84 + 3 + 380 + 298; `sdpa_bwd_dq` also writes 11 companions and `sdpa_bwd_dkdv` writes 3 `split_reduce` companions, 14 companion `.hsaco` files on disk that the instance comparison below does not count) |
| `gfx950` | `rmsnorm rmsnorm_bwd sdpa_cdna sdpa_cdna_dualwave sdpa_cdna_decode sdpa_dropout_mask sdpa_head_pad sdpa_bwd_prep sdpa_bwd_dsink_reduce sdpa_bwd_dkdv sdpa_bwd_dq sdpa_bwd_merged` | 3,397 (90 + 63 + 352 + 60 + 44 + 1 + 1 + 108 + 3 + 1,383 + 958 + 334; `sdpa_bwd_dq` also writes 5 tail-zero companions — 3 `tailzero`, 2 `tailzero_hv` — and `sdpa_bwd_dkdv` writes 3 `split_reduce` companions, 8 companion `.hsaco` files on disk that the instance comparison below does not count) |
| `gfx942` | `rmsnorm rmsnorm_bwd sdpa_cdna sdpa_cdna_decode sdpa_dropout_mask sdpa_head_pad sdpa_bwd_prep sdpa_bwd_dsink_reduce sdpa_bwd_dkdv sdpa_bwd_dq sdpa_bwd_merged` | 1,236 (90 + 63 + 378 + 44 + 1 + 1 + 66 + 3 + 302 + 236 + 52; `sdpa_bwd_dq` also writes 11 companions — 3 standalone `dbias_reduce`, 3 `tailzero`, 2 `tailzero_hv`, 3 `split_reduce` — and `sdpa_bwd_dkdv` writes 3 `split_reduce` companions, 14 companion `.hsaco` files on disk that the instance comparison below does not count) |
| `gfx90a` | `rmsnorm rmsnorm_bwd sdpa_cdna sdpa_cdna_decode sdpa_dropout_mask sdpa_head_pad sdpa_bwd_prep sdpa_bwd_dsink_reduce sdpa_bwd_dkdv sdpa_bwd_dq sdpa_bwd_merged` | 1,223 (90 + 63 + 360 + 44 + 1 + 1 + 66 + 3 + 302 + 241 + 52; `sdpa_bwd_dq` also writes 11 companions — 3 standalone `dbias_reduce`, 3 `tailzero`, 2 `tailzero_hv`, 3 `split_reduce` — and `sdpa_bwd_dkdv` writes 3 `split_reduce` companions, 14 companion `.hsaco` files on disk that the instance comparison below does not count) |
`sdpa_bwd_dbias_reduce` ships no content (its kernel rides inside the dQ and merged objects), so no `OPS` list names it; its
generator only builds the standalone reduce pins that the S1 gates compare against.

`sdpa_bwd_dsink_reduce` (all 5 arches) ships its three objects (bf16, f16, fp32) in a content folder of its own, with no descriptors of its
own: they are the second launch (`dsink_reduce`) of the sink-twin prep rows (`sink=1`), which `gen_descriptors.py` packs as
`<arch>.sink.kdp.json` (dispatch `hipkernel.flydsl_sdpa_bwd_split.prep_sink.dispatch`). The prep manifest lists no companion for
them, so prep's objects, manifest and digest do not depend on this op. Its generator takes no reference directory, and its objects
must be the pins of the arch's reference CSV (`tests/data/sdpa_bwd_reference.csv`, `sdpa_bwd_gfx942_reference.csv`, `sdpa_bwd_gfx90a_reference.csv`, `sdpa_bwd_gfx11_reference.csv`, `sdpa_bwd_gfx12_reference.csv`).

`sdpa_bwd_tailzero` ships no content of its own either: its objects (gfx950, gfx11-generic, gfx12-generic, gfx942 and gfx90a, each f16, bf16, fp32) and its two
V-head objects (role `tailzero_hv`, one per arch; the f16 and bf16 entries name the same bytes; gfx11-generic, gfx12-generic, gfx942 and gfx90a list 11 companions in dQ and 3 `split_reduce` companions in dK/dV, while gfx950 lists 5 tail-zero companions in dQ and 3 `split_reduce` companions in dK/dV) are
companions built by the dQ generator and listed by the merged one (§3, *Companions*).

The f32-bias, 16-bit direct-bias dQ and split K/V head rows (79 on gfx950, 72 on gfx11-generic, gfx12-generic, gfx942 and gfx90a; gfx12-generic has no split K/V head variants above head dim 128) are ordinary rows of these ops: each is a sweep pin or ships under the
nondeterminism policy below. The rows with separate V heads (`u2`) are their own packs, `<arch>.u2.kdp.json` (dK-only and dV-only dK/dV) and
`<arch>.dq_u2.kdp.json` (V-head dQ), and the rows that store dB through a reduce are `<arch>.reduce.kdp.json` of dQ and merged, written by `gen_descriptors.py`; what they serve is in [COVERAGE.md §9.2](COVERAGE.md).

```bash
ARCH=gfx11-generic OPS="rmsnorm rmsnorm_bwd sdpa_rdna sdpa_rdna_decode sdpa_dropout_mask sdpa_head_pad sdpa_bwd_prep sdpa_bwd_dsink_reduce sdpa_bwd_dkdv sdpa_bwd_dq"
# gfx12-generic: ARCH=gfx12-generic, with sdpa_aiw after sdpa_rdna_decode in OPS

# The pins of the backward ops: the shipped objects the arch's reference CSV names, copied out of
# $CONTENT. The directory must not exist (the tool refuses to replace one), so a repeated run removes it first;
# the tool fails on a pin it can neither copy nor name by digest.
case "$OPS" in *sdpa_bwd_*)
  rm -rf "$REF_ROOT/$ARCH"
  $PY tools/sdpa_bwd_s1.py --from-content "$CONTENT" --arch $ARCH --reference-dir "$REF_ROOT/$ARCH" ;;
esac

# Compile into a scratch directory -- must be empty or nonexistent, since the
# generator writes files rather than clearing the directory, so an object left
# by an earlier run with a different instance list would survive and be compared.
for op in $OPS; do
  case $op in
    sdpa_bwd_prep|sdpa_bwd_dkdv|sdpa_bwd_dq|sdpa_bwd_merged)
      pins=(--reference-dir "$REF_ROOT/$ARCH" --stored-dir "$CONTENT") ;;
    *) pins=() ;;
  esac
  PYTHONDONTWRITEBYTECODE=1 \
    $PY -m generators.gen_$op --arch $ARCH --out-dir "$REGEN_OUT" "${pins[@]}"
done
```

The four `sdpa_bwd_{prep,dkdv,dq,merged}` generators exit 1 without `--reference-dir`, the
directory of the pinned `<hash>.hsaco` objects. They ship their own build, which
matches the pin byte for byte on every row but the rows of the nondeterministic list
(`tests/data/sdpa_bwd_nondeterministic.csv`, below) and the rows of `tests/data/sdpa_bwd_pinned_exceptions.csv`
(known-bad rebuilds, append-only): those ship a stored pin (for a combined row the combined object of the shipped content,
read through `--stored-dir`, the content root, below), and their `manifest.json` entry and the `Pinned objects`
table of `<arch>.SOURCE.md` say so. A row outside both lists that does not build, whose build is not its pin, or
whose build spills (R-MIR) or was not scanned, stops the run. The R-MIR policy on gfx950, gfx942 and gfx90a: a freshly built object is always
scanned and `not scanned` fails; `tools/rmir_known.csv` exempts no merged spec; a stored pin is recorded `not scanned` and ships only
when its row of the arch's reference CSV (`tests/data/sdpa_bwd_reference.csv`, `sdpa_bwd_gfx942_reference.csv`, `sdpa_bwd_gfx90a_reference.csv`) records the pin's own scan in `rmir_scan` (`clean`: a sweep scan whose dump build
is the pinned object, with no finding; `exception`: a row of `sdpa_bwd_pinned_exceptions.csv`), else the run stops; a nondeterministic pin that
is its own red rebuild stops the run; a pinned exception is covered by a device screen of the pin, cited in its `evidence`. The S1 tool
(`--from-content`, and the sweep mode that writes the column) takes a pin of those arches only with that record (on gfx942 and gfx90a the pin driver `tools/sdpa_bwd_pin_build.py` writes it beside each object). The detector reads gfx950, gfx942 and gfx90a MIR, so the generic arches are out of scope: a gfx11-generic or gfx12-generic
object has no R-MIR scan and is held to its pin byte for byte. The backward generators refuse an unrecorded ROCm
version, so `ROCM_PATH` must be set. Every other `OPS` entry takes no reference dir.

**The pins come from the tree.** A pin is a row of the arch's reference CSV (`tests/data/sdpa_bwd_reference.csv` for gfx950,
`tests/data/sdpa_bwd_gfx11_reference.csv` for gfx11-generic, `sdpa_bwd_gfx12_reference.csv` for gfx12-generic, `sdpa_bwd_gfx942_reference.csv`, `sdpa_bwd_gfx90a_reference.csv`): Spec hash, Spec key, the sha256 of the pinned object and its resource row.
The shipped content holds the object of every pin but two kinds, because a shipped pin row *is* its pin: the main kernel of a combined
object (a dB-storing bias row; the shipped object also carries the dBias reduce) and gfx950's standalone reduce kernels (on gfx942 and gfx90a only the combined fp32 dQ rows). `tools/sdpa_bwd_s1.py
--from-content "$CONTENT" --arch $ARCH --reference-dir <new dir>` copies each pin's object out of the content by sha256 and verifies it. For
the two exceptions, `tests/data/sdpa_bwd_pin_functions.csv` records the sha256 of the pin's function bytes, which the per-kernel gate and
`tools/sdpa_bwd_compare.py` read in place of the object. The tool fails on any other pin without an object. The same S1 tool also has a
sweep mode (`--sweep-repo`, `--selection`) for authoring a new catalogue. That step needs an AMD-internal sweep repository that this
repository does not include and is not publicly reproducible; it writes the `_instances.py` tables, the reference CSVs and the digest file this tree holds.
Regenerating the shipped pins is the public path above and needs none of it. A gfx11-generic or gfx12-generic object is not gated like a gfx950 one: it must be its pin byte for byte (a row of the nondeterministic list ships its pin), with no exception rows; the dQ generator also writes the 11 companions of its manifest (3 standalone dBias reduce, 5 tail-zero, and 3 `split_reduce` objects), and the dK/dV generator writes its 3 `split_reduce` companions.

`tools/sdpa_bwd_tables_from_sweep.py` installs a pruned catalogue: a pin whose object another pin of the same arch and op also pins, with a Spec equal apart from `floor` and a served head-dim range that contains its own, is not installed (equal ranges keep the smaller hash). The tables and the reference CSV hold the pins that remain, and the tool prints the dropped rows. The tool installs no nondeterministic list.

**Tree-built pins.** A row added in this tree, with no sweep object, is pinned by its own build: build it in N = 8 fresh processes at the regeneration conditions
(`FLYDSL_GEN_JOBS=28`; all builds must agree on the object, the main-function digest, the resource row and a clean R-MIR scan), write one row per object (`hash`, `spec`, the object's `sha256`, the main kernel's resource row,
`rmir_scan` `clean` and, for a combined object, its main-function `function_sha256`) and run `python tools/sdpa_bwd_tables_from_sweep.py --tree-pins <file>`. The tool adds the rows to the installed pins and writes the table block, the reference CSV and
`tests/data/sdpa_bwd_pin_functions.csv` together; none is edited by hand. The reference `sha256` of a tree-built combined row is the combined object's, and `sdpa_bwd_s1.py --from-content` names such a pin by its function digest rather than copying the object.
A row that builds differently across the sample is a nondeterministic row: list it by the policy above before it ships.

**Nondeterministic builds & pinned exceptions.** Both `tests/data/sdpa_bwd_nondeterministic.csv`
and `tests/data/sdpa_bwd_pinned_exceptions.csv` currently hold **0 rows**: all 5,498 backward pins
across all 5 arches build deterministically across 2× fresh-process sweeps, and all 4,118 CDNA pins
(`gfx950`, `gfx942`, `gfx90a`) record `rmir_scan == clean`. Both tables and their schema/gate hooks
remain active in `generators/_sdpa_bwd_nondet.py` and `generators/_sdpa_bwd_cdna_build.py` so any
future nondeterministic row or R-MIR finding fails loudly unless explicitly recorded. To refresh all
5 reference CSVs, `tests/data/sdpa_bwd_pin_functions.csv`, `sdpa_bwd_nondeterministic.csv`, and
`--reference-dir` from 2× `tools/sdpa_bwd_pin_build.py` sweeps, run
`python tools/sdpa_bwd_refresh_tables.py`. To classify binary deltas across regenerated trees by
`.text` machine code and `amdhsa` metadata (T0/T1/T2), run `python tools/flydsl_binary_diff.py`.
Then compare every object against the manifests the tree ships:

```bash
CONTENT=$CONTENT ARCH=$ARCH OPS="$OPS" $PY - <<'PY'
import hashlib, json, os, pathlib, sys

bad = total = 0
arch = os.environ["ARCH"]
for op in os.environ["OPS"].split():
    manifest = json.loads((pathlib.Path(os.environ["CONTENT"]) / f"{op}/{arch}/manifest.json").read_text())
    regen = pathlib.Path(os.environ["REGEN_OUT"]) / f"{op}/{arch}"
    for instance in manifest["instances"]:
        total += 1
        obj = regen / instance["file"]
        digest = hashlib.sha256(obj.read_bytes()).hexdigest() if obj.is_file() else "<missing>"
        if digest != instance["sha256"]:
            print(f"DIFFERS {op}/{instance['name']}\n  manifest {instance['sha256']}\n  regen    {digest}")
            bad += 1
print(f"{total - bad}/{total} byte-identical")
sys.exit(1 if bad else 0)
PY
```

The manifests and the provenance record must also come out identical:

```bash
for op in $OPS; do
  diff "$CONTENT/$op/$ARCH/manifest.json" "$REGEN_OUT/$op/$ARCH/manifest.json"
  diff "$CONTENT/$op/$ARCH.SOURCE.md"     "$REGEN_OUT/$op/$ARCH.SOURCE.md"
done
```

Expected, and the state of the tree as committed: every object byte-identical -- the
table's count for each target -- and every diff empty.

`manifest.json` agreeing is the stronger of the two checks — it carries the
`toolchain` block, so an identical manifest means the *recorded* toolchain and
the *actual* one are the same. Matching objects under a mismatched manifest
would mean the record is wrong.

### Re-run this after any bulk reformat of `kernels_src/`

The repo's `black` hook rewrites the vendored sources, and that is accepted; the
reformat was verified codegen-neutral by exactly the procedure above. The
checked-in binaries and their manifest are only trustworthy while that holds, so
the verification is the thing that keeps the acceptance honest.

---

## 3. Regenerate for real

Only when the kernels actually change: a `kernels_src/` edit, a new instance row,
a new arch, a deliberate toolchain bump.

```bash
# (1) Compile. Writes $CONTENT/<op>/<arch>/*.hsaco + manifest.json, and
#     $CONTENT/<op>/<arch>.SOURCE.md
#     for each op. The SDPA kernels carry the gfx11 (RDNA3 / RDNA3.5) and gfx12
#     (RDNA4) WMMA ABIs; gen_sdpa_rdna refuses any other arch before compiling.
for ARCH in gfx11-generic gfx12-generic; do
  $PY -m generators.gen_rmsnorm --arch $ARCH
  $PY -m generators.gen_rmsnorm_bwd --arch $ARCH
  $PY -m generators.gen_sdpa_rdna --arch $ARCH
  $PY -m generators.gen_sdpa_rdna_decode --arch $ARCH
  # AOTriton's gfx1201 kernel, its own engine (gfx12-generic only).
  [ $ARCH = gfx12-generic ] && $PY -m generators.gen_sdpa_aiw --arch $ARCH
  # The RNG dump's keep-mask writer (COVERAGE.md §5.10), one object per target.
  $PY -m generators.gen_sdpa_dropout_mask --arch $ARCH
  # The head-dim padding copy (COVERAGE.md §7.12), one object per target.
  $PY -m generators.gen_sdpa_head_pad --arch $ARCH

  # (2) Descriptors. Every field is derived from the manifest and the objects it
  #     names, so a descriptor cannot disagree with the object it describes.
  $PY gen_descriptors.py --arch $ARCH

  # (3) Verify the set. This is the same invocation the build runs before packing.
  $PY gen_descriptors.py --arch $ARCH --check
done

# The CDNA SDPA kernels are MFMA code, built per arch, one engine per kernel family:
# FlyDSL's generic kernel (every arch), its dual-wave kernel (gfx950 only; the
# generator builds nothing for gfx942 or gfx90a) and the generic kernel's split-KV decode
# objects. Each refuses any other arch before compiling. RMSNorm builds for every arch.
for ARCH in gfx950 gfx942 gfx90a; do
  $PY -m generators.gen_rmsnorm --arch $ARCH
  $PY -m generators.gen_rmsnorm_bwd --arch $ARCH
  $PY -m generators.gen_sdpa_cdna --arch $ARCH
  $PY -m generators.gen_sdpa_cdna_dualwave --arch $ARCH
  $PY -m generators.gen_sdpa_cdna_decode --arch $ARCH
  $PY -m generators.gen_sdpa_dropout_mask --arch $ARCH
  $PY -m generators.gen_sdpa_head_pad --arch $ARCH
  $PY gen_descriptors.py --arch $ARCH
  $PY gen_descriptors.py --arch $ARCH --check
done

# (4) No transcendental result read by the very next VALU op on gfx942/gfx950: the
#     backend adds the wait state for its own instructions but not for inline asm, so
#     a finding is an inline-asm hazard (CDNA kernel modification 46). Exit 1 on one.
$PY tools/check_trans_hazards.py --content-dir $CONTENT
```

The SDPA backward ops (prep, dK/dV, dQ and, on CDNA, merged) use `ROCM_PATH` (5-arch backward objects regenerated under ROCm 10.4.0; `gfx1250` manifests record 10.2.0)
and take the arch's pinned-object dir (built from the content before it moves, as §2 does). A generator writes
`<op>/<arch>/` under `--out-dir` and requires that directory to be empty, so move the old content aside to `$STORED` (`dvc checkout`
restores it). Full worker counts (`FLYDSL_GEN_JOBS`) work cleanly across all ops including `gfx950` dQ.
A catalogue change (a new or repinned row) has no shipped object to copy: the maintainers compose it with the S1 tool's sweep mode (§2), whose `--reference-dir` then replaces the `$REFERENCE_DIR` below.

```bash
STORED=$(mktemp -d)   # keep it until the regenerated content is committed
for ARCH in gfx950 gfx11-generic gfx12-generic gfx90a gfx942; do
  case $ARCH in
    gfx950|gfx942|gfx90a)        OPS="sdpa_bwd_prep sdpa_bwd_dkdv sdpa_bwd_dq sdpa_bwd_merged" ;;
    gfx11-generic|gfx12-generic) OPS="sdpa_bwd_prep sdpa_bwd_dkdv sdpa_bwd_dq" ;;
  esac
  REFERENCE_DIR=$(mktemp -d)/$ARCH   # a fresh path: the S1 tool refuses an existing directory, and §2 already built $REF_ROOT/$ARCH
  $PY tools/sdpa_bwd_s1.py --from-content "$CONTENT" --arch $ARCH --reference-dir "$REFERENCE_DIR"   # before the content moves
  for op in $OPS; do
    mkdir -p "$STORED/$op"; mv "$CONTENT/$op/$ARCH" "$STORED/$op/$ARCH"   # the run needs an empty output directory
    PYTHONDONTWRITEBYTECODE=1 \
      $PY -m generators.gen_$op --arch $ARCH --out-dir "$CONTENT" --reference-dir "$REFERENCE_DIR" --stored-dir "$STORED"
  done
  $PY gen_descriptors.py --arch $ARCH --check
done
```

**The dSink reduce** (all 5 arches). The three `sdpa_bwd_dsink_reduce` objects per arch are built by their own generator, which takes no reference
directory and no `--stored-dir`, into a content folder of their own; `gen_descriptors.py` then names them from the prep sink-twin rows.
Rebuilding them restamps only that op, never `sdpa_bwd_prep`. Run it before `gen_descriptors.py`, which refuses a sink-twin prep row
whose dtype has no object:

```bash
mv "$CONTENT/sdpa_bwd_dsink_reduce/$ARCH" "$STORED/sdpa_bwd_dsink_reduce-$ARCH" 2>/dev/null || true   # the run needs an empty output directory
PYTHONDONTWRITEBYTECODE=1 $PY -m generators.gen_sdpa_bwd_dsink_reduce --arch "$ARCH" --out-dir "$CONTENT"
```

**Companions.** A dQ or merged row launches a tail-zero object after its gradient launches when the graph has a
`padding_mask` (`generators/gen_sdpa_bwd_tailzero.py`; the kernels are `fmha_bwd_tailzero_gfx950.py` and
`fmha_bwd_tailzero_gfx11.py`). The dQ generator builds the objects through
`gen_sdpa_bwd_tailzero.companion_entries(arch, folder)` and lists them under `companions` in the dQ manifest; the merged
generator builds nothing and lists the dQ manifest's entries (it stops if they or their objects are missing or altered), so
**generate `sdpa_bwd_dq` before `sdpa_bwd_merged`** into the same content root (the `OPS` order above does); the
`spec` of an entry is `<role>,<dtype>` (`tailzero,f16`, with `;arch=gfx11-generic` or `;arch=gfx12-generic` on the generic arches), and
`gen_descriptors.py` keys companions by `(dtype, role)`. Each tail-zero object is kept once, in the dQ arch folder (gfx11-generic, gfx12-generic, gfx942 and gfx90a dQ hold `dbias_reduce`, `tailzero`, and `split_reduce` companions — with the 16-bit tail-zero objects on gfx942/gfx90a built from the gfx11 kernel and the fp32 one from the gfx950 kernel — while gfx950 dQ holds `tailzero` only, and `sdpa_bwd_dkdv` holds its 3 `split_reduce` companions on all 5 arches); the merged manifest's `tailzero.file`
points to `../../sdpa_bwd_dq/<arch>/<file>` (for `gfx950`, `gfx942`, and `gfx90a`) and the packer deduplicates by resolved path. A gfx950 row, and a gfx942/gfx90a `combined` fp32 row, that names a
`reduce_symbol` has no reduce companion: its `dbias_reduce` entry names the row's own object and that symbol. The
launch-name sets of the rows follow: dQ `{dq, tailzero}`, dB-storing dQ `{dq, dbias_reduce, tailzero}` (the `reduce`
pack), merged `{merged, tailzero}`, dB-storing merged `{merged, dbias_reduce, tailzero}` (its `reduce` pack);
`gen_descriptors.py` refuses a dQ or merged row whose dtype has no tail-zero companion.

A V-head tail-zero object (`tailzero_hv,<dtype>`, built by the same call) launches after a V-head dQ row (`u2=dq`) instead of the standard one.

A tail-zero object has no pin. Its provenance is the generator: each object is built twice in fresh processes and the two
builds must be byte-identical, the kernarg layout must be `PARAMS`, and on every arch but the generic ones (gfx11-generic, gfx12-generic: scan-only, no R-MIR gate) the R-MIR scan must be clean; the
resource row is recorded in the companion entry. The pin steps above (reference rows, pin
exceptions) apply to every other object and are skipped for tail-zero rows. To build the tail-zero objects alone, for inspection:

```bash
PYTHONDONTWRITEBYTECODE=1 \
  $PY -m generators.gen_sdpa_bwd_tailzero --arch gfx950 --out-dir "$SCRATCH"   # also gfx11-generic, gfx12-generic
```

**Packed tile.** `gen_descriptors.py` writes the resolved `block_q` of every packed (`gqa_pack` 1) dK/dV and merged row into
its KMD and KDP and refuses a row whose value is missing or above `PACK_MAX_BLOCK_Q`, which it reads from
`FlydslSdpaBwdNativeShared.hpp`. The generators write the resolved tile into the row knobs; a tile above the bound is a
change of the bound and of the engines' packed-span proof, not of a table.

The CDNA kernels take FlyDSL's `fx.Tensor` arguments, so the CDNA generators trace
each from torch `meta` tensors -- shapes and strides with no storage. No GPU is
touched, and the object is identical to one traced from device tensors, because
every tensor is lowered with a dynamic layout.

**Why `gfx11-generic`.** It is an LLVM *generic* target: one object set that the
loader accepts on every RDNA3 and RDNA3.5 part -- gfx1100, gfx1101, gfx1102,
gfx1103, gfx1150, gfx1151, gfx1152 and gfx1153 (`generators/arch_families.json`;
gfx1170/gfx1171 belong to `gfx11-7-generic` and are not covered). The
descriptors list all eight, and the packer copies the same bytes into each of
those arches' shards, so every device finds them under its own name with no
runtime support for generic names. It needs code object v6 and ROCm 6.4 or
later at load time.

FlyDSL 0.6.0 rejects generic target names in `amdgpu_triple` and truncates them at
the hyphen before MLIR's `convert-gpu-to-rocdl` `chipset=` option, so `prepare()`
installs `generators/_generic_targets.py`, a shim pinned to `0.6.0` that patches
`RocmBackend.detect_target`, `rocm.amdgpu_triple`, and `RocmBackend._pipeline_parts`
to pass the family's lowest member (`gfx1100`) as `chipset=` while building and
stamping the object for `gfx11-generic`. The manifest's toolchain block records it
(`generic_target_shim`). On `gfx11-generic`, `gen_sdpa_rdna` uses
`amdgpu-sched-strategy=iterative-ilp` on `head_dim == 128` non-causal
`block_m == 64` rows, keeps default LLVM options on `bf16`
`head_dim_max == 128` `has_bias` rows, and sets
`amdgpu-use-amdgpu-trackers=True` on the remaining rows (fitting all 352
objects with 0 VGPR spills); `gen_sdpa_rdna_decode` uses
`amdgpu-use-amdgpu-trackers=True` on `head_dim_max == 512` rows only.

**`gfx12-generic`** (gfx1200, gfx1201) works the same way, with one more step.
FlyDSL 0.6.0's own arch checks classify RDNA by name prefix (`gfx120`), which
the generic name fails: told `gfx12-generic` it picks no WMMA atom and CDNA
buffer-descriptor flags -- silently, for RMSNorm. The family's row in
`arch_families.json` therefore names a `flydsl_gpu_arch` (gfx1200) that
`prepare()` gives `FLYDSL_GPU_ARCH`, while the compiled target stays
`gfx12-generic`; `prepare()` refuses a build whose checks would not see RDNA.
The kernels pick their WMMA operand layout from that same arch (attention-kernel
modification 17). `gen_sdpa_aiw` adds `amdgpu-use-amdgpu-trackers=True` on exact
`head_dim == 256` bias objects.

A concrete gfx11 or gfx120x arch still works (`--arch gfx1151`) if a part ever
needs its own objects; its directory then ships only to that arch.

Steps 1 and 2 are per-arch and **one arch per invocation** — FlyDSL reads
`FLYDSL_GPU_ARCH` from the environment at compile time, so a multi-arch run could
file an object under a name it was not built for. The generator additionally re-reads
each object's own `amdhsa.target` and refuses a mismatch, and for a generic target
checks the ELF header carries the generic machine too.

The objects, the manifest, the KDP, `<arch>.SOURCE.md` and the op's descriptors are
**one unit**, committed in one change. The `<op>/<arch>/` directory is a DVC output,
so re-record it and upload it to the `ingestor` remote before committing, from the
repository root (`dvc push` needs write credentials, set with
`dvc remote modify --local ingestor ...`; reads are anonymous):

```bash
dvc add  $CONTENT/<op>/<arch>                    # rewrites <op>/<arch>.dvc with the new content hash
dvc push -r ingestor $CONTENT/<op>/<arch>.dvc    # uploads the directory
git add  $CONTENT/<op>/<arch>.dvc $CONTENT/<op>/<arch>.SOURCE.md $CONTENT/<op>/*.json
```

A new `<op>/<arch>/` needs the same `dvc add`, which also lists the directory in
`<op>/.gitignore`, and then `printf '  remote: ingestor\n' >> $CONTENT/<op>/<arch>.dvc`
so a bare pull finds it. Push before the PR goes up: CI pulls by the hash in the
sidecar, and a sidecar whose content was never pushed fails every pull.

They must agree: the build's `--check` fails on a descriptor that disagrees
with its manifest, on an object whose bytes no longer match the SHA256 its
manifest records, and on one built for a processor other than its directory's.
The shared packer itself checks neither bytes nor target; that is why `--check`
runs before every pack.

### Packing

Packing is a **build step**, done by the provider's shared packer
(`descriptor-packaging/`) over the whole production root, FlyDSL bundle
included; the archive is not committed. To check it, build the product pack and
look in the staged shard:

```bash
cmake --build build --target hkp_packaging_product
ls build/lib/hipdnn_plugins/engines/arch_content/hip-kernel-provider/gfx1151/kpack/
```

Every producer's objects for an arch share that one
`hip_kernel_provider_<arch>.kpack`, and the `gfx11-generic` objects land in the
shard of every member arch the build packs for. The packer reads the argument
signature out of the object itself, so the descriptors never carry a
hand-written one. After the pack, the build runs `tools/check_shards.py`
(target `flydsl_shard_check`): every packed arch's shard must hold one shipped
UKD per checked-in object, inline in its target's KDP, packed from that object and carrying its SHA256.

---

## 4. When the bytes differ

Work through these in order; the first three are environment, the last is a real
change.

1. **`flydsl` version.** `assert_flydsl_version()` hard-fails on anything other
   than the pin, naming this file. If you hit that error, you have the wrong
   wheel — installing the pinned one is the fix, *not* editing `FLYDSL_VERSION`.
2. **ROCm version.** Not asserted, only recorded — so this one fails silently
   into the manifest diff rather than loudly. FlyDSL's own release notes and this
   tree's Flash2 precedent both record ~1.4× performance swings from the ROCm
   version alone on identical source, so a ROCm delta is a real difference in
   what ships, not noise. Check the `toolchain` block in the manifest diff first.
3. **`kernels_src/` drift.** Either a local edit, or an upstream re-vendor that
   did not update the pins. `tools/diff_upstream.py` answers this against an
   upstream checkout.
4. **A genuine kernel change.** Then the new bytes are the point: regenerate per
   §3, `dvc add` and `dvc push` the directory, commit its sidecar + `<arch>.SOURCE.md` +
   descriptors in one change, and
   say in the message what moved. A regenerated object committed as a refresh
   reviews as a no-op diff while changing what every user runs.

Bumping a pin is a deliberate act with a cost attached: `FLYDSL_VERSION` is
per-provider, not per-arch, so changing it obliges regenerating **every** target
under `$CONTENT/<op>/`. Leaving one behind ships a tree whose `<arch>.SOURCE.md` files disagree
about which compiler built it.

---

## 5. Checking the vendored sources against upstream

`kernels_src/` is a vendored copy of 27 kernel modules from three upstreams.
Eighteen come from FlyDSL; the RDNA attention kernel comes from AITER, which carries
FlyDSL kernels upstream FlyDSL does not; and eight come from AOTriton: the RDNA4 attention package
(`attention_rdna4/`, six modules) and two SDPA backward modules
(`attention_bwd_cdna/fmha_{common,abi}_gfx1201.py`; the gfx11 kernels import the first). The other files of
`attention_bwd_cdna/` are written for this provider and say `Not vendored` in their headers. Deliberate modifications are
recorded beside the code: `kernels_src/kernels/norm/rmsnorm_kernel.py` (four),
`kernels_src/kernels/norm/rmsnorm_bwd_kernel.py` (two) and
`kernels_src/kernels/attention_rdna/flash_attn_func_rdna.py` (sixteen — the gfx11
port and the runtime arguments that let a few objects cover many shapes) in their
own headers, the RDNA4 package's in `kernels_src/kernels/attention_rdna4/README.md`, and the
CDNA attention files' in `kernels_src/kernels/attention_cdna/README.md`.
A modified file's header also names the upstream and path it came from -- the renamed
`attention_rdna/` and `attention_cdna/` packages both map back to upstream's
`kernels/attention/`; the modules of `attention_rdna4/` carry none and inherit their
package's, which names AOTriton's flat `modules/flash/flyc/` directory, while the
two `attention_bwd_cdna/` modules carry their own block naming that directory's file -- and the tool
reads that header to decide what to diff it against. A file with no provenance header
(the unmodified FlyDSL modules carry only FlyDSL's SPDX and copyright lines) is diffed
against the same relative path in the FlyDSL checkout. The FlyDSL and AITER commits are
pinned in `generators/_flydsl_env.py`. To see what has drifted:

```bash
python3 tools/diff_upstream.py --upstream /path/to/FlyDSL --aiter /path/to/aiter \
    --aotriton /path/to/aotriton --commit
```

Expected against the pinned checkouts, and the state of the tree as committed:

```
FlyDSL (v0.3.4.1-19-g89ad52f) at the pinned commit 89ad52fbbb9e
AITER at the pinned commit 8253efc40595
AOTriton at the pinned commit b5e8cfb909e5
=== kernels/attention_bwd_cdna/fmha_abi_gfx1201.py
  …
=== kernels/attention_bwd_cdna/fmha_common_gfx1201.py
  …
=== kernels/attention_cdna/__init__.py
  …
=== kernels/attention_cdna/flash_attn_generic.py
  …
=== kernels/attention_cdna/flash_attn_gfx950.py
  …
=== kernels/attention_cdna/flash_attn_utils.py
  …
=== kernels/attention_rdna/__init__.py
  …
=== kernels/attention_rdna/flash_attn_func_rdna.py
  …
=== kernels/attention_rdna4/flash_attn_func_gfx1201_aiw.py
  …
=== kernels/attention_rdna4/flyc_polyfill.py
  …
=== kernels/attention_rdna4/fmha_abi_gfx1201.py
  …
=== kernels/attention_rdna4/fmha_common_gfx1201.py
  …
=== kernels/attention_rdna4/fmha_tuning_gfx1201.py
  …
=== kernels/norm/rmsnorm_bwd_kernel.py
  …
=== kernels/norm/rmsnorm_kernel.py
  …
12/27 vendored files identical to upstream after normalization; 15 differ, 0 absent upstream, 0 not compared
```

Without `--aiter` or `--aotriton`, that upstream's files are reported as not compared
rather than as absent. The RDNA4 package's `__init__.py` is this tree's own (upstream's
directory has none) and is not compared. The differing files are the point of the
tool, not a failure — read each one's hunks against its recorded modifications. Every
one of them differs at least by the provenance header it carries, or in
`attention_rdna4/` by the package imports of its modification 0; the two `__init__.py` files differ by nothing
else. Anything those records do not account for is drift: either a local edit nobody
wrote down, or an upstream re-vendor that did not update the pins in
`generators/_flydsl_env.py` (AOTriton's commit is recorded in its package's
`__init__.py`, since no generator reads it). Exit status reports whether the
comparison held together, not whether files matched: non-zero means a vendored file
had **no upstream counterpart**, i.e. this is not the checkout the tree was taken from
and no hunk can be trusted.

It **normalizes both sides with `black` before diffing**. This is a requirement,
not a nicety: the repo's hook reformats our copy, so an un-normalized diff shows
a whole-file delta on every vendored file and the real semantic drift is
invisible inside it. The tool refuses to run if `black` is unavailable rather
than producing that diff. It needs no flydsl and no GPU — any Python 3.10+ with
`black` on `PATH` (or importable as `python -m black`) will do, which is why the
command above is not `$PY`.

Pass `--commit` to assert the checkout sits at the pinned commit. Without it the
tool warns with the actual `HEAD` and continues, since comparing against a
*different* commit is sometimes exactly what you want — it shows what upstream
has done since — but then the hunks mix local modifications with upstream's own
movement and cannot be read as drift.

## 6. gfx1250 forward and its helpers

The concrete forward, decode, and backward generators use **FlyDSL 0.6.0**
from the [v0.6.0 publisher build](https://github.com/ROCm/FlyDSL/actions/runs/47851022600)
at `4b731f028904bddde98674080d710e089670a66b`, on Linux x86-64 with
CPython 3.12 and CPU PyTorch 2.15.0. The `cp312` wheel SHA256 is
`d4871331f6254e4b12402168f2f62189558bd703841432f769ae3e8505bf2359`.
Use that wheel, whether downloaded from the publisher artifact or installed
from a mirror; do not reuse an editable compiler or a same-version rebuild.
Only AMD clang-backed backward schedules need the external device compiler.
No GPU or Python runtime is needed by the installed provider.

```bash
python3.12 -m venv /path/to/gfx1250-venv
PY=/path/to/gfx1250-venv/bin/python
echo "d4871331f6254e4b12402168f2f62189558bd703841432f769ae3e8505bf2359  $FLYDSL_WHEEL" | sha256sum -c -
"$PY" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
"$PY" -m pip install "$FLYDSL_WHEEL" numpy msgpack zstandard
export ROCM_PATH="$DEVICE_CODEGEN_ROCM"
unset ROCM_VERSION
```

Use the ROCm 10.3.0 SDK for the `.info/version` marker and pinned backward
device compiler. FlyDSL uses its bundled LLD for the other objects. The
generator rejects an explicit `ROCM_VERSION` that conflicts with the SDK
marker and verifies every hashed file in the installed wheel against its
RECORD before writing compiler provenance.

From this directory, with `CONTENT` as in §1:

```bash
export FLYDSL_GEN_JOBS=8
$PY -m generators.gen_sdpa_gfx1250 --arch gfx1250 --out-dir "$CONTENT"
$PY -m generators.gen_sdpa_gfx1250_prefill --arch gfx1250 --out-dir "$CONTENT"
$PY -m generators.gen_sdpa_head_pad --arch gfx1250 --out-dir "$CONTENT"
$PY -m generators.gen_sdpa_dropout_mask --arch gfx1250 --out-dir "$CONTENT"
$PY gen_descriptors.py --arch gfx1250
$PY gen_descriptors.py --arch gfx1250 --check
```

The two concrete split-KV decode objects use the same toolchain, but reuse the
`hipkernel:flydsl_sdpa_rdna_decode` engine and its existing 312/128-byte main/merge
ABI. To regenerate just this pack and check its descriptor, use a temporary
content root so that unrelated packs are not rewritten:

```bash
DECODE_OUT=$(mktemp -d)
$PY -m generators.gen_sdpa_rdna_decode_gfx1250 --arch gfx1250 --out-dir "$DECODE_OUT"
$PY gen_descriptors.py --arch gfx1250 --content-dir "$DECODE_OUT"
$PY gen_descriptors.py --arch gfx1250 --content-dir "$DECODE_OUT" --check
```

Use `sdpa_rdna_decode/gfx1250/` from this output (and its sibling `gfx1250.SOURCE.md`)
with the existing decode engine descriptors. The host restricts this
pack to plain dense BF16 decode (`Sq=1`, equal widths of 128 or 256, one
GQA group of at most 16 query heads per KV head, and 512–32768 keys in multiples of
128). The receipt-derived split policy counts batch/head/column workgroups and
chooses 1–32 power-of-two splits under a 64 MiB cap. A single split launches no
merge and needs no scratch.

The main objects retain the canonical RDNA47 (328-byte) and fast50
(352-byte) argument layouts. The performance kernel derives reverse-grid
geometry and head bounds from explicit arguments, avoiding trailing implicit
launch arguments. All objects are checked for concrete gfx1250 ELF identity,
wave32, block geometry and LDS limits before being written.

After regeneration, update the five forward `gfx1250.dvc` pointers as in §3,
retaining `remote: ingestor`. Code objects, manifests and KDPs belong in DVC;
per-op descriptors and generated `gfx1250.SOURCE.md` files remain in Git.
Publishing to the shared remote is a separate approved action, not part of
compiling or recording a local artifact set.

Build the provider with `HIPDNN_ENABLE_KERNEL_INGESTOR=ON`,
`HIPKERNELPROVIDER_ENABLE_FLYDSL=ON`, `HIPDNN_ENABLE_SDPA=ON` and
`GPU_TARGETS=gfx1250`. The shared packer stages the objects; the ordinary
build does not invoke this compiler. Run the gfx1250 native dispatch and
production-catalog suites and the engine-pinned external SDPA lanes.
The census binary needs the production gfx1250 shard as its explicit
`HIPDNN_DESCRIPTOR_DIR`, as its registered CTest entries provide.

### Concrete gfx1250 backward: split, direct and Q1 decode

Generate the three split slots, their companions, and the two-launch Q1
decode pack together with the same FlyDSL 0.6.0 environment.
`--out-root` must name a new directory. `DEVICE_CODEGEN_ROCM` is the ROCm SDK
with AMD clang from LLVM revision `d196b6e0be625ae654e4d7e06bbeba0e380b51f4`.

```bash
$PY -m generators.gen_sdpa_gfx1250_bwd --arch gfx1250 \
  --device-codegen-rocm "$DEVICE_CODEGEN_ROCM" --out-root "$GFX1250_BWD_FLYDSL"
```

The generator validates concrete ELF targets, launch geometry, and kernarg
signatures. It writes `FlyDSL/sdpa_bwd_{prep,dkdv,dq,decode}/gfx1250/`, including
manifests, and checks the generated descriptors before returning. Materialize
those four `gfx1250/` directories under the standard `$CONTENT` root. Track
the generated descriptors under `sdpa_bwd_split_gfx1250/`,
`sdpa_bwd_decode/`, `sdpa_bwd_direct/`, and `sdpa_bwd_selective/` in Git
and the four payload directories in DVC.

Build and install with `HIPKERNELPROVIDER_ENABLE_FLYDSL=ON`,
`HIPDNN_ENABLE_KERNEL_INGESTOR=ON`, `HIPDNN_ENABLE_SDPA=ON`, and
`GPU_TARGETS=gfx1250`. The ordinary build packages
the generated objects; it does not run FlyDSL. Run `flydsl_shard_check` and
the CTest entries matching `^hip-kernel-provider-hkp-census-gfx1250-TestFlydslSdpa`
against the packed shard. The split-pack census checks the concrete width
bands; the gfx12-generic wide-rung census belongs on gfx1200/gfx1201.
On device, explicitly exercise `hipkernel:flydsl_sdpa_bwd_split`,
`hipkernel:flydsl_sdpa_bwd_selective`, `hipkernel:flydsl_sdpa_bwd_direct`,
and `hipkernel:flydsl_sdpa_bwd_decode`. For a separate default-dispatch run,
do not pin the engine or filter the provider's ranked list. Check the selected
engine and stage IDs in the receipts.
Decode uses a single RFC 0021 slot with `producer` and `merge` launches.
Its partial dQ plane is slot scratch, not shared workspace. A saved plan
embeds both objects and restores them without reranking the catalog.
The padded B4/H9 Q1/K147 MHA rows serve FP16 and BF16, plain and
top-left causal, with equal head widths from 1 through 128. The
exact D59/D111 rows retain their original ABI and priority. Runtime-width
rows pass the physical width to both launches and pad only the FP32
partial pitch to a multiple of 32. The producer reads Q/K length
pointers; the merge stores only physical columns. Plain rows use 37
partial tiles and causal rows use 10. Neither stage allocates head-pack
buffers. The original dense decode rows are unchanged.

The separate direct engine handles the qualified dense multi-query D59,
D111 and D203 tight-pitch layouts. Its ordered dK/dV and dQ slots read
natural-log Stats in place, normalize an empty row's `-inf` to `+inf`,
and recompute FP32 Delta from saved O and dO. It has no prep slot,
repack or shared workspace. Packed split remains the preferred route
when its workspace fits.

FP32 WMMA keeps the intermediates and gradient accumulation in FP32.
Runtime-width rows zero-fill out-of-range tile elements and reduce
top-left causal diagonals with explicit visibility. They rank behind
established compatible schedules. The qualified D203 GQA producer
uses one private FP32 partial per query head; the merge runs in fixed
head order and is generated by `DEVICE_CODEGEN_ROCM`. The split slot
accounts for both partial planes in the workspace cap and saved plan.

The guarded long-causal BF16 D128 rows retain the padded incumbents and add
exact Q32/BK64 dK/dV and M64/N32 dQ objects. These rows enable
`ds_load_tr16_b128` and the +8 Q/dO or K LDS pitch. The dQ schedule
loads full K/V tiles before the LDS reuse barrier but keeps masked tiles
on the incumbent staging order. V pitch and BF16 residual compensation
are unchanged. Policy `bwd_policy=1` retains the original
packed BF16 D128 causal GQA crossover at S32704/S32768 and also serves
measured packed MHA, GQA, prefix, and finite-window regimes. Each stage
has its own geometry predicate; an unsupported stage keeps its incumbent.
Policy 56 adds three-slot native TDM lookahead for BF16 D128 B2
H64/Hkv8 S32768 plain and causal. The plain B1 H40 S75600 route uses
only the ring dQ. The producer requires full query tiles; dQ uses the
ring only on full, aligned, unmasked K/V tiles. The slots keep the
incumbent ABI and workspace.
Policy 57 selects four-wave M64/N32 dQ for packed BF16 D192 Q/K and
D128 V/O in the qualified batch-two MHA cohort. It stages only the
physical V width and removes the cross-shard score exchange. Plain
H64 uses two TDM slots; top-left causal H128 uses cooperative loads.
The split plan retains its existing prep, producer and workspace.
Policy 2 is the two-launch C2 row, restricted to B1, Hkv=Hv=4,
Hq=24–40 in multiples of four, and square S2048–4096, subject to the
33 MiB total cap. Policy 3 emits the scoped unsplit fallback and dQ.
Policies 6 and 7 generate C3 and C4 producer/merge pairs. Both serve
B1/H32/Hkv4 at S2048. C3 additionally serves H36/Hkv4 at S2593
and H28/Hkv4 at S2113 under the same packed top-left contract.
At S2048 the cap can select C4, C3, C2, then unsplit;
each split uses disjoint FP32 planes and a fixed-order merge.

Policy 4 selects the four-wave M64/N32 dQ with native K32 score contractions
and two TDM staging slots. It serves the policy-1 contract at S32768
excluding Hq=48, and at S32704 only for Hq/Hkv=32/8. Policy 1 remains
the fallback. Masked tiles and
misaligned transport operands use synchronous staging. Policy 5 selects
four-wave Q32/BK64 dK/dV with D192 Q/K and D128 V/O, native K32 score
contractions, packed BSHD operands and FP32 Stats. The matcher limits it
to measured batch-two BF16 MHA cases: H64 at S8192 or S16384, plain H64
at S32768, and causal H128 at S16384 or S32768. Neighboring shapes and
layouts retain the padded incumbent.
The causal producer uses pinned AMD clang on FlyDSL's device LLVM IR.
The plain producer retains bundled codegen. This changes neither schedule,
launch ABI, nor workspace.

Policy 8 selects four-wave Q32/BK16 dK/dV for packed batch-one BF16
D256 top-left causal square GQA, with contiguous FP32 row statistics
and Hkv=Hv=2. It serves Hq16 at S2048/S4096/S8192/S12288/S16384/S16385,
Hq32 at S2048/S4096, and Hq24 at S16384. Policy 19 uses the same producer
for Hq32/Hkv2 at S8192/S32768 and Hq64/Hkv64 at S32768. Neither producer
changes prep, dQ, or shared workspace.
Policy 19 also serves packed B1/Hq32/Hkv2/Hv2 bottom-right causal
`(Sq, Sk) = (1024, 131072)`, paired with the existing policy 16 dQ.
Policy 36 uses the pinned device compiler for the same producer geometry.
It takes the policy-19 cases and the policy-8 Hq16 S8192/S16384 cases.
The other policy-8 shapes keep the bundled-codegen object.

Policies 9–12 generate `hipkernel:flydsl_sdpa_bwd_selective` for packed
BF16 D128 B1/Hq28/Hkv4 top-left causal S2048. Its dK/dV slot selects
C4, C3, C2, or the 896-key prefix split in descending priority as the
workspace cap allows. The prefix requires 7,798,784 bytes including
shared scratch. Below that, the selective engine declines so the
ranked frontend can fall back to the generic split engine.
Policy 13 adds the unmasked BF16 D128 BSHD triplet to the selective
engine: the Q32/BK64 dK/dV relay and M64/N32 single-shard dQ share the
ordinary prep. B1 MHA serves H9 at S62208, H32 at S6144/S13376/S17556/S30240/S37632,
or H40 at S7800/S17160/S32760/S48360/S75600. Hq64/Hkv8 GQA serves B2 at
S16384/S32768 or B16 at S8192. Exact-fit scratch is `8 * B * Hq * Sq`
bytes. Other lengths, head groupings, or nonpacked layouts keep their
incumbent routes.

Policy 14 adds the 896-key prefix row to the **ordinary** split engine,
only for packed BF16 D128 B1/Hq32/Hkv4 top-left causal S2048. It needs
7,864,320 bytes. The prefix ranks below C2/C3/C4 and above unsplit,
so larger caps keep the existing full-split route and undersized caps
keep the existing fallback. S4096 is not included.

Policy 15 uses the score relay and single-shard dQ in the ordinary split
engine for packed BSHD BF16 D128 top-left causal squares. B2/Hq64/Hkv8
serves S8192/S16384/S32768; B1/Hq64/Hkv4 serves S4096 and B1/Hq128/Hkv8
serves S2048/S4096/S8192. It preserves visibility checks and needs no
additional scratch beyond the ordinary prep's row statistics.

Policy 20 selects exact FP16 D128 Q32/BK64 dK/dV and M64/N32 dQ
with transposed LDS loads. It is restricted to qualified packed BSHD
square plain or top-left causal geometry with packed FP32 Stats.
It also admits packed BHSD for the B4/H48 S1024 plain route at scale
1.3. Mixed operand pitches keep the incumbent.
Policy 21 selects exact BF16 D64 M64/N32 dQ on packed dense square
graphs. It uses native K32 with two TDM staging slots for full visible
K/V tiles, and cooperative staging for masked tiles or unsupported
pointer and stride alignment. Policies 22 and 23 add paired K32 dK/dV
to the same D64 family: Q64/BK32 with two waves for short graphs and
Q32/BK64 with four waves for longer graphs. These policies retain the
ordinary prep and its workspace contract; unrelated layouts and masks
use the incumbent.
The short producer and TDM dQ also serve packed B2 H32/H32 top-left
causal squares at S512; the neighboring H32/H16 geometry keeps the
incumbent. No new catalog rows are required.

Policy 24 uses the same double-buffered M64/N32 dQ transport at BF16
D128 on guarded packed BSHD plain and causal contracts. For the B1 H9
Q985/K62208 plain rectangle, the policy-17 paired K32 producer and
policy-24 dQ select together through the selective engine. Policy 24 also
admits packed B1 H64/Hkv4 and H64/Hkv8 top-left causal S8192 squares
without changing prep or dK/dV. Policy 25 adds
a four-wave Q32/BK32 transpose producer for short packed causal GQA
with 16 query heads per KV head. Other restored packed causal D128
graphs reuse the existing Q32/BK64 producer and M64/N32 dQ where their
stage predicates admit them. Policy 26 adds a 16-wave M64/N16 K32 dQ
for the guarded BF16 D256 square regime; the four-wave row retains its
existing rectangles and long crossover. Policy 27 pairs that dQ with
a 16-wave Q16/BK64 transpose producer for packed D256 causal Hq64/Hkv64
at S2048/S4096/S8192 and Hq32/Hkv2 at S16384. Longer MHA and other
grouped geometries keep their existing producers.

Policy 28 splits each BF16 D128 dK/dV producer's causal traversal into
masked edges and a mask-free interior. It serves packed dense top-left
GQA without a finite left window, with `512 <= Sq <= 8192` and
`Sq <= Sk <= 32768`, except in the existing split-KV and paired-relay
regions where it regressed. S32768 square also keeps the incumbent.
Policy 29 emits the
FP16 D128 policy-20 dK/dV shape with the compiler's AMDGPU trackers
disabled. It serves unwindowed causal MHA at S2048 and eligible grouped
and MHA graphs at S4096/S8192; prep, dQ and workspace are unchanged.
Policy 30 emits the four-wave FP16 D256 Q32/BK16 dK/dV relay. Each
contraction shard pairs two Q16 subtiles in one K32 operation. It admits
the measured packed BSHD MHA rectangles at S1023/S1024 and the packed
BHSD causal 2:1 GQA square at S2048. Prep, dQ and scratch are unchanged.

Policy 37 emits a four-wave BF16 D128 Q32/BK32 dK/dV producer. Each
16-row WMMA fragment packs the 16 query heads that share a KV head at
one token. The score and dP contractions pair two real K16 slices in
one K32 WMMA. The matcher uses the existing narrow-producer contract:
packed B1 top-left causal squares at S512/S1024, Hq/Hkv of 64/4 or
128/8, no finite window, and contiguous FP32 Stats. Prep, dQ, and
workspace are unchanged.
Policy 38 uses the same tile with eight heads per token. It is
restricted to the packed B1 Hq64/Hkv8 S512 square; S1024 and other
head groups keep their existing routes.
Policy 39 uses a four-wave BF16 D128 Q64/BK32 transpose producer on the
packed B1 Hq40/Hkv8 S1024 top-left causal square. Other lengths and
head groups keep their existing producer.

Policies 40–45 add deterministic dK/dV splits to the ordinary split
engine for padded BF16 D64 packed BSHD at scale 0.125 and Hq8/Hkv1.
B1 uses C8, C4, C2, or unsplit as the workspace cap allows: plain
Q1023/K1024 and top-left causal Q1024/K1023. B4 Q1023/K1024 uses C4,
C2, or unsplit for both masks. Policy 46 adds the short M64/N32 K32
dQ for the B1 plain rectangle and does not increase workspace.

Policies 47–50 cover padded FP16 D256 B1 Hq8/Hkv1 Q1023/K1024
top-left causal. The Q16/BK32 producer ranks C8, C4, then tuned
unsplit. Its M32/N16 dQ stays fixed under the cap. Policies 51/52
serve the padded BF16 D256 plain B4 Hq8/Hkv1 Q128/K217 rectangle
with a Q16/BK16 transpose producer and M32/N16 K32 dQ, without split
scratch. The wide schedules require packed BSHD and scale 0.0625.

The MQA split producers write every physical FP32 partial, including
zeros past the active K length. The merge sums in split order, then
scales dK and converts the outputs once; no workspace preclear is
needed. Legacy D128 full splits still preclear as before.

Existing TDM objects also serve the padded D64 B1/Hq8/Hkv1 causal
Q256/K512 and B1/Hq8/Hkv8 plain Q1024/K1023 fixtures. For dense BF16
D128 B1/Hq32/Hkv8 Q256/K4096 top-left causal, policy 39 launches
dK/dV only over the visible Q256 prefix and clears the packed
output suffix; policy 24 supplies dQ. The original tensor pitches and
the shared prep workspace are unchanged.

Policy 16 reuses the four-wave M32/N16, two-shard BF16 D256 dQ
object. In addition to the packed B1/Hq64/Hkv64 S32768 causal MHA
witness, it serves packed B1/Hkv2/Hv2 top-left causal GQA for
`(Hq, Sq, Sk)` of `(32, 8192, 8192)`, `(32, 32768, 32768)`,
and `(24, 6144, 24576)`, and the bottom-right `(32, 1024, 131072)`
rectangle. The matcher also requires contiguous
FP32 row statistics and baked scale 0.0625. Prep, dK/dV, scratch,
and hosted-engine preference are unchanged on the new geometries.
The top-left `(32, 4096, 32768)` and `(32, 4097, 16385)` rectangles
retain the default dQ schedule where the four-wave schedule is not faster.

These policies are matcher-only. The merge is compiled for wave32
from `c2_merge.hip` using the `ROCM_PATH` SDK, with fast math and
contraction disabled. The cap and exact/missing-row fallback are part of
the generated bundle's qualification; the shared schema default is zero.
The split count also identifies the HIP compilation unit, so changing
the checkout or temporary output path does not change the merge objects.

The split slot schemas are architecture-scoped. The normal generator emits
concrete shared descriptors under `sdpa_bwd_split_gfx1250/`; its UED keeps
the public split engine name, and its KDPs reach that UED only on gfx1250.
The gfx11-generic, gfx12-generic, and CDNA packs keep their existing shared
slot fields, fingerprint, and trained predictor bindings. Do not point an
existing generic model at the concrete fingerprint or revise its provenance
to get it past loading. A new concrete model must be validated against that
catalog before it is installed.

`sdk_version` is the newest graph schema that the matcher admits, not the
descriptor file format version. The concrete forward/prefill engines and
the shared forward-decode engine declare 1.6.0 for cumulative-length
handling (supported or explicitly rejected at match time). The internal
head-pad and dropout-mask helpers bind their own plain tensor contracts
and require no graph extensions. Backward split uses 1.7.0 for the backward
determinism contract and rejects unsupported RNG-dump or dSink routes.
Selective, direct, and Q1 backward decode accept explicit alignment (1.3.0),
not ragged-offset multipliers, runtime scale, or the 1.7.0 backward extensions.

The normal generator checks its shared output against tracked descriptors,
also when building against a separate `--shared-descriptor-root`. Run
`gen_descriptors.py --check` and `flydsl_shard_check` on the complete
hydrated content tree; neither step needs to change the generic schemas.

Generation uses the unmodified pinned FlyDSL distribution and records its
wheel inputs and ROCm marker. The packed D128 BF16 causal (policy 1),
D128 FP16 plain/causal (policy 20), and D64/D128 BF16 plain (policy 35)
dK/dV and dQ kernels use the LLVM IR dumped by FlyDSL as input to pinned
AMD clang. Their dQ kernels load K/V after the LDS reuse barrier to
preserve the qualified schedules.
For packed batch-one unmasked D128 MHA at S8192–81920, the producer reuses
policy 20 (FP16) or 35 (BF16); dQ uses policy 61's N32 tile for FP16 and
policy 62's ring tile for BF16. Explicit top-left BF16 D128 square GQA at S8192–32768 and B1–4
can select the existing policy-1 producer and dQ. These routes preserve
the ABI and workspace and require baked `1/sqrt(128)` scale and packed
FP32 Stats. Nonpacked, rectangular and windowed cases keep existing routing.
Policy 8 also serves explicit top-left packed BF16 D256 square GQA at
S511–8192 and B1–64, with two to eight shared K/V heads, GQA ratio at most
16, baked scale 1/16, and packed FP32 Stats. Its ABI and workspace are unchanged.
The BF16 D256 policy-36 and BF16 D128 policy-37/38/39 producers also use
pinned device codegen; none changes the incumbent dQ object.
The manifest records the device compiler, linker and device-library
fingerprint. AMD clang does not accept `amdgpu-use-amdgpu-trackers`;
it receives the other FlyDSL options. Other FlyDSL rows retain bundled
device codegen. No archived objects are used as generation inputs.

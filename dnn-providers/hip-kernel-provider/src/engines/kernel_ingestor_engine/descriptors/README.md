# Shipped descriptors

This root holds the descriptors the provider **ships**. Its sibling `test_descriptors/`
stages into the build tree for the unit and integration binaries and is installed only
under `HIPKERNELPROVIDER_ENABLE_TESTS`. The production root is organized by the
producer that builds the kernels, not by operation or GPU architecture.

| Bundle | Engine | Native pack |
|---|---|---|
| [`hip/standalone_pointwise/`](hip/standalone_pointwise/README.md) | `hipkernel:StandalonePointwise` | `packs/StandalonePointwiseV2Native.cpp` (v1 retained for saved plans) |
| `rocKE/gfx950_attention_dense/` | `hipkernel:Gfx950AttentionDense` | `packs/Gfx950AttentionDenseNative.cpp` |
| `rocKE/gfx950_attention_unified_2d/` | `hipkernel:Gfx950AttentionUnified2D` | `packs/Gfx950AttentionUnified2DNative.cpp` |
| `rocKE/gfx950_attention_unified_3d/` | `hipkernel:Gfx950AttentionUnified3D` | `packs/Gfx950AttentionUnified3DNative.cpp` |
| `rocKE/gfx942_attention_unified_2d/` | `hipkernel:Gfx942AttentionUnified2D` | `packs/Gfx942AttentionUnified2DNative.cpp` |
| `rocKE/gfx942_attention_unified_3d/` | `hipkernel:Gfx942AttentionUnified3d` | `packs/Gfx942AttentionUnified3dNative.cpp` |
| `rocKE/gfx942_attention_dense/` | `hipkernel:Gfx942AttentionDense` | `packs/Gfx942AttentionDenseNative.cpp` (shares `packs/AttentionDenseNative.cpp` with gfx950) |
| `rocKE/gfx1151_wmma_attention/` | `hipkernel:Gfx1151WmmaAttention` | `packs/Gfx1151WmmaAttentionNative.cpp` |
| `rocKE/gfx1151_wmma_attention_decode/` | `hipkernel:Gfx1151WmmaAttentionDecode` | `packs/Gfx1151WmmaAttentionNative.cpp` |
| `rocKE/gfx950_conv_fwd_aot/` | `hipkernel:Gfx950ConvFwdAot` | `packs/ConvFwdAotNative.cpp` |
| `rocKE/gfx942_conv_fwd_aot/` | `hipkernel:Gfx942ConvFwdAot` | `packs/ConvFwdAotNative.cpp` (shared with gfx950) |
| `rocKE/gfx1250_conv_fwd_aot/` | `hipkernel:Gfx1250ConvFwdAot` | `packs/ConvFwdAotNative.cpp` (shared with gfx950) |
| `rocKE/gfx950_conv_dgrad_aot/` | `hipkernel:Gfx950ConvDgradAot` | `packs/ConvDgradAotNative.cpp` |
| `rocKE/gfx1250_conv_dgrad_aot/` | `hipkernel:Gfx1250ConvDgradAot` | `packs/ConvDgradAotNative.cpp` (shared with gfx950) |
| `rocKE/gfx942_conv_dgrad_aot/` | `hipkernel:Gfx942ConvDgradAot` | `packs/ConvDgradAotNative.cpp` (shared with gfx950) |
| `rocKE/gfx942_conv_wgrad_aot/` | `hipkernel:Gfx942ConvWgradAot` | `packs/Gfx942ConvWgradNative.cpp` (native NCHW dispatch shared with gfx950: `packs/ConvNchwNativeWgradDispatch.hpp`) |
| `rocKE/gfx950_conv_wgrad_aot/` | `hipkernel:Gfx950ConvWgradAot` | `packs/ConvWgradAotNative.cpp` (shared with gfx1250) |
| `rocKE/gfx1250_conv_wgrad_aot/` | `hipkernel:Gfx1250ConvWgradAot` | `packs/ConvWgradAotNative.cpp` (shared with gfx950) |
| `rocKE/attention_general_bwd/` | `hipkernel:AttentionGeneralBwd` | `packs/AttentionGeneralBwdNative.cpp` |

The `gfx950_attention_dense`, `gfx950_attention_unified_2d`, `gfx950_attention_unified_3d`,
`gfx942_attention_unified_2d`, `gfx942_attention_unified_3d`, `gfx942_attention_dense`,
`gfx950_conv_fwd_aot`, `gfx942_conv_fwd_aot`, `gfx1250_conv_fwd_aot`, `gfx950_conv_dgrad_aot`,
`gfx1250_conv_dgrad_aot`, `gfx942_conv_dgrad_aot`, `gfx942_conv_wgrad_aot` and `gfx1250_conv_wgrad_aot` KDPs are stored in
DVC (see [Large rocKE files live in DVC](#large-rocke-files-live-in-dvc) below) and declare
gfx950, gfx942 or gfx1250 only; `gfx1151_wmma_attention` and `gfx1151_wmma_attention_decode`
KDPs are in git and declare the gfx11 and gfx12 RDNA targets. Every conv dgrad bundle also
carries a small KDP in git, `<arch>_conv_dgrad_aot_table_upload.kdp.json`. It holds one
`hip` kernel built from the bundle's own `ConvDgradTableUpload.cpp`, which
writes an implicit-GEMM plan's record tables into the caller's workspace. The kernel and its
launch contract (`ConvDgradTableUploadContract.hpp`) are copied into every bundle, so that
each bundle packs on its own (the UHD pipeline packs one engine's folder alone); the copies
must stay byte-identical (`test_conv_dgrad_table_upload_copies.py`), and
`packs/ConvDgradAotNative.cpp` includes the gfx950 copy. All eight conv bundles also carry
`<bundle>_nchw_transpose.kdp.json` in git: twelve `hip` kernels built from the bundle's own
`ConvNchwTranspose.cpp`, a square-tile shape and two shapes for a matrix with a small extent
(a 3x3 filter's 9 columns, an image's 3 channels), each in four vector widths (1, 2, 4 and 8
16-bit elements), which
transpose an operand the graph holds packed NCHW (a filter KCYX) into an NHWC copy in the
caller's workspace and an NHWC output back. Their launch contract
(`ConvNchwTransposeContract.hpp`) is copied the same way and must stay byte-identical across
the eight bundles (`test_conv_nchw_transpose_copies.py`); `packs/ConvNchwTranspose.hpp`
includes the gfx950 dgrad copy and picks a shape and width for each transpose at run time
(`selectVariant`). The three gfx950 conv bundles and the three gfx942 conv bundles also carry
`<bundle>_nchw_prep.kdp.json`:
`ConvNchwPrep` (built from the bundle's own `ConvNchwPrep.cpp`), which runs a plan's input
transposes, its zero fill (dgrad's dX, wgrad's dW or workspace) and a one-chunk dgrad record
table as one launch whose workgroup ranges run independent tasks, and two 16-byte-vector
transpose tiles (square and tall) that replace a scalar or 2-wide tile on extents a wider
vector does not divide. Its launch contract (`ConvNchwPrepContract.hpp`) is copied the same
way and must stay byte-identical across those bundles (`test_conv_nchw_prep_copies.py`);
a bundle without the pack keeps its separate launches. The gfx950 and gfx942 fwd and wgrad
bundles and the gfx950 dgrad bundle also carry `<bundle>_nchw_tail.kdp.json`: `ConvNchwTail`
(from the bundle's own `ConvNchwTail.cpp`, contract `ConvNchwTailContract.hpp`, copies
byte-identical) folds the fp32 partial sums of an NHWC output (a forward split-C fold, a
two-stage wgrad reduce, a dgrad split-C fold into dX), casts them and stores them transposed
into the graph's NCHW tensor in one launch, replacing the fold or cast launch and the output
transpose on outputs of at most 2^21 elements.
The gfx950 and gfx942 conv fwd, dgrad and wgrad bundles also carry
native NCHW catalogs (`<bundle>_nchw_native[_<tag>][_split_c]_<dtype>.kdp.json`, and for
wgrad the multi-launch packs `_fold`, `_ts`, `_pwts`, `_pwfts` and `_stemts`, in the bundle's
DVC `artifacts/`), with the split-C dispatch the fwd and dgrad split-C catalogs launch through
(`<bundle>_split_c.udd.json` for fwd, `<bundle>_nchw_split_c.udd.json` for dgrad): rocKE's
`direct_nchw_*` kernels,
which read and write the graph's NCHW activations directly and stage only the filter
(`packs/ConvNchwNativeFwdGeometry.hpp`, `packs/ConvNchwNativeDgradGeometry.hpp`,
`packs/ConvNchwNativeWgradGeometry.hpp`). They are
generated by `projects/hipdnn/tools/IngestorGenerator/tools/make_conv_nchw_native_kdp.py`
from rocKE labels (`--mirror` adds each label's fp16/bf16 twin) and checked against rocKE's
launch plans by `tools/nchw_native_harness.py`. The fwd and dgrad single-launch packs are
dispatched by the engine's main UDD; the wgrad ones by `<bundle>_nchw_single.udd.json`
(`--single-udd`: the wgrad main UDD is its NHWC handler) and each multi-launch pack by its own
`<bundle>_nchw_{fold,ts,pw_ts,stem_ts}.udd.json` (`--recipe-udd`; the tool's
docstring has the whole wgrad command).
The gfx942 native catalogs are rocKE's gfx950 grids on gfx942's MFMA atoms
(`nchw_arch_knobs` in `rocke/library/kernels/common/conv_direct_nchw_common.py`), with their
persistent grids sized for the 304-CU / 8-XCD gfx942 part; the dense wgrad kernel runs each
16x16x32 step as two 16x16x16 MFMAs and reads its X fragments without the gfx950 transpose
read, and its row-pipelined form loads LDS one dword per lane. The dense wgrad kernels take
the XCD count of their block remap as a kernarg (`num_xcds`), which the dispatch sets from the
device (`DeviceProperties::xcdCount`; 8 when the device reports none). On a gfx942 part with
fewer CUs or XCDs (e.g. 228 CUs / 6 XCDs) the forward and dgrad kernels still compute every
output tile exactly once (the persistent loop strides over all tiles; the chiplet remap only
permutes workgroups), but their grid is oversized and their remap assumes 8 XCDs, so they can
run slower there. No per-part catalog is shipped.
The two gfx950 bundles' hand-made packs, `<bundle>_<kind>_<dtype>.kdp.json`, are in `artifacts/` too, each
generated from a committed list of rocKE labels by a tool in
`projects/hipdnn/tools/IngestorGenerator/tools/`:

| Packs | Kernels | Tool |
|---|---|---|
| `fx`, `fx_split` (fwd) | direct instances in the engine's own catalog form (with the dgrad helpers they launch); `fx_split` holds fwd split-C ones | `make_conv_direct_kdp.py` |
| `ig` (fwd, dgrad), `ig_sk` (fwd) | implicit-GEMM labels, `ig_sk` at a split-K degree (`label @split_k=N`) | `make_conv_implicit_label_kdp.py` |
| `label`, `label_rr` | direct labels; `label_rr` holds the two-launch (`wfmt`, `conv`) ones | `make_conv_direct_label_kdp.py` |
| `nchw_flex[_<variant>]`, `nhwc_flex[_<variant>]` | flex direct labels (`_split_c`, `_rtc`, `_fm`, `_dvb`) | `make_conv_flex_kdp.py` |

A pack whose kernels need their own launch sequence names a UDD of its own, in git beside the
bundle's:
`<bundle>_split_c.udd.json` (fwd `fx_split`, `ig_sk`, `*_split_c`), `<bundle>_label_rr.udd.json`
and, for dgrad, `<bundle>_nchw_flex_rtc.udd.json` and `<bundle>_nchw_flex_split_c.udd.json`.
The label lists and each pack's command line are in
`projects/hipdnn/tools/IngestorGenerator/tests/fixtures/conv_label_packs/` (`runs.json`), and
`tests/test_conv_label_packs_regenerate.py` checks that rerunning them writes the shipped packs
byte for byte: a rerun keeps every shipped kernel's ordinal and order and appends new ones
(`--renumber` starts afresh); instances whose knob tuples collide carry an ordinal in
`block_q`. The tools write into the bundle's `artifacts/` (run `dvc add artifacts` after
them) and refuse a bundle whose DVC outputs have not been pulled. `tools/direct_label_harness.py`,
`tools/nchw_flex_harness.py` and `tools/implicit_label_harness.py` check the packs' geometry
against rocKE's launch plans (`tests/test_conv_label_harnesses.py`).
Each bundle packs for a build that has
rocKE enabled (`HIPKERNELPROVIDER_ENABLE_ROCKE=ON`, which keeps the `rocKE/` folder in the
walk) and whose GPU targets include an arch its KDP declares; for gfx950, gfx942 and
gfx1250 the DVC KDPs must also have been pulled. `gfx950_conv_fwd_aot`'s and
`gfx1250_conv_fwd_aot`'s heuristic models are described in
`docs/gfx950_conv_fwd/aot_instances.md` and `docs/gfx1250_conv_fwd/aot_instances.md`.

`gfx942_conv_wgrad_aot` packs the shape-generic implicit-GEMM and direct wgrad instances of
rocKE's gfx942 catalog (`rocke/library/dispatch/grouped_convolution_instances/gfx942_wgrad.json`)
with their Stage 2 fold and cast helpers (generated by `make_gfx942_conv_wgrad_aot_config.py`),
and ships a trained `sort_kernel_catalog` ranker in `heuristics/` (its own DVC output,
`heuristics.dvc`).

`rocKE/gfx950_conv_wgrad_aot/` keeps its catalog KDPs in DVC under `artifacts/` (gfx950
only, generated by `make_conv_wgrad_aot_config.py` from the DVC instance lists under
`projects/hipdnn/tools/IngestorGenerator/configs/`; the label-carried `*_c2b_*` packs by
`make_conv_wgrad_label_kdp.py` and the `*_ig_*`, `*_fx_*` and `*_implicit_wsst` packs by
`make_conv_wgrad_supplementary_kdp.py`, both from the label files under
`configs/gfx950_conv_wgrad_aot_supplementary/` (`test_make_conv_wgrad_supplementary_kdp.py`
checks that both reproduce the artifacts); its NCHW prep, tail and transpose KDPs stay in git, and its
trained ranker's `model.bin` is in DVC. Its UED declares the `atomic_16bit_split_k` knob, 1 on a single-stage split-K instance
(the packed 16-bit atomic into dW) and 0 on every other one. No single-stage split-K
instance ships today (the catalog packages each as its two-stage fp32-workspace twin), so
the knob is 0 on every shipped kernel and pinning it to 0 changes nothing; it keeps
the opt-out should such an instance return. `direct_wgrad_dw_cols` is held back from the KDPs until a ranker trained on a shape it
serves codes it (rocKE's `PROVIDER_HELD_DIRECT_VARIANTS`; rocKE's own dispatcher still
serves it).

`rocKE/gfx1250_conv_wgrad_aot/` packs rocKE's gfx1250 wgrad catalog
(`rocke/library/dispatch/grouped_convolution_instances/gfx1250_wgrad.json`) with the same tools
(`--arch gfx1250`), one KDP per dtype in DVC (`artifacts.dvc`), and ships a trained
`sort_kernel_catalog` ranker in `heuristics/` (`heuristics.dvc`); see
`docs/gfx1250_conv_wgrad/aot_instances.md`.

The two gfx1151 engines declare engine knobs in their UEDs (set in the IngestorGenerator
configs, not by hand): the prefill bundle `rocKE/gfx1151_wmma_attention/` declares
`head_size` and `head_size_v`, and the decode bundle `rocKE/gfx1151_wmma_attention_decode/`
declares `head_size`. A knob value is the bucket width a kernel serves, not an exact size,
which keeps the knob tuple of every co-admitted kernel distinct. A pin that matches no
kernel is refused. The tile size (`block_m`) is not a knob.

`rocKE/attention_general_bwd/` holds the slotted SDPA backward engine
`hipkernel:AttentionGeneralBwd` (slots `prep` and `main`, one KDP per pack and arch, for
gfx942 and gfx950; the KDPs are in DVC under `artifacts/`). Its config and descriptors are
generated by `descriptor-packaging/tools/general_bwd_catalog.py`; do not edit them by hand.

`FlyDSL/<op>/`, one bundle per op, whose kernels are **pre-built** and stored beside
their descriptors under `FlyDSL/<op>/<target>/`, as `kind: "hsaco"` UKDs inline in
that target's KDP. Each `<target>/` directory is a DVC output on the same `ingestor`
remote (`<target>.dvc` in git), fetched and checked like rocKE's (below). The
target is a concrete arch or an LLVM generic target such as `gfx11-generic`, whose UKDs
list every member arch, so the same objects pack into each member's shard. A bundle
packs for a build whose GPU targets include one of its arches and that has FlyDSL
enabled (`HIPKERNELPROVIDER_ENABLE_FLYDSL`, OFF by default; TheRock turns it on). The objects and descriptors are
generated, not hand-written: see `flydsl/REGEN.md` in the provider tree.

The standalone pointwise HIP pack emits one shape-dynamic code object per configured
architecture, so production packaging remains active without rocKE or FlyDSL unless
the cache variable below points at a different source root.

## Authoring a bundle

```
descriptors/<producer>/<bundle>/
```

A bundle is authored under the producer that builds its kernels. The subpath is a
convention: `kernel_source.kind` selects the behaviour. `rocKE/` is spelled with
that capitalization because the packer preserves an authored subpath verbatim into the
staged and installed trees. A bundle sits one level under its producer, so every
descriptor lands in a child of its shard root and the archive can be written at the root.

Nothing here is registered in CMake: the packer walks this root recursively, so adding a
bundle is dropping files in a folder. Kernel-source *embedding* is a separate mechanism,
required only for `kernel_source.kind == "embedded_source"`.

A `hip` or `rocke` bundle here is compiled at pack time, one comgr invocation per variant,
on every build that has this root wired — CI included. An `hsaco` bundle is packed as-is:
no comgr and no hipcc run. Trim an authored variant set to a covering subset before it
lands, and register the symbols its UKDs name in a native pack, or the loader refuses the
engine at provider load and every lowered kernel is wasted build time.

The packer does not check an `hsaco` object's format or target processor. Every
`hsaco` UKD must list its `arch`(es) (non-empty; a generic-target object lists every arch
it runs on). `hkp_pack` rejects one without, because an unrestricted `hsaco` UKD would ship
the same bytes into every shard, and they fail at module load on the wrong device.

## Root selection and dormancy

`HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT` is a `CACHE PATH` defaulting to this
directory; a consumer needing a different root overrides that variable rather than adding
CMake. Configure asks the packer what the root would ship for this build's architectures,
with the build's excluded family folders and disabled kinds applied. A root that would
ship nothing -- no KDP at all, or KDPs that prune on every architecture or belong to an
excluded family -- leaves packaging dormant and removes any stale product tree, whether
the root was named or inherited. That is not an error. A root that is not a directory is
fatal.

Packaging probes read this root too (superbuild-only,
`HIPKERNELPROVIDER_ENABLE_PACKAGING_PROBES`, `OFF` by default). Every architecture an
explicit `arch` of a KDP or UKD here names is probed automatically in each build that does
not target it, with the default sample (one UKD per compile group, or for rocKE a sweep
packing each value of each varying `spec` field once); wildcard descriptors get no probe.
An integration that needs specific UKDs packed adds a named probe,
`hkp_add_packaging_probe(ARCH <gfx> NAME <integration> UKDS <ukd-name>...)`, naming UKDs of
this root by `name`. A KDP a probe keeps must
keep its `kernelDescriptors` inline: a standalone-UKD reference fails probe configure.
See "Packaging probes" in `descriptor-packaging/README.md`.

Do not delete this README: git tracks no empty directory, and the cache variable's
set-but-not-a-directory check is fatal.

## Relationship to the examples tree

`descriptor-packaging/examples/descriptors/` is a **test fixture** tree. Bundles are
authored and proved there against the packaging suite, then relocated onto this root once
a native pack registers the symbols their UKDs name. The Linux superbuild CI lane
overrides `HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT` to that fixture tree, so that lane
packs the fixtures and never this root.

## Large rocKE files live in DVC

Large and binary files of a rocKE bundle are in DVC, not git: the KDPs (`*.kdp.json`), kernel
objects (`*.co`, `*.hsaco`), and heuristic model files (for example `model.bin` under
`heuristics/`). The other descriptors are small JSON and stay in git. The blobs are in
`s3://therock-dvc/rocm-libraries/hipdnn/ingestor`, which allows anonymous read.

**Recommended layout: one DVC artifact per bundle.** Put the bundle's KDPs and kernel
objects together in one folder and track that folder with a single pointer:

```
rocKE/<bundle>/
  <name>.kmd.json, .udd.json, .ued.json, .uhd.json, *.umd.json   in git
  artifacts.dvc                                                  in git: md5, nfiles, remote
  artifacts/                                                     git-ignored, from DVC
    <name>.kdp.json
    *.co
  heuristics/<id>/<role>/<arch>/<metric>/                        one folder per trained model (only if the bundle has any)
    heuristic.uhd.json, model.bin.dvc, .gitignore                in git
    model.bin                                                    git-ignored, from DVC
```

One pointer per bundle keeps the pointer count and the pull small, and the whole bundle
updates atomically. Files are stored uncompressed, one blob each. `gfx950_attention_dense`,
`gfx942_attention_unified_3d` and the conv AOT bundles `gfx950_conv_fwd_aot`,
`gfx942_conv_fwd_aot`, `gfx950_conv_dgrad_aot`, `gfx942_conv_dgrad_aot`,
`gfx1250_conv_dgrad_aot`, `gfx942_conv_wgrad_aot` and `gfx1250_conv_wgrad_aot` (each with `heuristics.dvc`, its trained
`sort_kernel_catalog` ranker), and `gfx950_conv_wgrad_aot` (its ranker a `model.bin.dvc`) use
this layout. A single large file with its own
`<name>.kdp.json.dvc` pointer is also
accepted.

**Heuristic models.** A heuristic model file is binary and does not belong in git. Each
one is its own DVC output: `heuristics/<ued-id>/<role>/<arch>/<metric>/model.bin` has a
`model.bin.dvc` pointer and a one-line `.gitignore` (`/model.bin`) beside its
`heuristic.uhd.json`, the layout FlyDSL uses. `uhd_gen promote` copies the model there;
add the pointer with `dvc add model.bin` in that folder, then append `remote: ingestor`
to it as for any new pointer (below). A model file that nothing refers to by path can
instead sit in `artifacts/`. Any `.dvc` pointer under `rocKE/` is checked at configure,
here and under the integration test root (`test_descriptors/integration/rocKE/`, whose
`gfx950_conv_fwd_aot_seed` keeps its KDPs in `artifacts/` the same way).

A KDP in `artifacts/` packs correctly: the packer walks the root recursively and computes
each packed kernel's archive path from the descriptor's depth (`../../../kpack/...` here).
The small descriptors name each other by id, not by path, so moving a KDP needs no edit to them.

### Using the bundles

- **Fetch:** TheRock's `fetch_sources.py` pulls every `*.dvc` pointer. By hand:
  `dvc pull -r ingestor <path-to-pointer>.dvc`.
- **`HIPKERNELPROVIDER_ENABLE_ROCKE=ON`:** if a DVC output is missing or differs from its
  pointer (file size, or file count for a folder), configure prints a warning and the
  whole bundle is left out of the pack, git-tracked descriptors included (a UED in git may
  name a UHD that lives in `heuristics/`). Builds and tests still run, so a build without a
  `dvc pull` works, for example a shallow clone or an ASAN run. A heuristic model is the
  same, one `model.bin.dvc` pointer each, but finer-grained: configure warns, and the pack
  ships the rest of the bundle without that model's UHD and logs `warning: not shipping
  UHD ...` with the `dvc pull` command. The UED still names the model; the loader reads
  the dangling id as that role being off for the architecture, so the engine stays
  available and falls back to its other rankers. A missing model with no `.dvc` pointer
  beside it is a bug and still fails the pack. Every warning prints the `dvc pull`
  command. A build that sets `HIPKERNELPROVIDER_PRODUCTION_SOURCE_ROOT` elsewhere is not
  checked. Set `-DHIPKERNELPROVIDER_REQUIRE_DVC_DESCRIPTORS=ON` (default OFF) to make this
  an error. Release builds should set it.
- **`OFF`:** rocKE descriptors are not consumed. DVC is not needed.
- **FlyDSL:** each `FlyDSL/<op>/<target>.dvc` pointer is checked the same way when
  `HIPKERNELPROVIDER_ENABLE_FLYDSL` is ON (with the kernel ingestor); a target not pulled
  ships no FlyDSL kernels. `flydsl/REGEN.md` covers updating them.

### Adding or changing a large file

```
cd <this dir>/rocKE/<bundle>
dvc add artifacts                       # a folder; for a single file: dvc add <name>.kdp.json
printf '  remote: ingestor\n' >> artifacts.dvc   # new pointers only
dvc remote modify --local ingestor allow_anonymous_login false
AWS_ACCESS_KEY_ID=... AWS_SECRET_ACCESS_KEY=... dvc push -r ingestor
git add artifacts.dvc .gitignore
```

- Commit the `.dvc` file in the same change as the push. The pointer diff shows only the new
  md5 and size, so describe the content change in the commit message.
- The committed `.dvc/config` sets `allow_anonymous_login = true` so readers need no
  credentials. DVC then sends unsigned requests and ignores your credentials, so every write
  fails with `AccessDenied`. The `--local` override goes in the git-ignored
  `.dvc/config.local`. The identity needs `s3:PutObject` and `s3:ListBucket` on the
  `ingestor/` prefix. Pass credentials as environment variables, never in a config file.
- `dvc push -r ingestor` uploads everything in your local cache. Do not pull other remotes'
  data into the same worktree first.

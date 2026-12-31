# Origami NN weight data

TWREC (tilewright) model weights and Origami Learned Correction (OLC) models live under this tree.
The TWREC manifest YAML and weight sidecars are **not tracked in git**; an external fetch script
will be added after the initial NN backend PRs land. The OLC models are tracked (see below).

## Layout

```
data/nn/
  tilewright/<arch>/
    origami_nn_index              # tracked: logic_stem → manifest mapping
    *.tilewright.yaml             # fetched: TWREC manifest
    *.tilewright.wts.yaml         # fetched: learned weights sidecar
```

## Local development

Point `ORIGAMI_NN_WEIGHTS_DIR` at a directory containing fetched weight YAML, or populate
`tilewright/gfx950/` with manifests and sidecars listed in `origami_nn_index`.

Tests tagged `[nn][tilewright]` that require the real weights skip automatically when manifests
are absent. Most NN tests use the small model in `tests/fixtures/tilewright/` instead and do not
need these files.

`<logic_stem>` is a hipBLASLt logic file's name without its extensions
(`TensileLibrary_<type>_..._<arch>`) and `<backend>` the backend's name in
`origami::nn::backend_id_t` (`tilewright`, `olc`).

hipBLASLt copies the `<backend>/<arch>/` directory of every backend it builds next to the `<arch>` kernel library
(`projects/hipblaslt/cmake/OrigamiNNWeights.cmake`, target `origami-nn-colocate-<arch>`), merging
the backends' indexes into one `origami_nn_index`, and installs them with the library.
`origami::nn::load_model_by_index(logic_stem, backend, library_dir)` and
`origami::nn::index_weights_path` read that index;
`ORIGAMI_NN_WEIGHTS_DIR` points it at another directory when no directory is given.

## Origami Learned Correction (OLC, `olc/`)

```
data/nn/olc/<arch>/
  origami_nn_index                          # TensileLibrary_<BB|HH|SS|F8F8>_..._<arch> -> model of its dtype class
  origami_olc_<arch>_<dtype>.orr            # ORIOLC model per dtype class: the base model
  origami_olc_<arch>_<dtype>_<variant>.orr  # optional fine-tune for one logic-file variant
```

| Arch | Models (dtype class) |
| --- | --- |
| `gfx950` | `bf16`, `tf32`, `fp8` |
| `gfx1250` | `bf16` (and its `CU96` fine-tune), `fp8`, and `fp16` (experimental: the `bf16` trees, nothing was trained on FP16) |

A logic file's model (hipBLASLt `OrigamiOLC::modelPathForLogic`): its `origami_nn_index` entry, or,
when it has none, the entry of its base stem. A variant is the part of the stem between `_Dijk`
and `_<arch>` (`..._Cijk_Dijk_CU96_gfx1250` is the `CU96` variant of `..._Cijk_Dijk_gfx1250`),
so every CU/ID variant uses the base model. If a file named after that model plus the variant in
lower case exists next to it (`origami_olc_gfx1250_bf16_cu96.orr`), the variant uses it instead.
Adding a fine-tune means dropping in that file; the index is not edited.

The seven models are tracked (2.2–3.3 MB each, 19 MB together; `*.orr binary` in
`shared/origami/.gitattributes`). An OLC model loads only through `origami::nn::load_olc_model`,
which checks it against the build and the kernel library it serves.

`origami-tests "[shipped]"` compares the features the models read with the ones they were
validated with, bit for bit, and fails when an Origami change alters them: the models must then
be retrained; see "Shipped OLC models" in `shared/origami/README.md`. Retraining happens outside this repository (OrigamiML).

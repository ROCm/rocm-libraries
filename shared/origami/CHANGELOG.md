# Changelog

## 2.0.0

### Breaking changes

- **`origami::prediction_result_t` has a new field, `double score`.** The struct is larger, so
  code compiled against 1.x reads wrong offsets from a `std::vector<prediction_result_t>` and
  must be rebuilt. The library's SOVERSION is now 2.0, so a 1.x binary does not load against
  2.0 by accident. Source code that builds the struct with two values, `{latency, config}`, still
  compiles, because `score` defaults to NaN.
- **`latency` is NaN for an NN result.** The analytical model fills `latency` and leaves `score`
  NaN. The NN model fills `score` (higher is better, unitless, may be negative) and leaves
  `latency` NaN. An entry the model did not score has both NaN, and rank_configs lists it after
  the scored ones. Check both fields before reading either. Do not pass an NN score to
  `compute_perf_gflops`.
- **`origami::problem_t` gains `bool uniform_summation_order`.** On x86-64 the struct grows from 96 to 104 bytes. `rank_configs` takes `const problem_t&`, so a caller built against 1.x passes a pointer to the old object and 2.0 reads the new field past the end of it. That field selects the Stream-K grid: a probe built with the 1.x headers changed its grid from 192 to 32 when only the bytes after the struct changed. The field defaults to `false`, so existing source still compiles, but every caller must be rebuilt before it runs against 2.0. The field ships with Origami Learned Corrections.

### Additions

- `rank_configs(problem, hardware, configs, rank_options_t)` selects the inference mode
  (`inference_mode_t`: `analytical`, `nn`, `nn_fallback`, `from_env`) and the ML backend
  (`nn_backend_t`). The `model_t` overloads are unchanged and remain analytical.
- Re-rank mode for Origami Learned Correction (OLC): `inference_mode_t::analytical_rerank` ranks
  analytically, then the `nn_backend_t::olc` backend re-orders the top candidates the caller
  accepts. Candidates the model declines keep Origami's order. OLC is built by default
  (`ORIGAMI_ENABLE_OLC=ON`, no yaml-cpp) and is independent of `ORIGAMI_ENABLE_NN`. Its models
  are ORIOLC `.orr` files, and a model loads only if its stamps match the build.
- NN API in `origami/nn/nn.hpp` and `origami/nn/types.hpp`: `load_models_for_logic`,
  `load_model`, `unload_model`, `model_info`, `nn_inference_requested`.
- Environment variables, read only when the caller does not choose a mode or backend:
  - `ORIGAMI_INFERENCE_MODE`: `nn` or `nn_fallback` (unset or any other value means analytical);
  - `ORIGAMI_NN_BACKEND`: `tilewright`;
  - `ORIGAMI_NN_WEIGHTS_DIR`: directory searched for `origami_nn_index`;
  - `ORIGAMI_NN_DIAG`: diagnostic output on stderr.
  - `ORIGAMI_OLC_DUMP_FEATURES`: file that receives one feature row per re-ranked candidate, for
    capturing training data.

### Upgrading

- Rebuild every consumer against 2.0. Update any code that reads `latency` from results to check
  `score` first when NN inference is enabled.
- Pin the version in CMake: `find_package(origami 2.0 CONFIG REQUIRED)`. SameMajorVersion
  compatibility means 2.x releases are accepted and 1.x releases are rejected.

# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Adaptive kernel search for the MX GEMM sweep driver (``--search-config``).

``MxGemmSearchAdapter`` is the MX GEMM ``OperationAdapter`` of the op-agnostic
coordinator in ``tile_engine/ops/common/adaptive_search.py``. It is
``gemm_search.GemmSearchAdapter`` (builds, verified one-kernel measurements,
the host cache and memory guard, confirmation) on MX configs
(``mx_gemm_utils.MxGemmKernelConfig``), with the driver's functions passed in
as ``gemm_search.DriverHooks``:

- candidates: per problem, the kernels a full run would measure with it (with
  --shape-specialize the configs fitted to its shape,
  ``mx_gemm_shape_fit.specialize_configs``), one
  per kernel name; each kernel is its own build;
- records (``mx_record``): the config's tile, traits and every key of its
  pipeline extension's tuning (``MxPipelineExtension.tuning_keys``), a tuple
  split into one field per position, so the search space follows the
  extension's knobs without naming them here;
- builds: ``setup_multiple_mx_gemm_dispatchers``, each step limited by the
  settings' ``build_timeout_s`` (None: the build function's own limits);
- measurements: ``benchmark_on_devices`` with ``run_one_mx_gemm_kernel.py``
  and the run's dtype and init, which the preparations get too, so a
  problem's cached inputs and reference are the ones its calls would compute.
"""

from __future__ import annotations

from typing import Sequence

import gemm_search  # first: puts tile_engine/ops/common on sys.path
import adaptive_search  # noqa: E402
import host_cache  # noqa: E402
from adaptive_search import Candidate, SearchSettings, SettingsError  # noqa: E402,F401
from gemm_search import DriverHooks, GemmSearchAdapter, read_ranked_csv  # noqa: E402,F401
from mx_gemm_utils import SCALE_BLOCK, mx_pipeline_extension  # noqa: E402

# Driver options a search run does not take.
CONFLICTS = (("--compile-only", "compile_only"),)

# The config fields of every record; a pipeline extension's tuning adds its keys.
RECORD_FIELDS = (
    "tile_m",
    "tile_n",
    "tile_k",
    "warp_m",
    "warp_n",
    "warp_k",
    "warp_tile_m",
    "warp_tile_n",
    "warp_tile_k",
    "k_block_per_cu",
    "pipeline",
    "epilogue",
    "scheduler",
    "pad_m",
    "pad_n",
    "pad_k",
    "persistent",
)
_SCALARS = (bool, int, float, str, type(None))

# Host bytes of a problem's cache entry (run_one_mx_gemm_kernel._search_host_data):
# packed A and B (MX_INPUT_BYTES per element), one e8m0 scale per SCALE_BLOCK
# elements, and the fp16 reference.
MX_INPUT_BYTES = {"fp4": 0.5, "fp8": 1.0}
MX_REF_BYTES = 2
# Peak host bytes of computing it, besides the entry and what a reading call
# needs: an estimate from the arrays make_inputs and mx_gemm_reference hold at
# once (fp32 dequantized A and B, their repeated scales and scaled copies, the
# fp32 product), not a measurement.
MX_COMPUTE_BYTES_PER_INPUT = 28
MX_COMPUTE_BYTES_PER_OUTPUT = 8


def mx_record(cfg) -> dict:
    """The scalar fields of ``cfg`` the search space is built from: RECORD_FIELDS
    and, for a pipeline with an extension, every key of its normalized tuning
    (a tuple or list ``key`` as ``key_0``, ``key_1``, ...). Raises ValueError for
    a tuning value of another kind, which a record cannot hold."""
    rec = {f: getattr(cfg, f) for f in RECORD_FIELDS}
    extension = mx_pipeline_extension(cfg.pipeline)
    if extension is None:
        return rec
    for key, value in extension.normalize_tuning(cfg.tuning).items():
        parts = (
            {f"{key}_{i}": v for i, v in enumerate(value)}
            if isinstance(value, (list, tuple))
            else {key: value}
        )
        for name, v in parts.items():
            if not isinstance(v, _SCALARS):
                raise ValueError(
                    f"{cfg.pipeline} tuning {key}={value!r}: a search record holds "
                    "scalars and flat lists of them only"
                )
            rec[name] = v
    return rec


def mx_host_entry_bytes(problem, dtype) -> int:
    """Bytes of ``problem``'s host cache entry for ``dtype`` inputs."""
    m, n, k = problem["M"], problem["N"], problem["K"]
    each = MX_INPUT_BYTES.get(dtype, 1.0)
    return int((m + n) * k * each) + (m + n) * (k // SCALE_BLOCK) + MX_REF_BYTES * m * n


def mx_host_compute_bytes(problem, dtype) -> int:
    """Peak bytes of a worker that computes ``problem``'s host data (a
    preparation, or a call without an entry)."""
    m, n, k = problem["M"], problem["N"], problem["K"]
    return (
        mx_host_entry_bytes(problem, dtype)
        + MX_COMPUTE_BYTES_PER_INPUT * (m + n) * k
        + MX_COMPUTE_BYTES_PER_OUTPUT * m * n
        + gemm_search.host_read_bytes(problem)
    )


def check_search_options(args) -> SearchSettings:
    """The validated ``--search-config`` of an MX driver run (SettingsError
    otherwise, see ``adaptive_search.check_search_options``)."""
    return adaptive_search.check_search_options(args, CONFLICTS)


class MxGemmSearchAdapter(GemmSearchAdapter):
    """``OperationAdapter`` for MX GEMM (see the module docstring); the
    arguments are ``GemmSearchAdapter``'s, ``configs`` MX configs."""

    def __init__(self, args, hooks: DriverHooks, problems, configs, eligible,
                 devices, worker, out_dir, context=None, build_timeout=None,
                 cache=None):
        super().__init__(args, hooks, problems, configs, eligible, devices, worker,
                         out_dir, context, build_timeout, cache)
        # Preparations get self.arch only: they also need the inputs' dtype and init.
        inputs = {"dtype": args.dtype, "init": args.init}
        self.arch.update(inputs)
        self.extra.update(inputs)

    def _cand(self, cfg) -> Candidate:
        c = self.cands.get(cfg.name)
        if c is None:
            c = Candidate(cfg.name, cfg.name, self.hooks.record(cfg), cfg)
            self.cands[cfg.name] = c
        return c

    def _build_configs(self, cands: Sequence[Candidate]) -> list:
        return [c.original_config for c in cands]

    def _build_timeout_for(self, cands: Sequence[Candidate]):
        return self.build_timeout

    def _entry_bytes(self, problem) -> int:
        return mx_host_entry_bytes(problem, self.args.dtype)

    def _compute_bytes(self, problem) -> int:
        return mx_host_compute_bytes(problem, self.args.dtype)

    def context(self) -> dict:
        a = self.args
        files = [*self._context.get("configs", ()), a.problems, a.pairs]
        domain = {k: [c.kernel_name for c in v] for k, v in self.eligible.items()}
        notes = ["candidates are the pairs a full run measures when every kernel builds"]
        if a.shape_specialize:
            notes.append("configs whose pipeline has shape traits are fitted to each "
                         "problem; a candidate's record holds its fitted traits")
        if a.pairs:
            notes.append(f"--pairs {a.pairs} restricts the problems to its keys and "
                         "the candidates to its pairs")
        if a.max_kernels:
            notes.append(f"--max-kernels {a.max_kernels} limits the expansion")
        if a.max_instances:
            notes.append(f"--max-instances {a.max_instances} samples each config "
                         f"(seed {a.seed})")
        if self.repeated:
            notes.append(f"repeated problems searched once: {sorted(set(self.repeated))}")
        flops = adaptive_search.HOST_REFERENCE_FLOPS
        rate = gemm_search.host_input_rate(a.dtype)
        each = MX_INPUT_BYTES.get(a.dtype, 1.0)
        return {
            **self._context,
            "dtype": a.dtype,
            "init": a.init,
            "problems_file": a.problems,
            "pairs_file": a.pairs,
            "max_kernels": a.max_kernels,
            "max_instances": a.max_instances,
            "shape_specialize": a.shape_specialize,
            "devices": self.devices,
            "measurement": {
                "verify": True, "verify_tol": a.verify_tol, "batch_size": 1,
                "kernel_timeout": a.kernel_timeout,
                "timeout_s": f"kernel_timeout + ceil(2*M*N*K / {flops:g} "
                             f"+ (M+N)*K * {rate:g}) per call",
                "check_identity": True, "host_cache": self.host_cache,
                "inputs": f"init {a.init}, seeds 42 (A, B) and 43 (scales): the same "
                          "for every kernel of a problem",
                "host_memory": {
                    "entry_bytes": f"(M+N)*K*{each:g} + (M+N)*(K/{SCALE_BLOCK}) + "
                                   f"{MX_REF_BYTES}*M*N",
                    "computing_bytes": f"entry + (M+N)*K*{MX_COMPUTE_BYTES_PER_INPUT} "
                                       f"+ {MX_COMPUTE_BYTES_PER_OUTPUT}*M*N + reading",
                    "reading_bytes": f"{gemm_search.HOST_OUTPUT_BYTES - 4}*M*N + "
                                     f"{gemm_search.HOST_FIXED_BYTES}",
                },
            },
            "build": {"workers": a.workers,
                      "build_timeout": self.build_timeout,
                      "build_timeout_applies_to": "each codegen and compile step"
                      if self.build_timeout else "the build function's own limits"},
            **adaptive_search.source_info(files, domain),
            "domain_notes": notes,
        }


def run_mx_gemm_search(args, settings: SearchSettings, hooks: DriverHooks, *,
                       problems, configs, eligible, devices, worker,
                       context=None) -> int:
    """The MX driver's search mode (``adaptive_search.run_search``): its exit code."""
    with host_cache.run_cache(settings.host_cache) as cache:
        adapter = MxGemmSearchAdapter(args, hooks, problems, configs, eligible, devices,
                                      worker, args.search_output_dir, context,
                                      settings.build_timeout_s, cache)
        return adaptive_search.run_search(adapter, settings, args.search_output_dir,
                                          devices, pair_loader=hooks.load_pairs,
                                          prior_loader=read_ranked_csv)


__all__ = [
    "CONFLICTS",
    "DriverHooks",
    "MxGemmSearchAdapter",
    "SettingsError",
    "check_search_options",
    "mx_host_compute_bytes",
    "mx_host_entry_bytes",
    "mx_record",
    "run_mx_gemm_search",
]

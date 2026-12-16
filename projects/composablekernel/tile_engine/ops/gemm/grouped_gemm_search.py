# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Adaptive search binding for the grouped GEMM dispatcher driver.

Use GEMM's build locks, errors, artifact store and per-launch build keys.
Only the domain and the measurement differ: an ordered list of groups is
indivisible, with one kernel, one timing and a check of *every* output.
"""

import gemm_full_benchmark as gfb
import gemm_search
import adaptive_search
import host_cache
from codegen_common import gemm_contiguous_dims
from gemm_vector_fallback import _tile_fits


def _record(cfg):
    """The mixed domain needs to distinguish reductions, budgets and TDM rings."""
    streamk = cfg.variant == "grouped_stream_k"
    return {
        **gfb._kernel_record(cfg),
        "variant": cfg.variant,
        "reduction_strategy": cfg.reduction_strategy if streamk else "none",
        "budget_pct": getattr(cfg, "budget_pct", 0),
        "num_slots": cfg.num_slots,
        "publish_lag": cfg.publish_lag,
        "run_ahead": cfg.run_ahead,
    }


def _fits(cfg, widths, dims, contiguous):
    """Apply GEMM's necessary launch checks to *each* distinct shape."""
    return all(
        _tile_fits(cfg, shape)
        and all(shape[d] % w == 0 for d, w in zip(contiguous, widths))
        for shape in dims
    )


class GroupedGemmSearchAdapter(gemm_search.GemmSearchAdapter):
    def __init__(self, args, settings, hooks, problems, configs, worker, cache):
        # Initialize the shared GEMM build/measurement infrastructure without
        # its M,N,K domain. There is no single triple representing a group list.
        visible = worker[1].get("HIP_VISIBLE_DEVICES") or "default"
        super().__init__(
            args,
            hooks,
            problems=(),
            configs=(),
            eligible=(),
            devices=[visible.split(",")[0]],
            worker=worker,
            out_dir=args.search_output_dir,
            build_timeout=settings.build_timeout_s,
            cache=cache,
        )
        candidates = [(self._cand(c), c.effective_vector_sizes) for c in configs]
        contiguous = gemm_contiguous_dims(args.layout)
        for problem in problems:
            key = hooks.problem_key(problem)
            if key in self.problems:
                self.repeated.append(key)
                continue
            self.problems[key] = problem
            shapes = dict.fromkeys(map(tuple, problem["groups"]))
            dims = [dict(m=m, n=n, k=k) for m, n, k in shapes]
            self.eligible[key] = [
                c
                for c, widths in candidates
                if _fits(c.original_config, widths, dims, contiguous)
            ]
            if not self.eligible[key]:
                print(
                    f"  [search] {key}: no kernel fits all groups; check padding, "
                    "vector widths, epilogues and --max-kernels"
                )

    def context(self):
        a = self.args
        domain = {key: [c.kernel_name for c in cs] for key, cs in self.eligible.items()}
        return {
            "arch": a.arch,
            "dtype": a.dtype,
            "layout": a.layout,
            "variants": sorted(
                {c.original_config.variant for c in self.cands.values()}
            ),
            "configs": a.configs,
            "max_kernels": a.max_kernels,
            "problems_file": a.problems,
            "problems": self.problems,
            "repeated_problems": self.repeated,
            "devices": self.devices,
            "budget_pct": a.budget_pct,
            "reduction_strategy": a.reduction_strategy,
            "build": {"workers": a.workers, "build_timeout_s": self.build_timeout},
            "measurement": {
                "verify": True,
                "verify_tol": a.verify_tol,
                "batch_size": 1,
                "check_identity": True,
                "kernel_timeout": a.kernel_timeout,
                "host_cache": self.host_cache,
            },
            **adaptive_search.source_info(
                [*a.configs, a.problems, a.search_config], domain
            ),
        }

    def _guard_memory(self, key):
        """Allow one working set for the whole launch, plus any tmpfs cache write."""
        if key in self.checked:
            return
        self.checked.add(key)
        dtype = self.args.dtype
        need = gemm_search.HOST_FIXED_BYTES
        entry = 0
        for m, n, k in self.problems[key]["groups"]:
            shape = {"M": m, "N": n, "K": k}
            need += (
                gemm_search.host_compute_bytes(shape, dtype)
                - gemm_search.HOST_FIXED_BYTES
            )
            entry += gemm_search.host_entry_bytes(shape, dtype)
        kept = (
            adaptive_search.entries_to_come(
                self.host_cache, {key: self.problems[key]}, lambda _: entry
            )
            if self.tmpfs
            else 0
        )
        why = adaptive_search.calls_memory_error(1, need, False, self.memory(), kept)
        if why:
            self.skipped[key] = why

    def _run(self, reqs, kind):
        """Both discovery and confirmation arrive here after artifact checks."""
        rows, outcomes = [], []
        for req in reqs:
            key = req.problem_key
            self._guard_memory(key)
            if key in self.skipped:
                row = {"status": adaptive_search.HOST_MEMORY, "diag": self.skipped[key]}
            else:
                cfg = self.cands[req.candidate_key].original_config
                lib = self.store.path(self._artifact(req))
                (row,) = self.hooks.measure(
                    self.problems[key],
                    [(cfg, lib)],
                    self.margs,
                    (self.worker_path, self.base_env),
                    host_cache=self.host_cache,
                )
                if row["status"] == adaptive_search.HOST_MEMORY:
                    self.skipped[key] = row["diag"]
            rows.append(
                {
                    "call_id": req.call_id,
                    "trial_uid": req.trial_uid,
                    "problem": key,
                    "kernel": req.kernel_name,
                    **row,
                }
            )
            status = row["status"]
            if status != "ok":
                print(
                    f"  [search] {kind} {key} {req.kernel_name}: {status}: {row['diag']}",
                    flush=True,
                )
            outcomes.append(
                adaptive_search.PairOutcome(
                    req,
                    "run_error" if status == "unsupported" else status,
                    row.get("latency_ms"),
                    row.get("diag", ""),
                    device=self.devices[0],
                )
            )
        self.calls.write_json(self.calls.new(kind, ".json"), {"requests": rows})
        return outcomes


def run_grouped_search(args, settings, problems, configs, worker, problem_key, measure):
    hooks = gemm_search.DriverHooks(
        build=gfb.setup_multiple_gemm_dispatchers,
        measure=measure,
        record=_record,
        problem_key=problem_key,
        load_pairs=gfb.load_pair_list,
        build_reason=gfb.build_failure_summary,
        build_dir=gfb.get_build_dir(),
    )
    with host_cache.run_cache(settings.host_cache) as cache:
        adapter = GroupedGemmSearchAdapter(
            args, settings, hooks, problems, configs, worker, cache
        )
        return adaptive_search.run_search(
            adapter,
            settings,
            args.search_output_dir,
            adapter.devices,
            pair_loader=hooks.load_pairs,
        )

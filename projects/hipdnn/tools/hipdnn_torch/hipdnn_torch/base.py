# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""
hipdnn_torch.base -- the generic op-override machinery.

:class:`OpOverride` monkeypatches one ``torch.nn.functional`` entry point to route
onto the hipDNN engine, with everything the concrete overrides
(:mod:`~hipdnn_torch.linear`, :mod:`~hipdnn_torch.conv`, :mod:`~hipdnn_torch.layernorm`,
:mod:`~hipdnn_torch.rmsnorm`, :mod:`~hipdnn_torch.activation`, :mod:`~hipdnn_torch.sdpa`)
share:

  * ``install()`` / ``uninstall()`` -- patch/restore the functional symbol
    (patching ``torch.nn.functional.<op>`` covers ``F.<op>`` too, since ``F`` *is*
    that module; ``nn.Module`` forwards resolve the functional by attribute lookup
    at call time, so one patch catches them all);
  * a per-shape graph cache and the identical build -> pin-the-engine ->
    ``check_support`` -> ``build_plans`` sequence, factored into :meth:`_cached_graph`.
    A miss runs under ``state.lock`` (double-checked after acquiring it) because the
    handle is one process-global resource every installed override and thread
    shares, and binds the handle to torch's current CUDA stream before building;
    a cache hit never takes the lock;
  * hard-pinned execution (:meth:`_execute`), which also binds the handle to
    torch's current CUDA stream under ``state.lock``, before executing, when that
    stream differs from the one last bound (:meth:`_bind_stream`, shared with the
    build path);
  * the **native fallback with logging** the whole layer exists to give you: every
    call the engine can't claim goes back to real PyTorch, is counted, and is
    logged with the *reason* -- either the failed gate predicate or the caught
    exception. That per-reason tally (:meth:`format_report`) is the actionable
    "what is hipDNN still missing" list;
  * :meth:`_grad_stop`, the training-mode native-routing stop every override
    except :class:`~hipdnn_torch.sdpa.SdpaOverride` calls after its own gate:
    under grad mode, any non-``None`` operand that requires grad routes the
    whole call native, since this layer builds no backward graph for anything
    but SDPA and autograd must still get a real ``grad_fn`` for the others.

A concrete override subclasses this, sets :attr:`op_name`, and implements:

  * ``_call(self, real, *args, **kwargs)`` -- the drop-in replacement. It gates,
    then either builds/executes a graph (calling :meth:`note_aot` with the graph
    entry's ``engine``) or defers to ``real(...)`` (calling :meth:`note_native`
    with a reason).
  * ``_graph(self, ...)`` -- build and return a hipDNN ``Graph`` with tensors, the
    op, and the output uid set (but NOT yet ``build_operation_graph``'d);
    :meth:`_cached_graph` finalises and caches it.

Census keys for an op that can run under autograd carry a prefix: ``GRAD_PREFIX``
("grad ") marks a grad-eligible forward row, ``BWD_PREFIX`` ("bwd ") marks a
backward row. :meth:`OpOverride.totals` sums every row NOT prefixed ``bwd ``;
:meth:`OpOverride.bwd_totals` sums only the ``bwd `` rows, so forward and backward
coverage can be read -- and gated on -- independently.

Stability: this module is internal and may change, including :class:`OpOverride`,
:meth:`OpOverride.note_aot` and :class:`~hipdnn_torch.bootstrap.State`. The stable
surface is ``hipdnn_torch.__all__`` plus the census accessors ``totals()``,
``bwd_totals()``, ``census()`` and ``fallback_reasons()`` on the instances
``hipdnn_torch.overrides()`` returns.
"""

import logging

from . import bootstrap as _bootstrap

log = logging.getLogger("hipdnn_torch")

# Reverse id->name for the engines we co-load. The shipped bindings'
# engine_id_to_name() registry can predate a plugin engine and return '' for it,
# so we resolve the selected engine's id through this local table first.
_KNOWN_ENGINES = (
    "AOT_CATALOG_ENGINE",
    "ASM_SDPA_ENGINE",
    "HIPBLASLT_ENGINE",
    # Retired: no current hip-kernel-provider offers it, but an older plugin build still may.
    "HIP_MLOPS_ENGINE",
    "MIOPEN_ENGINE",
    "MIOPEN_ENGINE_DETERMINISTIC",
    # The HIP MLOps operations on the kernel ingestor, which replaced HIP_MLOPS_ENGINE.
    "hipkernel:BatchnormBackward",
    "hipkernel:BatchnormInference",
    "hipkernel:BatchnormTraining",
    "hipkernel:LayernormBwd",
    "hipkernel:LayernormFwd",
    "hipkernel:ResampleBwd",
    "hipkernel:ResampleFwd",
    "hipkernel:RmsNormBwd",
    "hipkernel:RmsNormFwd",
)
_ID_TO_NAME = {_bootstrap._fnv1a64(n): n for n in _KNOWN_ENGINES}

#: Census-key prefix for a grad-eligible forward row (the call may run a backward).
GRAD_PREFIX = "grad "
#: Census-key prefix for a backward row.
BWD_PREFIX = "bwd "


def _engine_name(hipdnn, engine_id, handle=None) -> str:
    """Best-effort id -> engine name: the ``handle``'s own registry first
    (resolves a co-loaded plugin engine via ``hipdnnGetEngineNameById_ext``; a
    wheel without ``Handle.engine_id_to_name`` is caught and skipped), then the
    local table, then the bindings' module-level registry (built-ins only), then
    the raw hex id."""
    if handle is not None:
        try:
            got = handle.engine_id_to_name(engine_id)
            if got:
                return got
        except Exception:  # noqa: BLE001 -- old wheel, no Handle method
            pass
    name = _ID_TO_NAME.get(engine_id)
    if name:
        return name
    try:
        got = hipdnn.engine_id_to_name(engine_id)
        if got:
            return got
    except Exception:  # noqa: BLE001 -- registry lookup is best-effort
        pass
    return hex(engine_id & 0xFFFFFFFFFFFFFFFF)


class NotApplicable(RuntimeError):
    """Internal: the engine cannot serve this graph/shape. Always caught and
    turned into a native fallback -- never escapes to the model."""


class OpOverride:
    #: ``torch.nn.functional`` attribute this override patches, e.g. ``"linear"``.
    op_name = None

    def __init__(self):
        self._installed = False
        self._real = None
        # graph-key -> {"graph", "ws"} for shapes the engine serves. Grows once
        # per distinct shape and holds hipDNN Graph objects (GPU resources); it
        # is never evicted. Fine for a bring-up tool whose shape set is bounded,
        # but a very-many-shapes, long-running process would accumulate memory.
        self._graph_cache = {}
        self._nope_cache = {}  # graph-key -> reason, for shapes the engine rejects
        self._census = {}  # census-key -> {"aot": int, "native": int, **extras}
        self._fallbacks = {}  # reason -> count (the "gaps" tally)
        self.state = None  # bootstrap.State, set on install()

    # -- convenience --------------------------------------------------------
    @property
    def installed(self) -> bool:
        return self._installed

    def _tok(self, dtype) -> str:
        """Short, stable census token for a dtype. Derived generically from the
        dtype's name (``torch.bfloat16`` -> ``bf16``, ``torch.float8_e4m3fn`` ->
        ``f8_e4m3fn``) so any dtype -- including ones added later -- renders sensibly
        without a hardcoded table."""
        name = getattr(dtype, "__name__", None) or str(dtype)
        if name.startswith("torch."):
            name = name[len("torch.") :]
        # float32->f32, float16->f16, bfloat16->bf16, float8_e4m3fn->f8_e4m3fn
        name = name.replace("bfloat", "bf").replace("float", "f")
        return name

    def _grad_stop(self, *tensors) -> str | None:
        """Native-routing stop for every op except SDPA: under grad mode,
        a non-``None`` operand that requires grad means a backward would have
        to run through this op, and this override never builds one. Checked in
        that order -- ``is_grad_enabled()`` first, since a parameter keeps
        ``requires_grad`` under ``no_grad``/``inference_mode`` and must not
        stop a call that cannot backward anyway."""
        if not self.state.torch.is_grad_enabled():
            return None
        for t in tensors:
            if t is not None and t.requires_grad:
                return "autograd: grad enabled and operand requires grad (no backward)"
        return None

    # -- graph cache lookups (lock-free reads, as a cache hit in _cached_graph) --
    def _known_decline(self, key) -> str | None:
        """The reason :meth:`_cached_graph` remembered for rejecting ``key``
        (:attr:`_nope_cache`), or ``None`` when ``key`` has not been rejected.
        Takes no lock."""
        return self._nope_cache.get(key)

    def _is_cached(self, key) -> bool:
        """Whether :meth:`_cached_graph` already built and cached ``key``.
        Takes no lock."""
        return key in self._graph_cache

    # -- graph build / execute (shared across every op) ---------------------
    def _cached_graph(self, key, build, describe, device):
        """Return a cached ``{"graph", "ws", "engine"}`` for ``key``; on a miss,
        call ``build()`` (subclass returns a wired-but-unbuilt ``Graph``), run the
        shared finalise sequence, and cache it. ``describe`` is a short shape
        string for the not-applicable message; ``device`` is the device whose
        current CUDA stream the handle is bound to before the build.

        **Cache-key invariant:** since the overrides build from each tensor's actual
        dims + strides + per-tensor dtype (no forced layout/dtype), the ``key`` a
        subclass passes *must* encode all three -- dim tuples, stride tuples, and
        dtypes (plus any op params baked into the graph). Two calls with identical
        dims but different layout/dtype build *different* graphs; a coarser key would
        collide and run the first graph against the second's mismatched pointers.

        A shape the engine rejects is remembered too (:attr:`_nope_cache`): the
        Python gate is coarse, so a key can pass the gate yet fail here, and
        re-running the (non-trivial) ``build_operation_graph`` /
        ``get_ranked_engine_ids`` probe on every call would be wasteful. The
        rejection reason is cached and re-raised immediately on later calls, so
        each such shape probes once and then falls back cheaply.

        **Locking:** a cache hit (``_graph_cache`` or ``_nope_cache``) takes no
        lock. A miss runs the whole build sequence under ``self.state.lock``,
        re-checking both caches right after acquiring it -- another thread may
        have finished the same build while this one waited for the lock -- since
        ``build_operation_graph`` .. ``build_plans`` can mutate shared
        plugin-handle state and the handle is one process-global resource.

        **Stream binding:** before building, the miss path binds the handle to
        torch's current stream on ``device`` (:meth:`_bind_stream`), exactly as
        :meth:`_execute` does, so the build never runs against a stale stream
        left bound by an earlier call. A ``set_stream`` failure raises
        ``NotApplicable("set_stream: ...")`` without touching
        :attr:`_nope_cache`: it says nothing about whether the engine serves the
        shape, so a later call on a working stream builds normally."""
        entry = self._graph_cache.get(key)
        if entry is not None:
            return entry
        nope = self._nope_cache.get(key)
        if nope is not None:
            raise NotApplicable(nope)

        st = self.state
        with st.lock:
            entry = self._graph_cache.get(key)
            if entry is not None:
                return entry
            nope = self._nope_cache.get(key)
            if nope is not None:
                raise NotApplicable(nope)

            self._bind_stream(device)

            try:
                g = build()

                err = g.build_operation_graph(st.handle)
                if err.is_bad():
                    raise NotApplicable(f"build_operation_graph: {err.get_message()}")

                # No engine claiming the graph is a clean decline, not an error. Most
                # backends signal that with an empty ranking; some (this gfx1151
                # nightly's binding) instead RAISE "Failed to get ranked engine ids:
                # No engine configurations available for the graph". Translate either
                # form to NotApplicable so the op's fallback ladder (e.g. linear's
                # fused-bias -> matmul-only rung) runs instead of aborting to full
                # native -- an unclaimed fused graph must not sink the matmul.
                try:
                    ranked = g.get_ranked_engine_ids([st.hipdnn.HeuristicMode.FALLBACK])
                except (
                    Exception
                ) as err:  # noqa: BLE001 -- ranking probe failure == no engine
                    raise NotApplicable(f"get_ranked_engine_ids raised: {err}")
                if not ranked:
                    raise NotApplicable(f"no engine applicable for {describe}")

                if st.select_mode == "default":
                    # Hand the graph to hipDNN and let it select across every loaded
                    # engine. The backend Config policy (HIPDNN_HEUR_CONFIG_PATH)
                    # participates here, so a rule file can decide the engine per
                    # graph/shape without any code change.
                    err = g.create_execution_plans([st.hipdnn.HeuristicMode.FALLBACK])
                    if err.is_bad():
                        raise NotApplicable(
                            f"create_execution_plans: {err.get_message()}"
                        )
                else:  # force: pin the configured engine, bypassing ranking
                    if st.engine_id not in ranked:
                        raise NotApplicable(
                            f"{st.engine_name} not applicable for {describe}"
                        )
                    err = g.create_execution_plan_ext(st.engine_id)
                    if err.is_bad():
                        raise NotApplicable(
                            f"create_execution_plan_ext: {err.get_message()}"
                        )

                err = g.check_support()
                if err.is_bad():
                    raise NotApplicable(f"check_support: {err.get_message()}")
                err = g.build_plans()
                if err.is_bad():
                    raise NotApplicable(f"build_plans: {err.get_message()}")

                # Ground-truth winner of the (built) plan -- the engine that will run.
                try:
                    engine = _engine_name(
                        st.hipdnn, g.get_execution_plan_engine_id(), st.handle
                    )
                except Exception:  # noqa: BLE001 -- fall back to the pinned name
                    engine = st.engine_name if st.select_mode == "force" else "?"
            except NotApplicable as na:
                self._nope_cache[key] = str(na)
                raise

            entry = {"graph": g, "ws": g.get_workspace_size(), "engine": engine}
            self._graph_cache[key] = entry
            return entry

    def _bind_stream(self, device) -> None:
        """Bind the shared handle to torch's current CUDA stream on ``device``
        when that stream differs from ``self.state.bound_stream``. The caller
        holds ``self.state.lock``. A ``set_stream`` failure raises
        ``NotApplicable("set_stream: ...")`` and leaves ``bound_stream``
        unchanged."""
        st = self.state
        sid = st.torch.cuda.current_stream(device).cuda_stream
        if sid != st.bound_stream:
            try:
                st.handle.set_stream(sid)
            except Exception as ex:  # noqa: BLE001 -- treat as a decline
                raise NotApplicable(f"set_stream: {ex}")
            st.bound_stream = sid

    def _execute(self, entry, variant_pack, device) -> None:
        """Allocate the workspace (if any), bind the handle to torch's current
        CUDA stream if it changed (:meth:`_bind_stream`), and run the pinned
        plan, all under ``self.state.lock`` (the handle is one process-global
        resource). ``variant_pack`` maps uid -> device pointer (int); the
        workspace is an int pointer, 0 == none."""
        st = self.state
        ws = entry["ws"]
        workspace = (
            st.torch.empty(ws, dtype=st.torch.uint8, device=device) if ws > 0 else None
        )
        ws_ptr = workspace.data_ptr() if workspace is not None else 0
        with st.lock:
            self._bind_stream(device)
            err = entry["graph"].execute(st.handle, variant_pack, ws_ptr)
        if err.is_bad():
            raise NotApplicable(f"execute: {err.get_message()}")

    # -- census + fallback logging ------------------------------------------
    def _row(self, key) -> dict:
        return self._census.setdefault(key, {"aot": 0, "native": 0})

    def _locked(self, update) -> None:
        """Run ``update()`` under ``self.state.lock``; unlocked when
        ``self.state`` is ``None`` (a CPU test constructs an override with no
        bootstrap)."""
        if self.state is None:
            update()
        else:
            with self.state.lock:
                update()

    def note_aot(self, key, engine, **extras) -> None:
        """Count a call served by the engine. ``engine`` is the name the
        winning :meth:`_cached_graph` entry recorded at build time
        (``entry["engine"]``); when truthy it is added to the row's ``engines``
        set so ``default`` runs show *which* engine served each shape. ``extras``
        are extra integer counters folded into the row (e.g. ``biased=1``,
        ``weightless=1``). Counters update under ``self.state.lock`` so counts
        asserted under concurrent calls are exact."""

        def _update():
            row = self._row(key)
            row["aot"] += 1
            if engine:
                row.setdefault("engines", set()).add(engine)
            for name, val in extras.items():
                row[name] = row.get(name, 0) + int(val)

        self._locked(_update)

    def note_native(self, key, reason, level=logging.INFO) -> None:
        """Count + log a native fallback. ``reason`` is a short human string (the
        failed gate or the exception); it is tallied for :meth:`format_report`.
        Gate declines log at INFO, unexpected exceptions at WARNING. Counters
        update under ``self.state.lock`` as :meth:`note_aot` does."""

        def _update():
            self._row(key)["native"] += 1
            self._fallbacks[reason] = self._fallbacks.get(reason, 0) + 1

        self._locked(_update)
        log.log(level, "%s -> native fallback [%s]: %s", self.op_name, key, reason)

    # -- install / uninstall ------------------------------------------------
    def install(self) -> None:
        if self._installed:
            return
        self.state = _bootstrap.bootstrap()
        functional = self.state.torch.nn.functional
        self._real = getattr(functional, self.op_name)
        real = self._real

        def wrapper(*args, **kwargs):
            return self._call(real, *args, **kwargs)

        setattr(functional, self.op_name, wrapper)
        self._installed = True

    def uninstall(self) -> None:
        if not self._installed:
            return
        setattr(self.state.torch.nn.functional, self.op_name, self._real)
        self._installed = False

    def _call(self, real, *args, **kwargs):
        raise NotImplementedError

    # -- reporting ----------------------------------------------------------
    # Every reader copies the census under ``self.state.lock`` (see
    # :meth:`_snapshot`) and works on the copy, so a reader never iterates a
    # dict a concurrent :meth:`note_aot` / :meth:`note_native` is growing, and a
    # returned census does not change after later writes. No reader runs while
    # the lock is held, so the non-reentrant lock is taken once per call.
    def _snapshot(self):
        """Return ``(census, fallbacks)`` copied under ``self.state.lock``
        (unlocked when ``self.state`` is ``None``, as :meth:`_locked`). Each
        row is a new dict and its ``engines`` set a new set."""
        out = {}

        def _copy():
            rows = {}
            for key, row in self._census.items():
                row = dict(row)
                if "engines" in row:
                    row["engines"] = set(row["engines"])
                rows[key] = row
            out["census"] = rows
            out["fallbacks"] = dict(self._fallbacks)

        self._locked(_copy)
        return out["census"], out["fallbacks"]

    def reset(self) -> None:
        def _clear():
            self._census.clear()
            self._fallbacks.clear()

        self._locked(_clear)

    def census(self) -> dict:
        return self._snapshot()[0]

    def totals(self):
        return _sum_rows(self._snapshot()[0], bwd=False)

    def bwd_totals(self):
        return _sum_rows(self._snapshot()[0], bwd=True)

    def fallback_reasons(self) -> dict:
        return self._snapshot()[1]

    def format_report(self) -> str:
        """Human-readable per-shape census + the ranked fallback-reason tally.
        Prints a ``BWD TOTAL`` line (summing the ``bwd `` rows, see
        :meth:`bwd_totals`) only when the census holds any backward row. Every
        line comes from one snapshot, so the totals match the rows printed."""
        census, fallbacks = self._snapshot()
        if not census:
            return f"{self.op_name}: (no intercepted calls)"

        aot, native = _sum_rows(census, bwd=False)
        bwd_rows = [k for k in census if k.startswith(BWD_PREFIX)]
        extras = sorted(
            {
                k
                for r in census.values()
                for k in r
                if k not in ("aot", "native", "engines")
            }
        )
        lines = [f"{self.op_name} intercept census (shape -> aot / native):"]
        for key in sorted(census):
            row = census[key]
            tail = "".join(f"  {e}={row[e]}" for e in extras if row.get(e))
            engines = row.get("engines")
            if engines:
                tail += "  engine=" + ",".join(sorted(engines))
            lines.append(
                f"  {key:34s}  aot={row['aot']:5d}  native={row['native']:5d}{tail}"
            )
        lines.append(f"  {'TOTAL':34s}  aot={aot:5d}  native={native:5d}")
        if bwd_rows:
            bwd_aot, bwd_native = _sum_rows(census, bwd=True)
            lines.append(
                f"  {'BWD TOTAL':34s}  aot={bwd_aot:5d}  native={bwd_native:5d}"
            )
        if fallbacks:
            lines.append("  fallback reasons (why calls went native -- gaps to close):")
            for reason, cnt in sorted(fallbacks.items(), key=lambda kv: -kv[1]):
                lines.append(f"    {cnt:5d}  {reason}")
        return "\n".join(lines)


def _sum_rows(census, bwd):
    """``(aot, native)`` summed over the ``bwd `` rows of ``census`` when
    ``bwd``, else over every other row."""
    rows = [r for k, r in census.items() if k.startswith(BWD_PREFIX) == bwd]
    return sum(r["aot"] for r in rows), sum(r["native"] for r in rows)

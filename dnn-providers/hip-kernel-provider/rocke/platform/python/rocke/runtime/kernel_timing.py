"""Kernel-time measurement: the sum of the GPU durations of every launch.

:func:`time_launches_kernels` is the ``kernels`` protocol of the benchmarks'
``--timing`` option. Where ``staged`` puts one event pair around a whole call
(so a sample also holds the launch gaps between the call's kernels and the
fixed cost of the pair itself), this one times each kernel the call launches
on its own and adds the durations up. That is how MIOpenDriver reports a
solution's time (the sum of the kernel times of everything it launched, its
fill and transpose kernels included, host gaps excluded), so the two compare
like for like on small problems, where the fixed per-call cost is a large part
of a staged sample.

How each launch is timed:

* a kernel goes through ``hipExtModuleLaunchKernel`` with a start and a stop
  event. HIP takes both timestamps from the dispatch itself, so their
  difference is the kernel's own begin-to-end time -- the same number a
  kernel trace (``rocprofv3 --kernel-trace``) reports, and the one MIOpen's
  profiling handle reads;
* a ``hipMemsetAsync`` (the zero fill a split-K or stream-K reduction needs)
  has no event-carrying variant, so it is bracketed by two recorded events,
  less the time an empty pair measures on the same stream (calibrated once
  per measurement).

Both are event measurements and still carry a fixed cost of roughly a
microsecond per launch next to a kernel trace's dispatch timestamps --
the same cost MIOpenDriver's own number carries, as it reads the same events.
For an exact like-for-like comparison, run the sweep under
``benchmarks.common.kernel_trace_times`` (``rocprofv3``): every tagged timed
call is a ROCTx range, and the tool replaces the in-process sums with the
trace's.

Only launches made through :mod:`rocke.runtime.hip_module` are seen; a call
that reaches the GPU another way (another library, a cluster launch) raises
rather than being reported short.
"""

from __future__ import annotations

import ctypes
from contextlib import contextmanager
from typing import Any, Callable, Iterator, List, Optional, Tuple

from . import hip_module as _hm

_hipExtModuleLaunchKernel = _hm._b(
    "hipExtModuleLaunchKernel",
    _hm._HipFunctionHandle,
    ctypes.c_uint32,  # globalWorkSizeX
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_uint32,  # localWorkSizeX
    ctypes.c_uint32,
    ctypes.c_uint32,
    ctypes.c_size_t,  # sharedMemBytes
    ctypes.c_void_p,  # stream
    ctypes.POINTER(ctypes.c_void_p),
    ctypes.POINTER(ctypes.c_void_p),
    _hm._HipEventHandle,
    _hm._HipEventHandle,
    ctypes.c_uint32,
)


def _value(x) -> int:
    return int(getattr(x, "value", x) or 0)


class KernelRecorder:
    """Times every launch made while :meth:`recording` is active.

    Event pairs are pooled and reused across calls; :meth:`take` reads the
    pairs one call used (after the caller drained the stream) and returns the
    summed milliseconds.
    """

    def __init__(self, runtime: "_hm.Runtime") -> None:
        self._rt = runtime
        self._pool: List[Tuple[_hm.Event, _hm.Event]] = []
        self._used = 0
        self.kinds: List[str] = []
        self._orig_memset: Callable = _hm._hipMemsetAsync
        #: What two events recorded back to back on an idle stream measure;
        #: taken off every fill's bracketed time (see :meth:`calibrate`).
        self.pair_cost_ms = 0.0

    def calibrate(self, stream: int, samples: int = 21) -> float:
        """Measure the cost of an empty event pair on ``stream``.

        A fill is bracketed by two recorded events, and the pair alone
        measures a fixed span even around nothing; the median of ``samples``
        empty pairs is subtracted from each fill so it is not reported as a
        several-times longer kernel than it is.
        """
        from statistics import median

        start, stop = self._rt.event(), self._rt.event()
        try:
            v = []
            for _ in range(samples):
                start.record(stream=stream)
                stop.record(stream=stream)
                stop.synchronize()
                v.append(start.elapsed_to(stop))
        finally:
            start.destroy()
            stop.destroy()
        self.pair_cost_ms = median(v)
        return self.pair_cost_ms

    def _pair(self, kind: str) -> Tuple[_hm.Event, _hm.Event]:
        if self._used == len(self._pool):
            self._pool.append((self._rt.event(), self._rt.event()))
        pair = self._pool[self._used]
        self._used += 1
        self.kinds.append(kind)
        return pair

    def _launch(self, fn, gx, gy, gz, bx, by, bz, shmem, stream, params, extra):
        start, stop = self._pair("kernel")
        b = (_value(bx), _value(by), _value(bz))
        return _hipExtModuleLaunchKernel(
            fn,
            ctypes.c_uint32(_value(gx) * b[0]),
            ctypes.c_uint32(_value(gy) * b[1]),
            ctypes.c_uint32(_value(gz) * b[2]),
            ctypes.c_uint32(b[0]),
            ctypes.c_uint32(b[1]),
            ctypes.c_uint32(b[2]),
            ctypes.c_size_t(_value(shmem)),
            stream,
            params,
            extra,
            start.handle,
            stop.handle,
            ctypes.c_uint32(0),
        )

    def _memset(self, ptr, value, nbytes, stream):
        start, stop = self._pair("memset")
        start.record(stream=_value(stream))
        rc = self._orig_memset(ptr, value, nbytes, stream)
        stop.record(stream=_value(stream))
        return rc

    @staticmethod
    def _cluster(*_a, **_k):
        raise RuntimeError(
            "--timing kernels cannot time a cluster launch "
            "(hipDrvLaunchKernelEx has no event-carrying variant)"
        )

    @contextmanager
    def recording(self) -> Iterator["KernelRecorder"]:
        """Route this module's launches and fills through the recorder."""
        saved = (
            _hm._hipModuleLaunchKernel,
            _hm._hipMemsetAsync,
            _hm._hipDrvLaunchKernelEx,
        )
        self._orig_memset = saved[1]
        _hm._hipModuleLaunchKernel = self._launch
        _hm._hipMemsetAsync = self._memset
        _hm._hipDrvLaunchKernelEx = self._cluster
        try:
            yield self
        finally:
            (
                _hm._hipModuleLaunchKernel,
                _hm._hipMemsetAsync,
                _hm._hipDrvLaunchKernelEx,
            ) = saved

    def take(self) -> float:
        """Summed milliseconds of the launches recorded since the last take.

        The caller must have drained the stream they were queued on.
        """
        total = 0.0
        for kind, (start, stop) in zip(self.kinds, self._pool[: self._used]):
            ms = start.elapsed_to(stop)
            if kind == "memset":
                ms = max(0.0, ms - self.pair_cost_ms)
            total += ms
        self._used = 0
        self.kinds = []
        return total

    def destroy(self) -> None:
        for start, stop in self._pool:
            start.destroy()
            stop.destroy()
        self._pool = []
        self._used = 0


#: Prefix of the marker every tagged timed call is wrapped in.
TRACE_PREFIX = "rocke-kt|"

_ROCTX_NAMES = ("librocprofiler-sdk-roctx.so.1", "libroctx64.so.4")
_roctx_lib: Any = None


def _roctx() -> Any:
    """The ROCTx library, or ``False`` when none can be loaded.

    The markers are only read by a tracer (``rocprofv3 --marker-trace``);
    without one the calls return at once, and without the library at all the
    in-process sums are still measured -- only their attribution in a trace
    is lost.
    """
    global _roctx_lib
    if _roctx_lib is None:
        _roctx_lib = False
        for name in _ROCTX_NAMES:
            try:
                lib = ctypes.CDLL(name)
            except OSError:
                continue
            lib.roctxRangePushA.argtypes = [ctypes.c_char_p]
            lib.roctxRangePushA.restype = ctypes.c_int
            lib.roctxRangePop.argtypes = []
            lib.roctxRangePop.restype = ctypes.c_int
            _roctx_lib = lib
            break
    return _roctx_lib


@contextmanager
def _marked(tag: Optional[str]) -> Iterator[None]:
    lib = _roctx() if tag is not None else False
    if lib:
        lib.roctxRangePushA((TRACE_PREFIX + tag).encode())
    try:
        yield
    finally:
        if lib:
            lib.roctxRangePop()


def time_launches_kernels(
    fn: Callable[[], None],
    *,
    warmup: int,
    iters: int,
    stream: int = 0,
    runtime: Optional["_hm.Runtime"] = None,
    tag: Optional[str] = None,
) -> List[float]:
    """Per-call kernel time of ``fn`` in milliseconds, one sample per call.

    A sample is the sum of the GPU durations of every kernel and fill ``fn``
    queued (see the module docstring); the stream is drained after every call,
    so calls never overlap. ``warmup`` samples are discarded. Raises
    :class:`RuntimeError` when a call launched nothing this module could time
    (a zero would otherwise rank as the fastest candidate).

    With ``tag``, every timed call (not the warmup) is wrapped in a ROCTx
    range named ``TRACE_PREFIX + tag`` that closes after the drain, so every
    kernel the call ran lies inside it in a kernel trace.
    """
    from .launcher import no_fence
    from .torch_interop import resolve_stream

    rt = runtime if runtime is not None else _hm.Runtime()
    stream = resolve_stream(stream)
    rec = KernelRecorder(rt)
    out: List[float] = []
    try:
        rt.sync()
        rec.calibrate(stream)
        with no_fence():
            for i in range(int(warmup) + int(iters)):
                with _marked(tag if i >= warmup else None):
                    with rec.recording():
                        fn()
                    rt.wait_stream(stream)
                if not rec.kinds:
                    raise RuntimeError(
                        "--timing kernels: the call launched nothing through "
                        "rocke.runtime.hip_module"
                    )
                ms = rec.take()
                if i >= warmup:
                    out.append(ms)
    except Exception:
        try:
            rt.sync()
        except Exception:  # noqa: BLE001, S110 - the call's error is the one to see
            pass
        raise
    finally:
        rec.destroy()
    return out

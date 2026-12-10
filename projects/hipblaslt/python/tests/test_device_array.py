# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""DeviceArray: validated host transfers, checked in C++ so calling _core directly is safe too.

The validation tests need no GPU, because every check runs before hipMalloc or hipMemcpy. The
round trips need one.
"""

import ml_dtypes
import numpy as np
import pytest

import hipblaslt

c = hipblaslt._core
rng = np.random.default_rng(20261118)


def _sample(dtype: np.dtype) -> np.ndarray:
    if dtype.itemsize == 1:
        # Every bit pattern, NaNs included; comparisons below are bytewise.
        return np.arange(256, dtype=np.uint8).view(dtype).reshape(16, 16)
    # Random bytes, NaNs and infinities included.
    raw = rng.integers(0, 256, size=15 * dtype.itemsize, dtype=np.uint8)
    return raw.view(dtype).reshape(3, 5)


TYPES = sorted(hipblaslt.DTYPE_TO_NUMPY.items(), key=lambda kv: int(kv[0]))


def test_each_data_type_holds_the_numpy_type_its_name_says():
    # A swapped pair (OCP fp8 for FNUZ, say) would accept data into a buffer that misreads it.
    D = c.DataType
    assert hipblaslt.DTYPE_TO_NUMPY == {
        D.R_32F: np.dtype(np.float32),
        D.R_64F: np.dtype(np.float64),
        D.R_16F: np.dtype(np.float16),
        D.R_16BF: np.dtype(ml_dtypes.bfloat16),
        D.R_8I: np.dtype(np.int8),
        D.R_32I: np.dtype(np.int32),
        D.R_8F_E4M3: np.dtype(ml_dtypes.float8_e4m3fn),
        D.R_8F_E5M2: np.dtype(ml_dtypes.float8_e5m2),
        D.R_8F_E4M3_FNUZ: np.dtype(ml_dtypes.float8_e4m3fnuz),
        D.R_8F_E5M2_FNUZ: np.dtype(ml_dtypes.float8_e5m2fnuz),
    }


def test_mapping_itemsizes_match_the_cpp_side():
    for value, (name, itemsize) in c._host_types().items():
        assert hipblaslt.DTYPE_TO_NUMPY[c.DataType(value)].itemsize == itemsize, name


# --- validation, no GPU needed -------------------------------------------------------------------


def test_dtype_mismatch_is_refused_through_core():
    # The check must live in C++: a check only in the Python wrapper lets this call through.
    with pytest.raises(
        ValueError, match="a float16 array can't go into a DataType.R_32F"
    ):
        c.DeviceArray.from_numpy(np.zeros(4, np.float16), c.DataType.R_32F)


def test_vector_dlpack_elements_are_refused():
    import ctypes

    class DLTensorPrefix(ctypes.Structure):
        _fields_ = [
            ("data", ctypes.c_void_p),
            ("device_type", ctypes.c_int32),
            ("device_id", ctypes.c_int32),
            ("ndim", ctypes.c_int32),
            ("code", ctypes.c_uint8),
            ("bits", ctypes.c_uint8),
            ("lanes", ctypes.c_uint16),
        ]

    # NumPy exports scalar elements. For an empty tensor, changing the number of
    # lanes describes a vector dtype without changing the backing storage.
    capsule = np.empty(0, np.float32).__dlpack__()
    get_pointer = ctypes.pythonapi.PyCapsule_GetPointer
    get_pointer.argtypes = [ctypes.py_object, ctypes.c_char_p]
    get_pointer.restype = ctypes.c_void_p
    DLTensorPrefix.from_address(get_pointer(capsule, b"dltensor")).lanes = 4

    with pytest.raises(ValueError, match="expected a scalar dtype"):
        c.DeviceArray.from_numpy(capsule, c.DataType.R_32F)


def test_dtype_mismatch_is_refused_through_the_wrapper():
    with pytest.raises(
        ValueError, match="float16 array can't go into a DataType.R_32F"
    ):
        hipblaslt.from_numpy(np.zeros(4, np.float16), c.DataType.R_32F)


def test_a_raw_wire_view_without_its_name_is_refused():
    # A uint16 array isn't bfloat16 data unless the caller says so.
    with pytest.raises(
        ValueError, match="uint16 array can't go into a DataType.R_16BF"
    ):
        c.DeviceArray.from_numpy(np.zeros(4, np.uint16), c.DataType.R_16BF)


def test_host_dtype_needs_the_matching_wire_view():
    with pytest.raises(ValueError, match="must be its uint16 view"):
        c.DeviceArray.from_numpy(np.zeros(4, np.uint8), c.DataType.R_16BF, "bfloat16")


# An empty DeviceArray makes no HIP call, so it carries the copy-path checks onto CPU lanes.
def _empty(dtype=np.float32, shape=(0,)):
    return c.DeviceArray.from_numpy(
        np.zeros(shape, dtype), hipblaslt._dtypes._NUMPY_TO_DTYPE[np.dtype(dtype)]
    )


_STRIDED = np.zeros((4, 4), np.float32)[:, ::2]


def test_non_contiguous_arrays_are_refused_not_copied():
    with pytest.raises(TypeError, match="must be C-contiguous"):
        c.DeviceArray.from_numpy(_STRIDED, c.DataType.R_32F)
    with pytest.raises(TypeError, match="must be C-contiguous"):
        _empty().copy_from_host(_STRIDED)
    # Results copied into a temporary instead would be lost.
    with pytest.raises(TypeError, match="must be C-contiguous"):
        _empty().copy_to_host(_STRIDED)
    with pytest.raises(TypeError, match="must be C-contiguous"):
        hipblaslt.from_numpy(np.asfortranarray(np.zeros((3, 2), np.float32)))
    # Every other row: the last dimension is dense, so only the outer stride shows it.
    with pytest.raises(TypeError, match="must be C-contiguous"):
        c.DeviceArray.from_numpy(np.zeros((4, 4), np.float32)[::2], c.DataType.R_32F)
    with pytest.raises(TypeError, match="must be C-contiguous"):
        hipblaslt.from_numpy(np.zeros(4, ml_dtypes.bfloat16)[::2])


def test_copy_to_host_needs_a_writable_array():
    # Writing into a read-only array would change memory the caller was told is immutable.
    out = np.zeros(0, np.float32)
    out.setflags(write=False)
    with pytest.raises(TypeError, match="out must be a writable NumPy array"):
        _empty().copy_to_host(out)


def test_copy_from_host_checks_the_dtype():
    # float16 bytes into a float32 buffer is the bug this check exists for.
    with pytest.raises(
        ValueError, match="a float16 array can't go into a DataType.R_32F"
    ):
        _empty().copy_from_host(np.zeros(0, np.float16))


def test_copies_check_the_shape_not_just_the_bytes():
    dev = _empty(shape=(2, 0))
    with pytest.raises(
        ValueError, match=r"shape is \(0, 2\), and this DeviceArray's is \(2, 0\)"
    ):
        dev.copy_from_host(np.zeros((0, 2), np.float32))
    with pytest.raises(ValueError, match=r"shape is \(0, 2\)"):
        dev.copy_to_host(np.zeros((0, 2), np.float32))


def test_host_dtype_is_only_for_ml_dtypes_types():
    # Otherwise a uint32 array could be passed off as float32.
    with pytest.raises(ValueError, match="host_dtype names a supported ml_dtypes type"):
        c.DeviceArray.from_numpy(np.zeros(0, np.uint32), c.DataType.R_32F, "float32")


def _exports_ml_dtypes_dlpack() -> bool:
    try:
        np.zeros(0, ml_dtypes.bfloat16).__dlpack__()
        return True
    except (BufferError, TypeError):
        return False


_OWN_AND_SIBLING = [
    (ml_dtypes.bfloat16, c.DataType.R_16BF, c.DataType.R_16F),
    (ml_dtypes.float8_e4m3fn, c.DataType.R_8F_E4M3, c.DataType.R_8F_E4M3_FNUZ),
    (ml_dtypes.float8_e4m3fnuz, c.DataType.R_8F_E4M3_FNUZ, c.DataType.R_8F_E4M3),
    (ml_dtypes.float8_e5m2, c.DataType.R_8F_E5M2, c.DataType.R_8F_E5M2_FNUZ),
    (ml_dtypes.float8_e5m2fnuz, c.DataType.R_8F_E5M2_FNUZ, c.DataType.R_8F_E5M2),
]


@pytest.mark.skipif(
    not _exports_ml_dtypes_dlpack(),
    reason="this NumPy can't export ml_dtypes types by DLPack",
)
@pytest.mark.parametrize(
    "t,own,sibling", _OWN_AND_SIBLING, ids=lambda x: getattr(x, "__name__", str(x))
)
def test_ml_dtypes_arrays_are_checked_by_their_own_type(t, own, sibling):
    # Where the stack exports ml_dtypes' DLPack codes, _core sees the real type directly, so an
    # OCP fp8 array can't land in a FNUZ buffer.
    c.DeviceArray.from_numpy(np.zeros(0, t), own)
    with pytest.raises(ValueError, match="can't go into"):
        c.DeviceArray.from_numpy(np.zeros(0, t), sibling)


def test_read_only_arrays_can_be_copied_from():
    a = np.zeros(0, np.float32)
    a.setflags(write=False)
    hipblaslt.from_numpy(a)
    _empty().copy_from_host(a)


def test_the_wrapper_says_what_it_takes():
    with pytest.raises(TypeError, match="takes a NumPy array, not list"):
        hipblaslt.from_numpy([1.0, 2.0])


def test_freed_means_freed_even_when_empty():
    dev = _empty()
    assert not dev.freed
    dev.free()
    assert dev.freed
    with pytest.raises(hipblaslt.HipblasLtError, match="freed"):
        dev.ptr
    with pytest.raises(hipblaslt.HipblasLtError, match="freed"):
        dev.copy_from_host(np.zeros(0, np.float32))
    with pytest.raises(hipblaslt.HipblasLtError, match="freed"):
        dev.to_numpy()


def test_the_context_manager_frees_on_exit():
    with _empty() as dev:
        assert not dev.freed
    assert dev.freed


def test_unsupported_types_say_so():
    # fp4 and fp6 are packed differently from ml_dtypes' one value per byte; they arrive later.
    with pytest.raises(ValueError, match="doesn't support DataType.R_4F_E2M1 yet"):
        c.DeviceArray.from_numpy(np.zeros(4, np.uint8), c.DataType.R_4F_E2M1)


def test_unknown_numpy_type_has_no_default():
    with pytest.raises(ValueError, match="no hipBLASLt data type holds complex64"):
        hipblaslt.from_numpy(np.zeros(4, np.complex64))


# --- round trips, GPU ----------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.parametrize(
    "dtype,np_dtype", TYPES, ids=lambda x: getattr(x, "name", str(x))
)
def test_round_trip_is_bytewise_exact(dtype, np_dtype):
    host = _sample(np.dtype(np_dtype))
    dev = hipblaslt.from_numpy(host, dtype)
    assert dev.dtype == dtype and dev.shape == host.shape and dev.nbytes == host.nbytes
    back = dev.to_numpy()
    assert back.dtype == host.dtype and back.shape == host.shape
    assert back.tobytes() == host.tobytes()


def test_uint8_is_not_int8():
    # 200 as uint8 would be read as -56.
    with pytest.raises(ValueError, match="a uint8 array can't go into"):
        c.DeviceArray.from_numpy(np.zeros(0, np.uint8), c.DataType.R_8I)
    with pytest.raises(ValueError, match="a uint8 array can't go into"):
        _empty(np.int8).copy_to_host(np.zeros(0, np.uint8))


def test_size_mismatch_is_refused_both_ways():
    dev = _empty(shape=(0, 6))
    with pytest.raises(ValueError, match=r"shape is \(0, 5\)"):
        dev.copy_from_host(np.zeros((0, 5), np.float32))
    with pytest.raises(ValueError, match=r"shape is \(0, 7\)"):
        dev.copy_to_host(np.zeros((0, 7), np.float32))


def test_copy_to_host_checks_the_dtype_too():
    with pytest.raises(
        ValueError, match="an int32 array can't go into a DataType.R_32F"
    ):
        _empty().copy_to_host(np.zeros(0, np.int32))


@pytest.mark.gpu
def test_a_read_only_array_round_trips():
    a = np.arange(6, dtype=np.float32)
    a.setflags(write=False)
    np.testing.assert_array_equal(hipblaslt.from_numpy(a).to_numpy(), a)


@pytest.mark.gpu
def test_dropping_a_device_array_frees_its_memory():
    # Without the destructor's free, 64 dropped 32 MiB arrays would hold 2 GiB.
    import ctypes

    hip = ctypes.CDLL(hipblaslt.library.hip_runtime)

    def free_bytes():
        f, t = ctypes.c_size_t(), ctypes.c_size_t()
        assert hip.hipMemGetInfo(ctypes.byref(f), ctypes.byref(t)) == 0
        return f.value

    host = np.zeros(8 << 20, np.float32)
    hipblaslt.from_numpy(host)  # warm up the allocator
    before = free_bytes()
    for _ in range(64):
        hipblaslt.from_numpy(host)
    held = before - free_bytes()
    assert held < 512 << 20, f"{held} bytes still held after dropping 64 arrays"


@pytest.mark.gpu
def test_copy_from_host_reuses_the_buffer():
    dev = hipblaslt.from_numpy(np.zeros((2, 3), np.float32))
    new = np.arange(6, dtype=np.float32).reshape(2, 3)
    dev.copy_from_host(new)
    np.testing.assert_array_equal(dev.to_numpy(), new)


@pytest.mark.gpu
def test_copy_bfloat16_through_an_unsigned_view():
    host = np.array([1.5, -2.0], dtype=ml_dtypes.bfloat16)
    out = np.empty_like(host)
    # The view carries the bytes on NumPy releases without bfloat16 DLPack support.
    with hipblaslt.from_numpy(np.zeros_like(host)) as dev:
        dev.copy_from_host(host.view(np.uint16), host_dtype="bfloat16")
        dev.copy_to_host(out.view(np.uint16), host_dtype="bfloat16")
        np.testing.assert_array_equal(out, host)
    assert dev.freed


@pytest.mark.gpu
def test_freed_array_raises_instead_of_crashing():
    dev = hipblaslt.from_numpy(np.zeros(4, np.float32))
    dev.free()
    dev.free()
    assert dev.freed
    with pytest.raises(hipblaslt.HipblasLtError, match="freed"):
        dev.ptr
    with pytest.raises(hipblaslt.HipblasLtError, match="freed"):
        dev.to_numpy()


def test_an_array_in_the_other_byte_order_is_refused():
    # The unsigned view an ml_dtypes array crosses as would drop the byte order, so a big-endian
    # bfloat16 1.0 would arrive as a tiny negative number.
    swapped = np.ones(4, np.dtype(ml_dtypes.bfloat16).newbyteorder("S"))
    with pytest.raises(TypeError, match="byte order"):
        hipblaslt.from_numpy(swapped, c.DataType.R_16BF)


@pytest.mark.gpu
def test_a_free_hip_refuses_leaves_the_array_usable():
    # hipFree refuses during a global-mode stream capture; the array keeps its memory, and a
    # later free() works. The attempt still invalidates the capture, which is why DESIGN.md says
    # not to free during one.
    import ctypes

    hip = ctypes.CDLL(hipblaslt.library.hip_runtime)
    dev = hipblaslt.from_numpy(np.arange(4, dtype=np.float32))
    stream, graph = ctypes.c_void_p(), ctypes.c_void_p()
    try:
        assert hip.hipStreamCreateWithFlags(ctypes.byref(stream), 1) == 0
        assert hip.hipStreamBeginCapture(stream, 0) == 0  # global
        with pytest.raises(hipblaslt.HipblasLtError, match="hipFree"):
            dev.free()
        assert hip.hipStreamEndCapture(stream, ctypes.byref(graph)) != 0
        assert not graph.value
    finally:
        if stream.value:
            if graph.value:
                hip.hipGraphDestroy(graph)
            hip.hipStreamDestroy(stream)
        hip.hipGetLastError()
    assert not dev.freed
    np.testing.assert_array_equal(dev.to_numpy(), np.arange(4, dtype=np.float32))
    dev.free()
    assert dev.freed


_DROP_WITH_A_CALLBACK_QUEUED = """
    import ctypes, time, numpy as np, hipblaslt
    hip = ctypes.CDLL(hipblaslt.library.hip_runtime)
    ran = []
    callback = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(lambda _: ran.append(time.sleep(0.2)))
    stream = ctypes.c_void_p()
    assert hip.hipStreamCreateWithFlags(ctypes.byref(stream), 1) == 0
    dev = hipblaslt.from_numpy(np.zeros(1 << 20, np.float32))
    assert hip.hipLaunchHostFunc(stream, callback, None) == 0
    del dev  # hipFree waits for the callback, which needs the GIL
    assert hip.hipStreamSynchronize(stream) == 0
    print("callback ran:", bool(ran))
    """


@pytest.mark.gpu
def test_dropping_an_array_doesnt_hold_the_gil_while_hip_free_waits():
    # A Python callback queued on a stream needs the GIL; a destructor that held it through
    # hipFree would wait forever. In a subprocess, so a hang is a timeout rather than a stuck run.
    import subprocess
    import sys
    import textwrap

    r = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_DROP_WITH_A_CALLBACK_QUEUED)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert "callback ran: True" in r.stdout


@pytest.mark.gpu
def test_array_destructor_returns_during_python_finalization():
    import subprocess
    import sys
    import textwrap

    script = """
        import ctypes, os, sys
        import hipblaslt, numpy as np

        hip = ctypes.CDLL(hipblaslt.library.hip_runtime)
        stream = ctypes.c_void_p()
        assert hip.hipStreamCreateWithFlags(ctypes.byref(stream), 1) == 0

        @ctypes.CFUNCTYPE(None, ctypes.c_void_p)
        def callback(_):
            pass

        class Owner:
            def __del__(self, launch=hip.hipLaunchHostFunc, stream=stream,
                        callback=callback, finalizing=sys.is_finalizing, exit=os._exit):
                if not finalizing() or launch(stream, callback, None) != 0:
                    exit(2)
                del self.dev
                # HIP's own shutdown can also wait for the callback. Exit as soon
                # as the DeviceArray destructor returns to isolate that destructor.
                exit(0)

        owner = Owner()
        owner.dev = hipblaslt.from_numpy(np.zeros(4, np.float32))
        sys.exit(3)
        """
    r = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert r.returncode == 0, r.stderr[-2000:]


def test_copy_to_host_says_how_to_fill_a_strided_array():
    with pytest.raises(TypeError, match=r"out\[\.\.\.\] = tmp"):
        _empty().copy_to_host(np.zeros((4, 4), np.float32)[:, ::2])


@pytest.mark.gpu
def test_copy_to_host_writes_the_destination_even_if_it_exports_a_copy():
    # A subclass whose __dlpack__ hands out a copy would get the results in the copy, and the
    # array itself would be unchanged.
    class Copying(np.ndarray):
        def __dlpack__(self, *args, **kwargs):
            return np.array(self).__dlpack__(*args, **kwargs)

    dev = hipblaslt.from_numpy(np.arange(4, dtype=np.int32))
    out = np.zeros(4, np.int32).view(Copying)
    dev.copy_to_host(out)
    np.testing.assert_array_equal(out, np.arange(4, dtype=np.int32))


@pytest.mark.gpu
def test_copy_to_host_checks_the_actual_view_strides():
    backing = np.full(8, -1, np.int32)

    class StridedView(np.ndarray):
        def __dlpack__(self, *args, **kwargs):
            return backing[:4].__dlpack__(*args, **kwargs)

    out = backing[::2].view(StridedView)
    with hipblaslt.from_numpy(np.arange(4, dtype=np.int32)) as dev:
        with pytest.raises(TypeError, match="must be C-contiguous"):
            dev.copy_to_host(out)
    np.testing.assert_array_equal(backing, np.full_like(backing, -1))


    with pytest.raises(TypeError, match="exported a copy"):
        dev.copy_to_host(out)
    plain = np.zeros(4, np.int32)
    dev.copy_to_host(plain)
    np.testing.assert_array_equal(plain, np.arange(4, dtype=np.int32))


def test_empty_checks_its_shape_and_type():
    with pytest.raises(ValueError, match="negative dimensions"):
        c.DeviceArray.empty([2, -1], c.DataType.R_32F)
    with pytest.raises(ValueError, match="more than 2\\^64 bytes"):
        c.DeviceArray.empty([2**62, 4], c.DataType.R_32F)
    with pytest.raises(ValueError, match="doesn't support DataType.R_4F_E2M1 yet"):
        c.DeviceArray.empty([4], c.DataType.R_4F_E2M1)
    assert c.DeviceArray.empty([0, 4], c.DataType.R_32F).nbytes == 0

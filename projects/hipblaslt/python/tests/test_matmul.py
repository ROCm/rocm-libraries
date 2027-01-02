# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""heuristic() and matmul() against NumPy, and the quiet failures matmul() refuses.

hipBLASLt is column-major. A column-major matrix S (r x c) is stored here as the C-contiguous
host array S.T, with MatrixLayout(type, r, c, ld=r).

Tolerances are a forward error bound, not a fudge factor: for each element of D, a K-term dot
product in the accumulation type is within K * eps(acc) * (|A| @ |B|) of the exact result, and
storing it adds one rounding, eps(out) * |D|. fp16 and bf16 products are exact in fp32.
"""

import fractions

import ml_dtypes
import numpy as np
import pytest

import hipblaslt

c = hipblaslt._core
pytestmark = pytest.mark.gpu

_DT = {
    np.dtype(np.float32): c.DataType.R_32F,
    np.dtype(np.float16): c.DataType.R_16F,
    np.dtype(ml_dtypes.bfloat16): c.DataType.R_16BF,
    np.dtype(np.float64): c.DataType.R_64F,
}


def _eps(dtype) -> float:
    dtype = np.dtype(dtype)
    return float(
        ml_dtypes.finfo(dtype).eps
        if dtype == ml_dtypes.bfloat16
        else np.finfo(dtype).eps
    )


def _assert_within_bound(out, a, b, ref, out_dtype, acc_dtype, k, c_term=0.0):
    # c_term is |beta * C|: when it nearly cancels the product, |ref| alone would understate it.
    bound = (
        k * _eps(acc_dtype) * (np.abs(a) @ np.abs(b) + c_term)
        + _eps(out_dtype) * np.abs(ref)
        + 1e-300
    )
    err = np.abs(out.astype(np.float64) - ref)
    worst = float(np.max(err / bound))
    assert (
        worst <= 1.0
    ), f"error exceeds the bound by {worst:.2f}x (max error {float(err.max()):.3g})"


def _stored(x):
    return np.ascontiguousarray(x.T)


class Problem:
    """D = alpha * op(A) @ op(B) + beta * C, set up for hipBLASLt."""

    def __init__(
        self, dtype, m, n, k, op_a="N", op_b="N", seed=0, compute=None, scale=None
    ):
        rng = np.random.default_rng(seed)
        self.dtype = np.dtype(dtype)
        self.t = _DT[self.dtype]
        self.m, self.n, self.k = m, n, k
        self.a = rng.uniform(-1, 1, (m, k)).astype(self.dtype)
        self.b = rng.uniform(-1, 1, (k, n)).astype(self.dtype)
        self.cmat = rng.uniform(-1, 1, (m, n)).astype(self.dtype)
        sa = self.a if op_a == "N" else self.a.T
        sb = self.b if op_b == "N" else self.b.T
        self.da, self.db = hipblaslt.from_numpy(_stored(sa)), hipblaslt.from_numpy(
            _stored(sb)
        )
        self.dc = hipblaslt.from_numpy(_stored(self.cmat))
        self.dd = c.DeviceArray.empty([n, m], self.t)
        self.la = c.MatrixLayout(self.t, *sa.shape, sa.shape[0])
        self.lb = c.MatrixLayout(self.t, *sb.shape, sb.shape[0])
        self.lc = c.MatrixLayout(self.t, m, n, m)
        self.ld = c.MatrixLayout(self.t, m, n, m)
        if self.dtype == np.float64:
            compute = c.ComputeType.COMPUTE_64F if compute is None else compute
            scale = c.DataType.R_64F if scale is None else scale
        self.acc = np.float64 if self.dtype == np.float64 else np.float32
        # COMPUTE_16F is 0, so "compute or ..." would replace it.
        self.desc = c.MatmulDesc(
            c.ComputeType.COMPUTE_32F if compute is None else compute,
            c.DataType.R_32F if scale is None else scale,
        )
        ops = {"N": c.Operation.N, "T": c.Operation.T}
        self.desc.set_attribute(c.MatmulDescAttr.TRANSA, ops[op_a])
        self.desc.set_attribute(c.MatmulDescAttr.TRANSB, ops[op_b])
        self.pref = c.Preference()
        self.pref.set_attribute(c.PreferenceAttr.MAX_WORKSPACE_BYTES, 64 * 1024 * 1024)

    def heuristic(self, handle, max_results=16):
        args = (self.desc, self.la, self.lb, self.lc, self.ld, self.pref, max_results)
        return c.heuristic(handle, *args)

    def run(self, handle, result, alpha=1.0, beta=0.0, workspace="auto"):
        if workspace == "auto":
            n = result.workspace_size
            workspace = c.DeviceArray.empty([n], c.DataType.R_8I) if n else None
        c.matmul(
            handle, self.desc, alpha, self.da, self.la, self.db, self.lb, beta,
            self.dc, self.lc, self.dd, self.ld, result, workspace,
        )  # fmt: skip
        return self.dd.to_numpy().T

    def reference(self, alpha=1.0, beta=0.0):
        a, b = self.a.astype(np.float64), self.b.astype(np.float64)
        return alpha * (a @ b) + beta * self.cmat.astype(np.float64)

    def check(self, out, alpha=1.0, beta=0.0):
        a = abs(alpha) * np.abs(self.a.astype(np.float64))
        ref = self.reference(alpha, beta)
        # beta * C adds one more term to each sum.
        c_term = abs(beta) * np.abs(self.cmat.astype(np.float64))
        _assert_within_bound(
            out,
            a,
            self.b.astype(np.float64),
            ref,
            self.dtype,
            self.acc,
            self.k + 1,
            c_term,
        )


@pytest.fixture
def handle():
    with c.Handle() as h:
        yield h


@pytest.mark.parametrize(
    "dtype", [np.float32, np.float16, ml_dtypes.bfloat16], ids=["f32", "f16", "bf16"]
)
@pytest.mark.parametrize("ops", ["NN", "NT", "TN", "TT"])
def test_numbers_match_numpy(handle, dtype, ops):
    p = Problem(dtype, 48, 40, 64, op_a=ops[0], op_b=ops[1], seed=1)
    results = p.heuristic(handle)
    assert results, "the heuristic returned no solution"
    p.check(p.run(handle, results[0]))


def test_heuristic_ranks_are_positions(handle):
    results = Problem(np.float32, 64, 64, 64).heuristic(handle, max_results=8)
    assert results
    assert [r.algo.heuristic_rank for r in results] == list(range(len(results)))


def test_beta_and_c(handle):
    p = Problem(np.float32, 32, 24, 40, seed=2)
    out = p.run(handle, p.heuristic(handle)[0], alpha=1.5, beta=0.5)
    p.check(out, alpha=1.5, beta=0.5)


def test_compute_64f_takes_double_alpha_and_beta(handle):
    # 1/3 and 1/7 aren't representable in fp32. Passed as float, the fp64 GEMM would read 8 bytes
    # from a 4-byte value and return garbage.
    p = Problem(np.float64, 64, 48, 32, seed=3)
    alpha, beta = 1 / 3, 1 / 7
    out = p.run(handle, p.heuristic(handle)[0], alpha=alpha, beta=beta)
    p.check(out, alpha=alpha, beta=beta)


@pytest.mark.parametrize(
    "dtype,alpha",
    [(np.float32, 2.0), (np.float32, 2), (np.float64, 1 / 3), (np.float64, 3)],
    ids=["fp32-float", "fp32-int", "fp64-float", "fp64-int"],
)
def test_alpha_as_a_python_number(handle, dtype, alpha):
    # An fp64 alpha of 2.0 into an fp32 scale gives D = 0 if written as a double; a Python int
    # read as a pointer segfaults. Both go through the scale type here.
    p = Problem(dtype, 16, 16, 16, seed=4)
    p.check(p.run(handle, p.heuristic(handle)[0], alpha=alpha), alpha=alpha)


def test_alpha_must_be_a_number(handle):
    p = Problem(np.float32, 8, 8, 8)
    with pytest.raises(TypeError, match="alpha must be a real number"):
        p.run(handle, p.heuristic(handle)[0], alpha="1")
    with pytest.raises(TypeError, match="beta must be a real number"):
        p.run(handle, p.heuristic(handle)[0], beta=True)


def _result_needing_workspace(handle):
    # fp16 problems with a long K choose solutions that split K and need a workspace.
    for m, n, k in [(16, 16, 65536), (1024, 1024, 1024), (256, 256, 65536)]:
        p = Problem(np.float16, m, n, k, seed=5)
        for r in p.heuristic(handle, max_results=64):
            if r.workspace_size:
                return p, r
    pytest.fail("no solution needing a workspace was found to test the size check with")


def test_workspace_too_small_is_refused(handle):
    p, r = _result_needing_workspace(handle)
    small = c.DeviceArray.empty([r.workspace_size - 1], c.DataType.R_8I)
    with pytest.raises(
        ValueError, match=f"needs a workspace of {r.workspace_size} bytes"
    ):
        p.run(handle, r, workspace=small)
    with pytest.raises(ValueError, match="none was given"):
        p.run(handle, r, workspace=None)


def test_a_bigger_workspace_is_fine(handle):
    p, r = _result_needing_workspace(handle)
    big = c.DeviceArray.empty([r.workspace_size * 2 + 4096], c.DataType.R_8I)
    p.check(p.run(handle, r, workspace=big))


def test_every_heuristic_candidate_is_right(handle):
    # The debugging story in one test: run every solution the heuristic offers.
    p = Problem(np.float32, 64, 48, 32, seed=6)
    results = p.heuristic(handle, max_results=64)
    assert results
    for r in results:
        p.check(p.run(handle, r))


def test_relu_epilogue(handle):
    p = Problem(np.float32, 32, 32, 32, seed=7)
    p.desc.set_attribute(c.MatmulDescAttr.EPILOGUE, c.Epilogue.RELU)
    out = p.run(handle, p.heuristic(handle)[0])
    ref = np.maximum(p.reference(), 0)
    _assert_within_bound(
        out,
        np.abs(p.a.astype(np.float64)),
        p.b.astype(np.float64),
        ref,
        np.float32,
        np.float32,
        p.k,
    )


def test_bias_epilogue(handle):
    p = Problem(np.float32, 32, 24, 32, seed=8)
    bias = np.random.default_rng(8).uniform(-1, 1, p.m).astype(np.float32)
    dbias = hipblaslt.from_numpy(bias)
    p.desc.set_attribute(c.MatmulDescAttr.EPILOGUE, c.Epilogue.BIAS)
    p.desc.set_attribute(c.MatmulDescAttr.BIAS_POINTER, dbias.ptr)
    out = p.run(handle, p.heuristic(handle)[0])
    ref = p.reference() + bias.astype(np.float64)[:, None]
    _assert_within_bound(
        out,
        np.abs(p.a.astype(np.float64)),
        p.b.astype(np.float64),
        ref,
        np.float32,
        np.float32,
        p.k + 1,
    )


def test_operand_type_must_match_its_layout(handle):
    p = Problem(np.float32, 8, 8, 8)
    p.da = hipblaslt.from_numpy(np.zeros((8, 8), np.float16))
    with pytest.raises(
        ValueError,
        match="A is a DataType.R_16F DeviceArray, but its layout is DataType.R_32F",
    ):
        p.run(handle, p.heuristic(handle)[0])


def test_operand_must_be_big_enough_for_its_layout(handle):
    # A buffer smaller than its layout lets hipBLASLt write past its end.
    p = Problem(np.float32, 8, 8, 8)
    p.dd = c.DeviceArray.empty([7, 8], p.t)
    with pytest.raises(
        ValueError, match="D's layout reaches 256 bytes, but its DeviceArray has 224"
    ):
        p.run(handle, p.heuristic(handle)[0])


def test_device_pointer_mode_is_refused(handle):
    p = Problem(np.float32, 8, 8, 8)
    result = p.heuristic(handle)[0]
    p.desc.set_attribute(c.MatmulDescAttr.POINTER_MODE, c.PointerMode.DEVICE)
    with pytest.raises(ValueError, match="POINTER_MODE must be HOST"):
        p.run(handle, result)


@pytest.mark.parametrize(
    "dtype",
    [np.float32, np.float16, ml_dtypes.bfloat16, np.float64],
    ids=lambda d: np.dtype(d).name,
)
def test_gemm_matches_numpy(dtype):
    rng = np.random.default_rng(9)
    a = rng.uniform(-1, 1, (33, 17)).astype(dtype)
    b = rng.uniform(-1, 1, (17, 9)).astype(dtype)
    out = hipblaslt.gemm(a, b)
    assert out.dtype == np.dtype(dtype) and out.shape == (33, 9)
    acc = np.float64 if np.dtype(dtype) == np.float64 else np.float32
    ref = a.astype(np.float64) @ b.astype(np.float64)
    _assert_within_bound(
        out,
        np.abs(a.astype(np.float64)),
        np.abs(b.astype(np.float64)),
        ref,
        dtype,
        acc,
        17,
    )


# --- What matmul() refuses before hipBLASLt sees the call -----------------------------------------


@pytest.mark.parametrize(
    "compute,scale",
    [
        (c.ComputeType.COMPUTE_32F, c.DataType.R_64F),
        (c.ComputeType.COMPUTE_64F, c.DataType.R_32F),
        (c.ComputeType.COMPUTE_32F, c.DataType.R_32I),
        (c.ComputeType.COMPUTE_32I, c.DataType.R_32F),
    ],
    ids=lambda x: x.name,
)
def test_a_scale_type_the_compute_type_doesnt_read_is_refused(handle, compute, scale):
    # hipBLASLt accepts these descriptors and reads alpha and beta at the compute type's width,
    # so each pair gives 100% wrong results with no error.
    p = Problem(np.float32, 16, 16, 16, compute=compute, scale=scale)
    r = Problem(np.float32, 16, 16, 16).heuristic(handle)[0]
    with pytest.raises(
        ValueError, match="reads alpha and beta at the compute type's width"
    ):
        p.run(handle, r)


def test_int32_scales_are_passed_as_int32(handle):
    # int8 inputs, an int32 output, and COMPUTE_32I with R_32I: the result is exact. Written as a
    # float, alpha = 3 would be read as a huge integer.
    rng = np.random.default_rng(7)
    m, n, k = 32, 16, 64
    a = rng.integers(-8, 8, (m, k), dtype=np.int8)
    b = rng.integers(-8, 8, (k, n), dtype=np.int8)
    i8, i32 = c.DataType.R_8I, c.DataType.R_32I
    desc = c.MatmulDesc(c.ComputeType.COMPUTE_32I, i32)
    la, lb = c.MatrixLayout(i8, m, k, m), c.MatrixLayout(i8, k, n, k)
    ld = c.MatrixLayout(i32, m, n, m)
    pref = c.Preference()
    pref.set_attribute(c.PreferenceAttr.MAX_WORKSPACE_BYTES, 64 << 20)
    results = c.heuristic(handle, desc, la, lb, ld, ld, pref)
    assert results, "no int8 solution with an int32 output"
    r = results[0]
    ws = (
        c.DeviceArray.empty([r.workspace_size], c.DataType.R_8I)
        if r.workspace_size
        else None
    )
    da, db = hipblaslt.from_numpy(_stored(a)), hipblaslt.from_numpy(_stored(b))
    dd = c.DeviceArray.empty([n, m], i32)
    c.matmul(handle, desc, 3, da, la, db, lb, 0, dd, ld, dd, ld, r, ws)
    np.testing.assert_array_equal(
        dd.to_numpy().T, 3 * (a.astype(np.int32) @ b.astype(np.int32))
    )


def test_alpha_can_be_a_numpy_scalar(handle):
    p = Problem(np.float32, 16, 16, 16, seed=8)
    r = p.heuristic(handle)[0]
    for alpha in (np.float32(2.0), np.int64(2), np.float64(2.0)):
        p.check(p.run(handle, r, alpha=alpha), alpha=2.0)


def test_alpha_that_doesnt_fit_is_refused(handle):
    p = Problem(np.float32, 8, 8, 8)
    r = p.heuristic(handle)[0]
    with pytest.raises(ValueError, match="doesn't fit in a float32"):
        p.run(handle, r, alpha=1e300)
    with pytest.raises(ValueError, match="too large"):
        p.run(handle, r, alpha=10**400)


def _refused(handle, p, r, match, **kw):
    with pytest.raises(ValueError, match=match):
        p.run(handle, r, **kw)


def test_b_and_c_must_match_their_layouts(handle):
    p = Problem(np.float32, 16, 16, 16)
    r = p.heuristic(handle)[0]
    p.db = c.DeviceArray.empty([16, 16], c.DataType.R_16F)
    _refused(handle, p, r, "B is a DataType.R_16F DeviceArray")
    p = Problem(np.float32, 16, 16, 16)
    p.dc = c.DeviceArray.empty([16, 16], c.DataType.R_64F)
    _refused(handle, p, r, "C is a DataType.R_64F DeviceArray")


def test_a_pointer_array_batch_is_refused(handle):
    # Over an ordinary buffer, hipBLASLt would read the matrix's elements as device pointers.
    p = Problem(np.float32, 16, 16, 16)
    r = p.heuristic(handle)[0]
    p.la.set_attribute(c.MatrixLayoutAttr.BATCH_MODE, c.BatchMode.POINTER_ARRAY)
    _refused(handle, p, r, "A's layout uses batch mode BatchMode.POINTER_ARRAY")


def test_a_swizzled_order_is_refused(handle):
    # Tiled orders pad to whole tiles, which the size check doesn't model.
    p = Problem(np.float32, 16, 16, 16)
    r = p.heuristic(handle)[0]
    swizzled = next(o for o in c.Order if o not in (c.Order.COL, c.Order.ROW))
    p.lb.set_attribute(c.MatrixLayoutAttr.ORDER, swizzled)
    _refused(handle, p, r, "B's layout has order")


def test_the_size_check_counts_the_batch(handle):
    p = Problem(np.float32, 16, 16, 16)
    r = p.heuristic(handle)[0]
    p.ld.set_attribute(c.MatrixLayoutAttr.BATCH_COUNT, 2)
    p.ld.set_attribute(c.MatrixLayoutAttr.STRIDED_BATCH_OFFSET, 16 * 16)
    _refused(handle, p, r, "D's layout reaches 2048 bytes")


def test_the_size_check_counts_the_leading_dimension(handle):
    p = Problem(np.float32, 16, 16, 16)
    r = p.heuristic(handle)[0]
    p.ld = c.MatrixLayout(c.DataType.R_32F, 16, 16, 32)
    _refused(handle, p, r, "D's layout reaches 1984 bytes")


def test_the_size_check_follows_row_order(handle):
    # ROW order: 2 rows of 8, leading dimension 8, needs 16 elements. Sized as column-major it
    # would need 58 and refuse this exact buffer.
    la = c.MatrixLayout(c.DataType.R_32F, 2, 8, 8)
    la.set_attribute(c.MatrixLayoutAttr.ORDER, c.Order.ROW)
    p = Problem(np.float32, 2, 8, 8)
    r = p.heuristic(handle)[0]
    p.la, p.da = la, c.DeviceArray.empty([16], c.DataType.R_32F)
    try:
        p.run(handle, r)
    except ValueError as e:
        assert "layout reaches" not in str(e), e
    except hipblaslt.HipblasLtError:
        pass  # hipBLASLt's own answer about the problem, after the size check passed


def test_a_leading_dimension_smaller_than_the_matrix_is_refused(handle):
    p = Problem(np.float32, 16, 16, 16)
    r = p.heuristic(handle)[0]
    p.ld = c.MatrixLayout(c.DataType.R_32F, 16, 16, 8)
    _refused(handle, p, r, "leading dimension of 8, smaller than the 16")


def test_a_layout_past_2_to_the_64_bytes_is_refused(handle):
    # Without overflow checks this wraps around to 8 bytes and passes an 8-byte buffer.
    p = Problem(np.float64, 1, 1, 1)
    r = p.heuristic(handle)[0]
    ld = c.MatrixLayout(c.DataType.R_64F, 1, 1, 1)
    ld.set_attribute(c.MatrixLayoutAttr.BATCH_COUNT, 2**30 + 1)
    ld.set_attribute(c.MatrixLayoutAttr.STRIDED_BATCH_OFFSET, 2**31)
    p.ld = ld
    _refused(handle, p, r, "more than 2\\^64 bytes")


def test_heuristic_needs_at_least_one_result(handle):
    p = Problem(np.float32, 8, 8, 8)
    with pytest.raises(ValueError, match="max_results must be at least 1"):
        p.heuristic(handle, max_results=0)


def test_gemm_copies_a_strided_input():
    a = np.random.default_rng(9).uniform(-1, 1, (16, 32)).astype(np.float32)[:, ::2]
    b = np.random.default_rng(10).uniform(-1, 1, (16, 16)).astype(np.float32)
    ref = a.astype(np.float64) @ b.astype(np.float64)
    _assert_within_bound(
        hipblaslt.gemm(a, b), np.abs(a), np.abs(b), ref, np.float32, np.float32, 16
    )


@pytest.mark.parametrize(
    "alpha",
    [np.complex128(1 + 2j), np.complex64(3 + 4j), 1 + 0j, np.True_, "1"],
    ids=["complex128", "complex64", "complex", "np.bool_", "str"],
)
def test_alpha_must_be_a_real_number(handle, alpha):
    # NumPy's complex scalars have __float__, which would silently drop the imaginary part.
    p = Problem(np.float32, 8, 8, 8)
    with pytest.raises(TypeError, match="alpha must be a real number"):
        p.run(handle, p.heuristic(handle)[0], alpha=alpha)


def test_an_alpha_that_underflows_a_float32_is_refused(handle):
    p = Problem(np.float32, 8, 8, 8)
    with pytest.raises(ValueError, match="doesn't fit in a float32"):
        p.run(handle, p.heuristic(handle)[0], alpha=1e-50)


@pytest.mark.parametrize(
    "value",
    [2.5, 2**40, fractions.Fraction(2**54 + 1, 2**54)],
    ids=["fraction", "too-big", "fraction-a-double-rounds-to-1"],
)
def test_an_int32_scale_needs_an_int32(handle, value):
    p = Problem(
        np.float32, 8, 8, 8, compute=c.ComputeType.COMPUTE_32I, scale=c.DataType.R_32I
    )
    r = Problem(np.float32, 8, 8, 8).heuristic(handle)[0]
    with pytest.raises(ValueError, match="alpha must be an int32"):
        p.run(handle, r, alpha=value)


_IMPLIED_SCALE = {
    c.ComputeType.COMPUTE_32F: c.DataType.R_32F,
    c.ComputeType.COMPUTE_32F_FAST_16F: c.DataType.R_32F,
    c.ComputeType.COMPUTE_32F_FAST_16BF: c.DataType.R_32F,
    c.ComputeType.COMPUTE_32F_FAST_TF32: c.DataType.R_32F,
    c.ComputeType.COMPUTE_32F_EMULATED_FIXEDPOINT: c.DataType.R_32F,
    c.ComputeType.COMPUTE_64F: c.DataType.R_64F,
    c.ComputeType.COMPUTE_64F_EMULATED_FIXEDPOINT: c.DataType.R_64F,
    c.ComputeType.COMPUTE_32I: c.DataType.R_32I,
}


@pytest.mark.parametrize("compute", list(c.ComputeType), ids=lambda x: x.name)
def test_every_compute_type_takes_only_its_own_scale_type(handle, compute):
    # A wrong table entry would let alpha and beta be read at the wrong width.
    r = Problem(np.float32, 8, 8, 8).heuristic(handle)[0]
    for scale in (
        c.DataType.R_16F,
        c.DataType.R_32F,
        c.DataType.R_64F,
        c.DataType.R_32I,
    ):
        p = Problem(np.float32, 8, 8, 8, compute=compute, scale=scale)
        if compute not in _IMPLIED_SCALE:
            with pytest.raises(ValueError, match="isn't supported yet"):
                p.run(handle, r)
        elif scale != _IMPLIED_SCALE[compute]:
            with pytest.raises(
                ValueError, match="reads alpha and beta at the compute type's width"
            ):
                p.run(handle, r)
        else:
            # Past the scale check, a wrong-typed A stops the call before hipBLASLt sees it.
            p.da = c.DeviceArray.empty([8, 8], c.DataType.R_16F)
            with pytest.raises(ValueError, match="A is a DataType.R_16F DeviceArray"):
                p.run(handle, r)


def test_compute_16f_says_it_isnt_supported_yet(handle):
    p = Problem(
        np.float16, 8, 8, 8, compute=c.ComputeType.COMPUTE_16F, scale=c.DataType.R_16F
    )
    with pytest.raises(ValueError, match="COMPUTE_16F isn't supported yet"):
        p.run(handle, Problem(np.float16, 8, 8, 8).heuristic(handle)[0])


@pytest.mark.parametrize(
    "attr,value,match",
    [
        ("BATCH_COUNT", 0, "batch count of 0"),
        ("LD", -16, "negative leading dimension"),
        ("STRIDED_BATCH_OFFSET", -1, "negative batch stride"),
    ],
)
def test_a_layout_with_a_negative_or_empty_dimension_is_refused(
    handle, attr, value, match
):
    p = Problem(np.float32, 16, 16, 16)
    r = p.heuristic(handle)[0]
    p.ld.set_attribute(getattr(c.MatrixLayoutAttr, attr), value)
    _refused(handle, p, r, match)


def test_overlapping_d_batches_are_refused(handle):
    # With a stride of 0, both batches write the same D and one result is lost.
    p = Problem(np.float32, 16, 16, 16)
    r = p.heuristic(handle)[0]
    p.ld.set_attribute(c.MatrixLayoutAttr.BATCH_COUNT, 2)
    p.ld.set_attribute(c.MatrixLayoutAttr.STRIDED_BATCH_OFFSET, 0)
    _refused(handle, p, r, r"batch layout matmul\(\) doesn't support")


@pytest.mark.parametrize("row", ["A", "B", "AB"])
def test_row_order_operands_compute_correctly(handle, row):
    # A ROW-order operand is the row-major host array as it is; C and D stay column-major.
    rng = np.random.default_rng(11)
    m, n, k = 24, 16, 32
    a = rng.uniform(-1, 1, (m, k)).astype(np.float32)
    b = rng.uniform(-1, 1, (k, n)).astype(np.float32)
    t = c.DataType.R_32F

    def operand(x, is_row):
        rows, cols = x.shape
        layout = c.MatrixLayout(t, rows, cols, cols if is_row else rows)
        if is_row:
            layout.set_attribute(c.MatrixLayoutAttr.ORDER, c.Order.ROW)
        return layout, hipblaslt.from_numpy(x if is_row else _stored(x))

    (la, da), (lb, db) = operand(a, "A" in row), operand(b, "B" in row)
    ld = c.MatrixLayout(t, m, n, m)
    desc = c.MatmulDesc(c.ComputeType.COMPUTE_32F, t)
    pref = c.Preference()
    pref.set_attribute(c.PreferenceAttr.MAX_WORKSPACE_BYTES, 64 << 20)
    results = c.heuristic(handle, desc, la, lb, ld, ld, pref)
    assert results, "no solution for ROW-order A and B"
    r = results[0]
    ws = (
        c.DeviceArray.empty([r.workspace_size], c.DataType.R_8I)
        if r.workspace_size
        else None
    )
    dd = c.DeviceArray.empty([n, m], t)
    c.matmul(handle, desc, 1.0, da, la, db, lb, 0.0, dd, ld, dd, ld, r, ws)
    ref = a.astype(np.float64) @ b.astype(np.float64)
    _assert_within_bound(
        dd.to_numpy().T, np.abs(a), np.abs(b), ref, np.float32, np.float32, k
    )


def _stream():
    import ctypes

    hip = ctypes.CDLL(hipblaslt.library.hip_runtime)
    stream = ctypes.c_void_p()
    assert hip.hipStreamCreateWithFlags(ctypes.byref(stream), 1) == 0  # non-blocking
    return hip, stream


def _delay(hip, stream, seconds):
    """Queue a host callback that sleeps, holding up everything queued on `stream` after it.
    Returns the callback, which must outlive the wait."""
    import ctypes
    import time

    callback = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(lambda _: time.sleep(seconds))
    assert hip.hipLaunchHostFunc(stream, callback, None) == 0
    return callback


def test_matmul_runs_on_the_given_stream_and_waits_for_it(handle):
    # The stream zeroes A behind a delay, then matmul() queues the GEMM. Only a GEMM ordered
    # after the zeroing, on that stream, gives an all-zero D, and only a matmul() that waited
    # for that stream returns with D written (it starts as 7s).
    import ctypes

    p = Problem(np.float32, 16, 16, 16)
    p.dd = hipblaslt.from_numpy(np.full((16, 16), 7, np.float32))
    r = p.heuristic(handle)[0]
    n = r.workspace_size
    ws = c.DeviceArray.empty([n], c.DataType.R_8I) if n else None
    hip, stream = _stream()
    hip.hipMemsetAsync.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_size_t,
        ctypes.c_void_p,
    ]
    try:
        callback = _delay(hip, stream, 0.3)
        assert hip.hipMemsetAsync(p.da.ptr, 0, p.da.nbytes, stream) == 0
        c.matmul(
            handle, p.desc, 1.0, p.da, p.la, p.db, p.lb, 0.0, p.dc, p.lc,
            p.dd, p.ld, r, ws, stream.value,
        )  # fmt: skip
        assert not p.dd.to_numpy().any()
        del callback
    finally:
        hip.hipStreamSynchronize(stream)
        hip.hipStreamDestroy(stream)


def test_a_capturing_stream_is_refused_before_anything_is_queued(handle):
    # matmul() synchronizes its stream, which would invalidate the capture; refused first, the
    # caller can still end the capture, and D is untouched.
    import ctypes

    p = Problem(np.float32, 16, 16, 16)
    p.dd = hipblaslt.from_numpy(np.full((16, 16), 7, np.float32))
    r = p.heuristic(handle)[0]
    hip, stream = _stream()
    graph = ctypes.c_void_p()
    try:
        assert hip.hipStreamBeginCapture(stream, 0) == 0  # global
        with pytest.raises(ValueError, match="the stream is capturing"):
            c.matmul(
                handle, p.desc, 1.0, p.da, p.la, p.db, p.lb, 0.0, p.dc, p.lc,
                p.dd, p.ld, r, None, stream.value,
            )  # fmt: skip
        assert hip.hipStreamEndCapture(stream, ctypes.byref(graph)) == 0
        assert graph.value
    finally:
        if graph.value:
            hip.hipGraphDestroy(graph)
        hip.hipStreamDestroy(stream)
        hip.hipGetLastError()
    assert (p.dd.to_numpy() == 7).all()


def test_close_waits_for_a_matmul_on_another_thread():
    # matmul() holds the handle until its stream is done. A gate on the stream keeps the GEMM
    # queued; close() on another thread must stay blocked until the gate opens, and the matmul
    # must still finish correctly.
    import ctypes
    import threading
    import time

    h = c.Handle()
    p = Problem(np.float32, 16, 16, 16, seed=17)
    r = p.heuristic(h)[0]
    n = r.workspace_size
    ws = c.DeviceArray.empty([n], c.DataType.R_8I) if n else None
    hip, stream = _stream()
    gate = threading.Event()
    callback = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(lambda _: gate.wait(30))
    errors = []

    def run(fn):
        try:
            fn()
        except Exception as e:  # reported below
            errors.append(e)

    worker = threading.Thread(
        target=run,
        args=(lambda: c.matmul(
            h, p.desc, 1.0, p.da, p.la, p.db, p.lb, 0.0, p.dc, p.lc,
            p.dd, p.ld, r, ws, stream.value,
        ),),  # fmt: skip
    )
    closer = threading.Thread(target=run, args=(h.close,))
    try:
        assert hip.hipLaunchHostFunc(stream, callback, None) == 0
        worker.start()
        deadline = time.monotonic() + 30
        while (
            not h.in_use
        ):  # the matmul holds the handle; its GEMM waits behind the gate
            assert time.monotonic() < deadline and worker.is_alive(), errors
            time.sleep(0.01)
        closer.start()
        closer.join(0.5)
        assert closer.is_alive(), "close() didn't wait for the matmul"
        gate.set()
        worker.join(30)
        closer.join(30)
    finally:
        gate.set()
        hip.hipStreamSynchronize(stream)
        hip.hipStreamDestroy(stream)
    assert not errors, errors
    assert h.closed
    p.check(p.dd.to_numpy().T)


def test_c_and_d_must_be_col_order(handle):
    for operand in ("lc", "ld"):
        p = Problem(np.float32, 16, 16, 16)
        r = p.heuristic(handle)[0]
        getattr(p, operand).set_attribute(c.MatrixLayoutAttr.ORDER, c.Order.ROW)
        _refused(handle, p, r, "C and D must be COL")


def test_a_c_with_a_zero_leading_dimension_broadcasts_one_column(handle):
    # Out of place, C's leading dimension can be 0: its one column is added to every column of D.
    p = Problem(np.float32, 16, 8, 24, seed=18)
    col = np.random.default_rng(19).uniform(-1, 1, 16).astype(np.float32)
    p.lc = c.MatrixLayout(p.t, 16, 8, 0)
    p.dc = hipblaslt.from_numpy(col)
    out = p.run(handle, p.heuristic(handle)[0], beta=1.0)
    a, b = p.a.astype(np.float64), p.b.astype(np.float64)
    _assert_within_bound(
        out, np.abs(a), np.abs(b), a @ b + col[:, None], np.float32, np.float32, 25
    )


def _batched(handle, m, n, k, batch, d_ld=None, d_stride=None, c_stride=None, beta=0.0):
    """Run a float32 strided-batch GEMM with D's layout and C's stride chosen by the caller.
    Returns D and the float64 reference, one matrix per batch, and the inputs."""
    rng = np.random.default_rng(14)
    t = c.DataType.R_32F
    a = rng.uniform(-1, 1, (batch, m, k)).astype(np.float32)
    b = rng.uniform(-1, 1, (batch, k, n)).astype(np.float32)
    cm = rng.uniform(-1, 1, (m, n)).astype(np.float32)

    def layout(rows, cols, ld, stride):
        out = c.MatrixLayout(t, rows, cols, ld)
        out.set_attribute(c.MatrixLayoutAttr.BATCH_COUNT, batch)
        out.set_attribute(c.MatrixLayoutAttr.STRIDED_BATCH_OFFSET, stride)
        return out

    d_ld = m if d_ld is None else d_ld
    d_stride = m * n if d_stride is None else d_stride
    la, lb = layout(m, k, m, m * k), layout(k, n, k, k * n)
    lc = layout(m, n, m, m * n if c_stride is None else c_stride)
    ld = layout(m, n, d_ld, d_stride)
    da = hipblaslt.from_numpy(np.ascontiguousarray(a.transpose(0, 2, 1)))
    db = hipblaslt.from_numpy(np.ascontiguousarray(b.transpose(0, 2, 1)))
    cs = cm.T if c_stride == 0 else np.broadcast_to(cm.T, (batch, n, m))
    dc = hipblaslt.from_numpy(np.ascontiguousarray(cs))
    dd = c.DeviceArray.empty([d_stride * (batch - 1) + d_ld * (n - 1) + m], t)
    desc = c.MatmulDesc(c.ComputeType.COMPUTE_32F, t)
    pref = c.Preference()
    pref.set_attribute(c.PreferenceAttr.MAX_WORKSPACE_BYTES, 64 << 20)
    r = c.heuristic(handle, desc, la, lb, lc, ld, pref)[0]
    n_ws = r.workspace_size
    ws = c.DeviceArray.empty([n_ws], c.DataType.R_8I) if n_ws else None
    c.matmul(handle, desc, 1.0, da, la, db, lb, beta, dc, lc, dd, ld, r, ws)
    flat = dd.to_numpy()
    i, j = np.meshgrid(np.arange(m), np.arange(n), indexing="ij")
    got = [flat[q * d_stride + i + j * d_ld] for q in range(batch)]
    want = [a[q].astype(np.float64) @ b[q] + beta * cm for q in range(batch)]
    return got, want, a, b


def test_interleaved_d_batches_are_accepted_and_right(handle):
    # Each batch takes its own 8 rows of a 16-row leading dimension: the stride (8) is less than
    # a matrix, but the batches don't overlap.
    got, want, a, b = _batched(handle, 8, 8, 16, 2, d_ld=16, d_stride=8)
    for q in range(2):
        _assert_within_bound(
            got[q], np.abs(a[q]), np.abs(b[q]), want[q], np.float32, np.float32, 16
        )


@pytest.mark.parametrize(
    "stride, ld, batch",
    [
        (7, 16, 2),  # one row short of interleaving
        (8, 23, 3),  # the last batch runs one row past the leading dimension
    ],
)
def test_d_batches_just_short_of_interleaving_are_refused(handle, stride, ld, batch):
    p = Problem(np.float32, 8, 8, 16)
    r = p.heuristic(handle)[0]
    p.ld = c.MatrixLayout(p.t, 8, 8, ld)
    p.ld.set_attribute(c.MatrixLayoutAttr.BATCH_COUNT, batch)
    p.ld.set_attribute(c.MatrixLayoutAttr.STRIDED_BATCH_OFFSET, stride)
    p.dd = c.DeviceArray.empty([stride * (batch - 1) + ld * 7 + 8], p.t)
    _refused(handle, p, r, r"batch layout matmul\(\) doesn't support")


def test_a_c_shared_by_every_batch_is_accepted_and_right(handle):
    # C is only read, so one C can serve every batch (stride 0).
    got, want, a, b = _batched(handle, 8, 8, 16, 2, c_stride=0, beta=1.0)
    for q in range(2):
        _assert_within_bound(
            got[q], np.abs(a[q]), np.abs(b[q]), want[q], np.float32, np.float32, 17
        )


def test_an_ml_dtypes_scalar_alpha_is_a_number(handle):
    p = Problem(np.float32, 16, 16, 16, seed=15)
    r = p.heuristic(handle)[0]
    p.check(p.run(handle, r, alpha=ml_dtypes.bfloat16(2)), alpha=2.0)


def test_a_type_that_only_claims_to_be_from_ml_dtypes_isnt_a_number(handle):
    class Fake:
        pass

    Fake.__module__ = "ml_dtypes"
    p = Problem(np.float32, 8, 8, 8)
    with pytest.raises(TypeError, match="matmul: alpha must be a real number"):
        p.run(handle, p.heuristic(handle)[0], alpha=Fake())


def test_an_error_converting_alpha_comes_through_as_itself(handle):
    # Only an overflow means "too large"; any other error converting the value is the caller's.
    import fractions

    class Broken(fractions.Fraction):
        def __float__(self):
            raise RuntimeError("no float for you")

    p = Problem(np.float32, 8, 8, 8)
    with pytest.raises(RuntimeError, match="no float for you"):
        p.run(handle, p.heuristic(handle)[0], alpha=Broken(1, 2))


@pytest.mark.parametrize(
    "operand, layout, match",
    [
        ("lb", (32, 1, 32), r"op\(B\) is 32x1, but op\(A\) and D make it 32x64"),
        ("la", (8, 32, 8), r"op\(A\) is 8x32, but D has 16 rows"),
        ("lc", (16, 8, 16), r"C is 16x8, but D is 16x64"),
    ],
)
def test_operands_must_agree_with_the_problem(handle, operand, layout, match):
    # Each buffer is big enough for its own layout, so only the cross-check catches a B whose
    # layout says 1 column while the GEMM reads 64.
    p = Problem(np.float32, 16, 64, 32)
    r = p.heuristic(handle)[0]
    setattr(p, operand, c.MatrixLayout(p.t, *layout))
    _refused(handle, p, r, match)


def test_a_result_for_another_problem_type_is_refused(handle):
    # A solution is built for its transposes: run with TRANSB changed, it would still compute
    # A @ B.
    p = Problem(np.float32, 16, 16, 16)
    r = p.heuristic(handle)[0]
    p.desc.set_attribute(c.MatmulDescAttr.TRANSB, c.Operation.T)
    _refused(handle, p, r, "TRANSB has changed since")


def test_a_result_at_another_size_runs_only_where_hipblaslt_checked_it(handle):
    # A solution can depend on the sizes it was chosen for: on gfx1201, the top fp16 result for
    # 256x256x256 reads out of bounds when run with m = 4. matmul() checks every solution with
    # matmulIsAlgoSupported, which covers the sizes, so an approved one runs. Where the bindings
    # trust the heuristic instead (TF32 falling back to FP32, on GPUs without TF32 kernels),
    # the sizes must match.
    for compute in (c.ComputeType.COMPUTE_32F, c.ComputeType.COMPUTE_32F_FAST_TF32):
        r = Problem(np.float32, 16, 16, 16, compute=compute).heuristic(handle)[0]
        p = Problem(np.float32, 8, 16, 16, compute=compute, seed=20)
        approved = c.ext.matmul_is_algo_supported(
            handle, p.desc, 1.0, p.la, p.lb, 0.0, p.lc, p.ld, r.algo
        )  # fmt: skip
        if approved is not None:
            out = p.run(
                handle,
                r,
                workspace=(
                    c.DeviceArray.empty([approved], c.DataType.R_8I)
                    if approved
                    else None
                ),
            )
            if compute == c.ComputeType.COMPUTE_32F:
                p.check(out)
        elif compute == c.ComputeType.COMPUTE_32F_FAST_TF32:
            _refused(handle, p, r, "A's rows has changed since")
        else:
            _refused(handle, p, r, "doesn't support this problem")


def test_c_and_d_sharing_a_buffer_need_one_layout(handle):
    # One C broadcast to two batches, written over by D's second batch while the first still
    # reads it.
    p = Problem(np.float32, 8, 8, 8)
    r = p.heuristic(handle)[0]
    for layout, stride in ((p.la, 0), (p.lb, 0), (p.lc, 0), (p.ld, 64)):
        layout.set_attribute(c.MatrixLayoutAttr.BATCH_COUNT, 2)
        layout.set_attribute(c.MatrixLayoutAttr.STRIDED_BATCH_OFFSET, stride)
    p.dd = c.DeviceArray.empty([128], p.t)
    with pytest.raises(ValueError, match="C and D are the same buffer"):
        c.matmul(
            handle, p.desc, 1.0, p.da, p.la, p.db, p.lb, 1.0, p.dd, p.lc,
            p.dd, p.ld, r, None,
        )  # fmt: skip


@pytest.mark.parametrize(
    "d, workspace, match",
    [
        ("da", None, "D can't be the same buffer as A or B"),
        ("db", None, "D can't be the same buffer as A or B"),
        ("dd", "dd", "the workspace can't be one of the operands"),
        ("dd", "da", "the workspace can't be one of the operands"),
    ],
)
def test_a_buffer_the_gemm_writes_cant_be_one_it_reads(handle, d, workspace, match):
    # On gfx1201, some float32 solutions for 512x512x512 give a wrong D when D is A or B, and
    # some fp16 solutions that split K give a wrong D when the workspace is D.
    p = Problem(np.float32, 16, 16, 16)
    r = p.heuristic(handle)[0]
    p.dd = getattr(p, d)
    ws = getattr(p, workspace) if workspace else None
    _refused(handle, p, r, match, workspace=ws)


_WIDE_FLOAT = np.finfo(np.longdouble).max > np.finfo(np.float64).max


@pytest.mark.parametrize(
    "alpha",
    [
        pytest.param(
            "longdouble-1e400",
            marks=pytest.mark.skipif(
                not _WIDE_FLOAT, reason="longdouble is a double here"
            ),
        ),
        pytest.param(
            "longdouble-1e-400",
            marks=pytest.mark.skipif(
                not _WIDE_FLOAT, reason="longdouble is a double here"
            ),
        ),
        "fraction-1e-400",
    ],
)
def test_an_alpha_wider_than_a_double_must_fit_one(handle, alpha):
    # Converting first would turn a finite value into an infinity, or a nonzero one into zero.
    import fractions

    value = {
        "longdouble-1e400": lambda: np.longdouble("1e400"),
        "longdouble-1e-400": lambda: np.longdouble("1e-400"),
        "fraction-1e-400": lambda: fractions.Fraction(1, 10**400),
    }[alpha]()
    p = Problem(np.float64, 8, 8, 8)
    with pytest.raises(ValueError, match="alpha doesn't fit in a float64"):
        p.run(handle, p.heuristic(handle)[0], alpha=value)


def test_the_aux_bit_marks_exactly_the_epilogues_that_use_aux():
    # matmul() and heuristic() check the AUX stride only for epilogues with bit 7 set.
    uses_aux = {
        e.name
        for e in c.Epilogue
        if "AUX" in e.name or e.name in {"DRELU", "DRELU_BGRAD", "DGELU", "DGELU_BGRAD"}
    }
    assert {e.name for e in c.Epilogue if int(e) & 128} == uses_aux


def test_an_aux_stride_hipblaslt_would_compute_past_32_bits_is_refused(handle):
    # With a batch stride of 0, hipBLASLt uses AUX_LD times D's columns as the AUX stride, and
    # the kernel takes it as uint32_t. 2**31 times 16 columns would narrow to 0.
    p = Problem(np.float32, 16, 16, 16)
    r = p.heuristic(handle)[0]
    p.desc.set_attribute(c.MatmulDescAttr.EPILOGUE_AUX_POINTER, p.dd.ptr)
    p.desc.set_attribute(c.MatmulDescAttr.EPILOGUE_AUX_LD, 2**31)
    # DEFAULT doesn't use AUX, so the attributes aren't read and the GEMM runs.
    p.check(p.run(handle, r))
    p.desc.set_attribute(c.MatmulDescAttr.EPILOGUE, c.Epilogue.GELU_AUX)
    with pytest.raises(ValueError, match="doesn't fit in the 32 bits the kernel takes"):
        p.heuristic(handle)
    _refused(handle, p, r, "doesn't fit in the 32 bits the kernel takes")


def test_a_result_is_refused_after_a_scale_mode_changes(handle):
    # Kernel selection tells scalar from vector scaling apart.
    p = Problem(np.float32, 16, 16, 16)
    r = p.heuristic(handle)[0]
    other = [m for m in c.ScaleMode if int(m) != 0][0]
    p.desc.set_attribute(c.MatmulDescAttr.A_SCALE_MODE, other)
    _refused(handle, p, r, "A_SCALE_MODE has changed since")


def test_beta_and_c_that_nearly_cancel_the_product(handle):
    # The error bound includes |beta * C|, so an answer near zero is still judged fairly.
    p = Problem(np.float32, 24, 16, 32, seed=21)
    p.cmat = -(p.a.astype(np.float64) @ p.b.astype(np.float64)).astype(np.float32)
    p.dc = hipblaslt.from_numpy(np.ascontiguousarray(p.cmat.T))
    p.check(p.run(handle, p.heuristic(handle)[0], beta=1.0), beta=1.0)


@pytest.mark.parametrize(
    "explicit_stride", [False, True], ids=["computed-stride", "explicit-stride"]
)
def test_a_batched_gelu_aux_writes_aux_and_d(handle, explicit_stride):
    # GELU_AUX writes the pre-activation to AUX and GELU (tanh form) to D, for every batch. With a
    # batch stride of 0, hipBLASLt computes AUX's stride from AUX_LD and D's columns.
    t, m, n, k, batch = c.DataType.R_16F, 64, 48, 32, 2
    rng = np.random.default_rng(22)
    a = rng.uniform(-1, 1, (batch, m, k)).astype(np.float16)
    b = rng.uniform(-1, 1, (batch, k, n)).astype(np.float16)

    def layout(rows, cols):
        out = c.MatrixLayout(t, rows, cols, rows)
        out.set_attribute(c.MatrixLayoutAttr.BATCH_COUNT, batch)
        out.set_attribute(c.MatrixLayoutAttr.STRIDED_BATCH_OFFSET, rows * cols)
        return out

    la, lb, ld = layout(m, k), layout(k, n), layout(m, n)
    aux = c.DeviceArray.empty([batch * m * n], t)
    desc = c.MatmulDesc(c.ComputeType.COMPUTE_32F, c.DataType.R_32F)
    desc.set_attribute(c.MatmulDescAttr.EPILOGUE, c.Epilogue.GELU_AUX)
    desc.set_attribute(c.MatmulDescAttr.EPILOGUE_AUX_POINTER, aux.ptr)
    desc.set_attribute(c.MatmulDescAttr.EPILOGUE_AUX_LD, m)
    desc.set_attribute(c.MatmulDescAttr.EPILOGUE_AUX_DATA_TYPE, t)
    if explicit_stride:
        desc.set_attribute(c.MatmulDescAttr.EPILOGUE_AUX_BATCH_STRIDE, m * n)
    pref = c.Preference()
    pref.set_attribute(c.PreferenceAttr.MAX_WORKSPACE_BYTES, 64 << 20)
    results = c.heuristic(handle, desc, la, lb, ld, ld, pref)
    if not results:
        pytest.skip("no batched fp16 GELU_AUX solution on this GPU")
    r = results[0]
    ws = (
        c.DeviceArray.empty([r.workspace_size], c.DataType.R_8I)
        if r.workspace_size
        else None
    )
    da = hipblaslt.from_numpy(np.ascontiguousarray(a.transpose(0, 2, 1)))
    db = hipblaslt.from_numpy(np.ascontiguousarray(b.transpose(0, 2, 1)))
    dd = c.DeviceArray.empty([batch * m * n], t)
    c.matmul(handle, desc, 1.0, da, la, db, lb, 0.0, dd, ld, dd, ld, r, ws)
    pre = np.stack([a[q].astype(np.float64) @ b[q] for q in range(batch)])
    gelu = 0.5 * pre * (1 + np.tanh(np.sqrt(2 / np.pi) * (pre + 0.044715 * pre**3)))
    for buf, want in ((aux, pre), (dd, gelu)):
        got = buf.to_numpy().reshape(batch, n, m).transpose(0, 2, 1)
        for q in range(batch):
            _assert_within_bound(
                got[q], np.abs(a[q]), np.abs(b[q]), want[q], np.float16, np.float32, k
            )


def test_an_aux_stride_product_past_64_bits_is_refused_even_for_default(handle):
    # hipBLASLt computes AUX_LD times D's columns as a signed 64-bit product even when the
    # epilogue doesn't use AUX, so that product mustn't overflow.
    t = c.DataType.R_32F
    desc = c.MatmulDesc(c.ComputeType.COMPUTE_32F, t)
    desc.set_attribute(c.MatmulDescAttr.EPILOGUE_AUX_LD, 2**32 - 1)
    cols = 2**31 + 1
    la, lb, ld = (
        c.MatrixLayout(t, 1, 1, 1),
        c.MatrixLayout(t, 1, cols, 1),
        c.MatrixLayout(t, 1, cols, 1),
    )
    pref = c.Preference()
    with pytest.raises(ValueError, match="overflows the signed 64-bit product"):
        c.heuristic(handle, desc, la, lb, ld, ld, pref)


def test_a_result_is_refused_after_output_scaling_is_turned_on(handle):
    # Setting D_SCALE_POINTER changes which kernels apply; a kernel chosen without output scaling
    # would ignore it.
    p = Problem(np.float32, 16, 16, 16)
    r = p.heuristic(handle)[0]
    scale = hipblaslt.from_numpy(np.array([2.0], np.float32))
    p.desc.set_attribute(c.MatmulDescAttr.D_SCALE_POINTER, scale.ptr)
    _refused(handle, p, r, "whether D_SCALE_POINTER is set has changed")


_CALLBACK_DURING_LAUNCH = """
    import ctypes, time, numpy as np, hipblaslt
    from hipblaslt import _core as c
    hip = ctypes.CDLL(hipblaslt.library.hip_runtime)
    t = c.DataType.R_32F
    with c.Handle() as h:
        la, lb, ld = (c.MatrixLayout(t, 16, 16, 16) for _ in range(3))
        desc = c.MatmulDesc(c.ComputeType.COMPUTE_32F, t)
        pref = c.Preference()
        pref.set_attribute(c.PreferenceAttr.MAX_WORKSPACE_BYTES, 64 << 20)
        r = c.heuristic(h, desc, la, lb, ld, ld, pref)[0]
        da = hipblaslt.from_numpy(np.ones((16, 16), np.float32))
        db = hipblaslt.from_numpy(np.ones((16, 16), np.float32))
        dd = c.DeviceArray.empty([16, 16], t)
        ws = c.DeviceArray.empty([r.workspace_size], c.DataType.R_8I) if r.workspace_size else None
        stream = ctypes.c_void_p()
        assert hip.hipStreamCreateWithFlags(ctypes.byref(stream), 1) == 0
        ran = []
        callback = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(lambda _: ran.append(time.sleep(0.2)))
        assert hip.hipLaunchHostFunc(stream, callback, None) == 0
        c.matmul(h, desc, 1.0, da, la, db, lb, 0.0, dd, ld, dd, ld, r, ws, stream.value)
        assert (dd.to_numpy() == 16).all()
        print("callback ran:", bool(ran))
    """


def test_a_launch_that_waits_on_the_stream_doesnt_hold_the_gil():
    # With HIPBLASLT_CHECK_SYNCHRONIZER=1, hipblasLtMatmul waits on the stream inside the launch
    # (fixed-point emulation's NaN check does too), and a Python callback queued there needs the
    # GIL. In a subprocess, so a hang is a timeout rather than a stuck run.
    import os
    import subprocess
    import sys
    import textwrap

    env = dict(os.environ, HIPBLASLT_CHECK_SYNCHRONIZER="1")
    r = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_CALLBACK_DURING_LAUNCH)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert "callback ran: True" in r.stdout


def test_set_attribute_waits_for_a_matmul_using_the_descriptor():
    # matmul() holds the descriptor until its stream is done, so a change from another thread
    # (TRANSB, here) can't reach hipBLASLt mid-GEMM; the GEMM computes the problem it checked.
    import ctypes
    import threading
    import time

    h = c.Handle()
    p = Problem(np.float32, 16, 16, 16, seed=23)
    r = p.heuristic(h)[0]
    n = r.workspace_size
    ws = c.DeviceArray.empty([n], c.DataType.R_8I) if n else None
    hip, stream = _stream()
    gate = threading.Event()
    callback = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(lambda _: gate.wait(30))
    errors = []

    def run(fn):
        try:
            fn()
        except Exception as e:  # reported below
            errors.append(e)

    worker = threading.Thread(
        target=run,
        args=(lambda: c.matmul(
            h, p.desc, 1.0, p.da, p.la, p.db, p.lb, 0.0, p.dc, p.lc,
            p.dd, p.ld, r, ws, stream.value,
        ),),  # fmt: skip
    )
    setter = threading.Thread(
        target=run,
        args=(lambda: p.desc.set_attribute(c.MatmulDescAttr.TRANSB, c.Operation.T),),
    )
    try:
        assert hip.hipLaunchHostFunc(stream, callback, None) == 0
        worker.start()
        deadline = time.monotonic() + 30
        while not h.in_use:
            assert time.monotonic() < deadline and worker.is_alive(), errors
            time.sleep(0.01)
        setter.start()
        setter.join(0.5)
        assert setter.is_alive(), "set_attribute didn't wait for the matmul"
        gate.set()
        worker.join(30)
        setter.join(30)
    finally:
        gate.set()
        hip.hipStreamSynchronize(stream)
        hip.hipStreamDestroy(stream)
        h.close()
    assert not errors, errors
    p.check(p.dd.to_numpy().T)  # A @ B, as checked, not A @ B^T

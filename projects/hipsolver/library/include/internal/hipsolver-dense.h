/* ************************************************************************
 * Copyright (C) 2020-2024 Advanced Micro Devices, Inc.
 * ************************************************************************ */

/*! \file
 *  \brief hipsolver-dense.h provides a compatibility API for users of
 *  cuSOLVER wishing to transition to hipSOLVER. Functions in this file
 *  have parameter lists matching those of cuSOLVER, but may suffer from
 *  performance issues when using the rocSOLVER backend. Switching to the
 *  use of functions from hipsolver-functions.h is recommended.
 */

#ifndef HIPSOLVER_DENSE_H
#define HIPSOLVER_DENSE_H

#include "hipsolver-types.h"

/*! \brief Provided for convenience when porting code from cuSOLVER.
 ********************************************************************************/
typedef hipsolverHandle_t hipsolverDnHandle_t;

#ifdef __cplusplus
extern "C" {
#endif

/*! \brief An alias for #hipsolverCreate.

    @param[out]
    handle          pointer to hipsolverHandle_t on the host.
                    Returns the created handle.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCreate(hipsolverHandle_t* handle);

/*! \brief An alias for #hipsolverDestroy.

    @param[in]
    handle          hipsolverHandle_t.
                    The handle to destroy.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDestroy(hipsolverHandle_t handle);

/*! \brief An alias for #hipsolverSetStream.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    streamId        hipStream_t.
                    The stream used by subsequent calls that take this handle.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSetStream(hipsolverHandle_t handle,
                                                        hipStream_t       streamId);

/*! \brief An alias for #hipsolverGetStream.

    @param[in]
    handle          hipsolverHandle_t.
    @param[out]
    streamId        pointer to hipStream_t on the host.
                    Returns the stream associated with the handle.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnGetStream(hipsolverHandle_t handle,
                                                        hipStream_t*      streamId);

/*! \brief An alias for #hipsolverSetDeterministicMode.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    mode            hipsolverDeterministicMode_t.
                    Specifies whether non-deterministic (for example, atomics-based) algorithms
                    are allowed. With the rocSOLVER backend, sets the atomics mode of the
                    underlying rocBLAS handle.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t
    hipsolverDnSetDeterministicMode(hipsolverHandle_t handle, hipsolverDeterministicMode_t mode);

/*! \brief An alias for #hipsolverGetDeterministicMode.

    @param[in]
    handle          hipsolverHandle_t.
    @param[out]
    mode            pointer to hipsolverDeterministicMode_t on the host.
                    Returns the deterministic mode of the handle.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t
    hipsolverDnGetDeterministicMode(hipsolverHandle_t handle, hipsolverDeterministicMode_t* mode);

// gesvdj params
/*! \brief Creates a hipsolverGesvdjInfo_t object holding the parameters and results
    of gesvdj and gesvdjBatched.

    \details
    With the rocSOLVER backend, the object is created with max_sweeps = 100,
    tolerance = 0 (machine precision is used), and sort_eig = 1.

    @param[out]
    info            pointer to hipsolverGesvdjInfo_t on the host.
                    Returns the created object. It must be released with
                    #hipsolverDnDestroyGesvdjInfo.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCreateGesvdjInfo(hipsolverGesvdjInfo_t* info);

/*! \brief Destroys a hipsolverGesvdjInfo_t object created with #hipsolverDnCreateGesvdjInfo.

    @param[in]
    info            hipsolverGesvdjInfo_t.
                    The object to destroy.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDestroyGesvdjInfo(hipsolverGesvdjInfo_t info);

/*! \brief Sets the maximum number of sweeps of the Jacobi algorithm.

    @param[in]
    info            hipsolverGesvdjInfo_t.
                    The object to configure.
    @param[in]
    max_sweeps      int. max_sweeps > 0.
                    The maximum number of sweeps (iterations).
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnXgesvdjSetMaxSweeps(hipsolverGesvdjInfo_t info,
                                                                  int                   max_sweeps);

/*! \brief Specifies whether the computed singular values are sorted.

    @param[in]
    info            hipsolverGesvdjInfo_t.
                    The object to configure.
    @param[in]
    sort_eig        int.
                    If sort_eig is nonzero, the singular values are sorted in descending order.
                    Not referenced by the rocSOLVER backend, which always returns the
                    singular values in descending order.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnXgesvdjSetSortEig(hipsolverGesvdjInfo_t info,
                                                                int                   sort_eig);

/*! \brief Sets the convergence tolerance of the Jacobi algorithm.

    @param[in]
    info            hipsolverGesvdjInfo_t.
                    The object to configure.
    @param[in]
    tolerance       double.
                    The absolute tolerance. If tolerance <= 0, the rocSOLVER backend uses
                    machine precision.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnXgesvdjSetTolerance(hipsolverGesvdjInfo_t info,
                                                                  double                tolerance);

/*! \brief Returns the residual reached by the Jacobi algorithm.

    \details
    Reports the result of the last call to gesvdj that used info.
    Calls after gesvdjBatched return HIPSOLVER_STATUS_NOT_SUPPORTED.
    With the rocSOLVER backend, the value is copied from device memory with a
    blocking hipMemcpy, and HIPSOLVER_STATUS_INTERNAL_ERROR is returned if info
    has not been used by a computation yet.

    @param[in]
    handle          hipsolverDnHandle_t.
    @param[in]
    info            hipsolverGesvdjInfo_t.
                    The object passed to gesvdj.
    @param[out]
    residual        pointer to double on the host.
                    Returns the Frobenius norm of the off-diagonal elements of A^H*A (or A*A^H)
                    at the final iteration.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnXgesvdjGetResidual(hipsolverDnHandle_t   handle,
                                                                 hipsolverGesvdjInfo_t info,
                                                                 double*               residual);

/*! \brief Returns the number of sweeps executed by the Jacobi algorithm.

    \details
    Reports the result of the last call to gesvdj that used info.
    Calls after gesvdjBatched return HIPSOLVER_STATUS_NOT_SUPPORTED.
    With the rocSOLVER backend, the value is copied from device memory with a
    blocking hipMemcpy, and HIPSOLVER_STATUS_INTERNAL_ERROR is returned if info
    has not been used by a computation yet.

    @param[in]
    handle          hipsolverDnHandle_t.
    @param[in]
    info            hipsolverGesvdjInfo_t.
                    The object passed to gesvdj.
    @param[out]
    executed_sweeps pointer to an int on the host.
                    Returns the number of sweeps (iterations) executed.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnXgesvdjGetSweeps(hipsolverDnHandle_t   handle,
                                                               hipsolverGesvdjInfo_t info,
                                                               int* executed_sweeps);

// syevj params
/*! \brief Creates a hipsolverSyevjInfo_t object holding the parameters and results
    of syevj, syevjBatched, and sygvj.

    \details
    With the rocSOLVER backend, the object is created with max_sweeps = 100,
    tolerance = 0 (machine precision is used), and sort_eig = 1.

    @param[out]
    info            pointer to hipsolverSyevjInfo_t on the host.
                    Returns the created object. It must be released with
                    #hipsolverDnDestroySyevjInfo.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCreateSyevjInfo(hipsolverSyevjInfo_t* info);

/*! \brief Destroys a hipsolverSyevjInfo_t object created with #hipsolverDnCreateSyevjInfo.

    @param[in]
    info            hipsolverSyevjInfo_t.
                    The object to destroy.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDestroySyevjInfo(hipsolverSyevjInfo_t info);

/*! \brief Sets the maximum number of sweeps of the Jacobi algorithm.

    @param[in]
    info            hipsolverSyevjInfo_t.
                    The object to configure.
    @param[in]
    max_sweeps      int. max_sweeps > 0.
                    The maximum number of sweeps (iterations).
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnXsyevjSetMaxSweeps(hipsolverSyevjInfo_t info,
                                                                 int                  max_sweeps);

/*! \brief Specifies whether the computed eigenvalues are sorted.

    @param[in]
    info            hipsolverSyevjInfo_t.
                    The object to configure.
    @param[in]
    sort_eig        int.
                    If sort_eig is nonzero, the eigenvalues are sorted in ascending order.
                    With the rocSOLVER backend, sort_eig is only referenced by
                    syevjBatched; syevj and sygvj always
                    return the eigenvalues in ascending order.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnXsyevjSetSortEig(hipsolverSyevjInfo_t info,
                                                               int                  sort_eig);

/*! \brief Sets the convergence tolerance of the Jacobi algorithm.

    @param[in]
    info            hipsolverSyevjInfo_t.
                    The object to configure.
    @param[in]
    tolerance       double.
                    The absolute tolerance. If tolerance <= 0, the rocSOLVER backend uses
                    machine precision.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnXsyevjSetTolerance(hipsolverSyevjInfo_t info,
                                                                 double               tolerance);

/*! \brief Returns the residual reached by the Jacobi algorithm.

    \details
    Reports the result of the last call to syevj or sygvj that used info.
    Calls after syevjBatched return HIPSOLVER_STATUS_NOT_SUPPORTED.
    With the rocSOLVER backend, the value is copied from device memory with a
    blocking hipMemcpy, and HIPSOLVER_STATUS_INTERNAL_ERROR is returned if info
    has not been used by a computation yet.

    @param[in]
    handle          hipsolverDnHandle_t.
    @param[in]
    info            hipsolverSyevjInfo_t.
                    The object passed to syevj or sygvj.
    @param[out]
    residual        pointer to double on the host.
                    Returns the Frobenius norm of the off-diagonal elements of A
                    at the final iteration.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnXsyevjGetResidual(hipsolverDnHandle_t  handle,
                                                                hipsolverSyevjInfo_t info,
                                                                double*              residual);

/*! \brief Returns the number of sweeps executed by the Jacobi algorithm.

    \details
    Reports the result of the last call to syevj or sygvj that used info.
    Calls after syevjBatched return HIPSOLVER_STATUS_NOT_SUPPORTED.
    With the rocSOLVER backend, the value is copied from device memory with a
    blocking hipMemcpy, and HIPSOLVER_STATUS_INTERNAL_ERROR is returned if info
    has not been used by a computation yet.

    @param[in]
    handle          hipsolverDnHandle_t.
    @param[in]
    info            hipsolverSyevjInfo_t.
                    The object passed to syevj or sygvj.
    @param[out]
    executed_sweeps pointer to an int on the host.
                    Returns the number of sweeps (iterations) executed.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnXsyevjGetSweeps(hipsolverDnHandle_t  handle,
                                                              hipsolverSyevjInfo_t info,
                                                              int*                 executed_sweeps);

// orgbr/ungbr
/*! @{
    \brief Computes the size of the work array required by #hipsolverDnSorgbr and
    #hipsolverDnDorgbr.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    side            hipblasSideMode_t.
                    Specifies whether to generate Q (HIPBLAS_SIDE_LEFT) or P^H
                    (HIPBLAS_SIDE_RIGHT) from the factorization computed by gebrd.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix to generate.
    @param[in]
    n               int. n >= 0.
                    If side is HIPBLAS_SIDE_LEFT, m >= n >= min(m,k); if side is
                    HIPBLAS_SIDE_RIGHT, n >= m >= min(n,k).
                    The number of columns of the matrix to generate.
    @param[in]
    k               int. k >= 0.
                    The number of columns (if side is HIPBLAS_SIDE_LEFT) or rows (if side is
                    HIPBLAS_SIDE_RIGHT) of the original matrix reduced by gebrd.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension
                    min(m,k) if side is HIPBLAS_SIDE_LEFT, or min(n,k) if side is
                    HIPBLAS_SIDE_RIGHT.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSorgbr_bufferSize(hipsolverHandle_t handle,
                                                                hipblasSideMode_t side,
                                                                int               m,
                                                                int               n,
                                                                int               k,
                                                                const float*      A,
                                                                int               lda,
                                                                const float*      tau,
                                                                int*              lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDorgbr_bufferSize(hipsolverHandle_t handle,
                                                                hipblasSideMode_t side,
                                                                int               m,
                                                                int               n,
                                                                int               k,
                                                                const double*     A,
                                                                int               lda,
                                                                const double*     tau,
                                                                int*              lwork);
//! @}

/*! @{
    \brief Computes the size of the work array required by #hipsolverDnCungbr and
    #hipsolverDnZungbr.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    side            hipblasSideMode_t.
                    Specifies whether to generate Q (HIPBLAS_SIDE_LEFT) or P^H
                    (HIPBLAS_SIDE_RIGHT) from the factorization computed by gebrd.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix to generate.
    @param[in]
    n               int. n >= 0.
                    If side is HIPBLAS_SIDE_LEFT, m >= n >= min(m,k); if side is
                    HIPBLAS_SIDE_RIGHT, n >= m >= min(n,k).
                    The number of columns of the matrix to generate.
    @param[in]
    k               int. k >= 0.
                    The number of columns (if side is HIPBLAS_SIDE_LEFT) or rows (if side is
                    HIPBLAS_SIDE_RIGHT) of the original matrix reduced by gebrd.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension
                    min(m,k) if side is HIPBLAS_SIDE_LEFT, or min(n,k) if side is
                    HIPBLAS_SIDE_RIGHT.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCungbr_bufferSize(hipsolverHandle_t      handle,
                                                                hipblasSideMode_t      side,
                                                                int                    m,
                                                                int                    n,
                                                                int                    k,
                                                                const hipFloatComplex* A,
                                                                int                    lda,
                                                                const hipFloatComplex* tau,
                                                                int*                   lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZungbr_bufferSize(hipsolverHandle_t       handle,
                                                                hipblasSideMode_t       side,
                                                                int                     m,
                                                                int                     n,
                                                                int                     k,
                                                                const hipDoubleComplex* A,
                                                                int                     lda,
                                                                const hipDoubleComplex* tau,
                                                                int*                    lwork);
//! @}

/*! @{
    \brief Generates one of the orthogonal matrices Q or P^H determined by
    gebrd when reducing a matrix to bidiagonal form.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    side            hipblasSideMode_t.
                    Specifies whether to generate Q (HIPBLAS_SIDE_LEFT) or P^H
                    (HIPBLAS_SIDE_RIGHT) from the factorization computed by gebrd.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix to generate.
    @param[in]
    n               int. n >= 0.
                    If side is HIPBLAS_SIDE_LEFT, m >= n >= min(m,k); if side is
                    HIPBLAS_SIDE_RIGHT, n >= m >= min(n,k).
                    The number of columns of the matrix to generate.
    @param[in]
    k               int. k >= 0.
                    The number of columns (if side is HIPBLAS_SIDE_LEFT) or rows (if side is
                    HIPBLAS_SIDE_RIGHT) of the original matrix reduced by gebrd.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the Householder vectors as returned by gebrd.
                    On exit, the computed m-by-n orthogonal matrix.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension
                    min(m,k) if side is HIPBLAS_SIDE_LEFT, or min(n,k) if side is
                    HIPBLAS_SIDE_RIGHT.
                    The Householder scalars (tauq or taup) as returned by gebrd.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    The rocSOLVER backend always sets devInfo to 0.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSorgbr(hipsolverHandle_t handle,
                                                     hipblasSideMode_t side,
                                                     int               m,
                                                     int               n,
                                                     int               k,
                                                     float*            A,
                                                     int               lda,
                                                     const float*      tau,
                                                     float*            work,
                                                     int               lwork,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDorgbr(hipsolverHandle_t handle,
                                                     hipblasSideMode_t side,
                                                     int               m,
                                                     int               n,
                                                     int               k,
                                                     double*           A,
                                                     int               lda,
                                                     const double*     tau,
                                                     double*           work,
                                                     int               lwork,
                                                     int*              devInfo);
//! @}

/*! @{
    \brief Generates one of the unitary matrices Q or P^H determined by
    gebrd when reducing a matrix to bidiagonal form.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    side            hipblasSideMode_t.
                    Specifies whether to generate Q (HIPBLAS_SIDE_LEFT) or P^H
                    (HIPBLAS_SIDE_RIGHT) from the factorization computed by gebrd.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix to generate.
    @param[in]
    n               int. n >= 0.
                    If side is HIPBLAS_SIDE_LEFT, m >= n >= min(m,k); if side is
                    HIPBLAS_SIDE_RIGHT, n >= m >= min(n,k).
                    The number of columns of the matrix to generate.
    @param[in]
    k               int. k >= 0.
                    The number of columns (if side is HIPBLAS_SIDE_LEFT) or rows (if side is
                    HIPBLAS_SIDE_RIGHT) of the original matrix reduced by gebrd.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the Householder vectors as returned by gebrd.
                    On exit, the computed m-by-n unitary matrix.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension
                    min(m,k) if side is HIPBLAS_SIDE_LEFT, or min(n,k) if side is
                    HIPBLAS_SIDE_RIGHT.
                    The Householder scalars (tauq or taup) as returned by gebrd.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    The rocSOLVER backend always sets devInfo to 0.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCungbr(hipsolverHandle_t      handle,
                                                     hipblasSideMode_t      side,
                                                     int                    m,
                                                     int                    n,
                                                     int                    k,
                                                     hipFloatComplex*       A,
                                                     int                    lda,
                                                     const hipFloatComplex* tau,
                                                     hipFloatComplex*       work,
                                                     int                    lwork,
                                                     int*                   devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZungbr(hipsolverHandle_t       handle,
                                                     hipblasSideMode_t       side,
                                                     int                     m,
                                                     int                     n,
                                                     int                     k,
                                                     hipDoubleComplex*       A,
                                                     int                     lda,
                                                     const hipDoubleComplex* tau,
                                                     hipDoubleComplex*       work,
                                                     int                     lwork,
                                                     int*                    devInfo);
//! @}

// orgqr/ungqr
/*! @{
    \brief Computes the size of the work array required by #hipsolverDnSorgqr and
    #hipsolverDnDorgqr.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix Q.
    @param[in]
    n               int. 0 <= n <= m.
                    The number of columns of the matrix Q.
    @param[in]
    k               int. 0 <= k <= n.
                    The number of Householder reflectors that form Q.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension k.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSorgqr_bufferSize(hipsolverHandle_t handle,
                                                                int               m,
                                                                int               n,
                                                                int               k,
                                                                const float*      A,
                                                                int               lda,
                                                                const float*      tau,
                                                                int*              lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDorgqr_bufferSize(hipsolverHandle_t handle,
                                                                int               m,
                                                                int               n,
                                                                int               k,
                                                                const double*     A,
                                                                int               lda,
                                                                const double*     tau,
                                                                int*              lwork);
//! @}

/*! @{
    \brief Computes the size of the work array required by #hipsolverDnCungqr and
    #hipsolverDnZungqr.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix Q.
    @param[in]
    n               int. 0 <= n <= m.
                    The number of columns of the matrix Q.
    @param[in]
    k               int. 0 <= k <= n.
                    The number of Householder reflectors that form Q.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension k.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCungqr_bufferSize(hipsolverHandle_t      handle,
                                                                int                    m,
                                                                int                    n,
                                                                int                    k,
                                                                const hipFloatComplex* A,
                                                                int                    lda,
                                                                const hipFloatComplex* tau,
                                                                int*                   lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZungqr_bufferSize(hipsolverHandle_t       handle,
                                                                int                     m,
                                                                int                     n,
                                                                int                     k,
                                                                const hipDoubleComplex* A,
                                                                int                     lda,
                                                                const hipDoubleComplex* tau,
                                                                int*                    lwork);
//! @}

/*! @{
    \brief Generates an m-by-n matrix Q with orthogonal columns, defined as the
    product of k Householder reflectors as returned by geqrf.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix Q.
    @param[in]
    n               int. 0 <= n <= m.
                    The number of columns of the matrix Q.
    @param[in]
    k               int. 0 <= k <= n.
                    The number of Householder reflectors that form Q.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the Householder vectors as returned by geqrf in the
                    first k columns. On exit, the matrix Q.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension k.
                    The Householder scalars as returned by geqrf.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    The rocSOLVER backend always sets devInfo to 0.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSorgqr(hipsolverHandle_t handle,
                                                     int               m,
                                                     int               n,
                                                     int               k,
                                                     float*            A,
                                                     int               lda,
                                                     const float*      tau,
                                                     float*            work,
                                                     int               lwork,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDorgqr(hipsolverHandle_t handle,
                                                     int               m,
                                                     int               n,
                                                     int               k,
                                                     double*           A,
                                                     int               lda,
                                                     const double*     tau,
                                                     double*           work,
                                                     int               lwork,
                                                     int*              devInfo);
//! @}

/*! @{
    \brief Generates an m-by-n matrix Q with unitary columns, defined as the
    product of k Householder reflectors as returned by geqrf.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix Q.
    @param[in]
    n               int. 0 <= n <= m.
                    The number of columns of the matrix Q.
    @param[in]
    k               int. 0 <= k <= n.
                    The number of Householder reflectors that form Q.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the Householder vectors as returned by geqrf in the
                    first k columns. On exit, the matrix Q.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension k.
                    The Householder scalars as returned by geqrf.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    The rocSOLVER backend always sets devInfo to 0.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCungqr(hipsolverHandle_t      handle,
                                                     int                    m,
                                                     int                    n,
                                                     int                    k,
                                                     hipFloatComplex*       A,
                                                     int                    lda,
                                                     const hipFloatComplex* tau,
                                                     hipFloatComplex*       work,
                                                     int                    lwork,
                                                     int*                   devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZungqr(hipsolverHandle_t       handle,
                                                     int                     m,
                                                     int                     n,
                                                     int                     k,
                                                     hipDoubleComplex*       A,
                                                     int                     lda,
                                                     const hipDoubleComplex* tau,
                                                     hipDoubleComplex*       work,
                                                     int                     lwork,
                                                     int*                    devInfo);
//! @}

// orgtr/ungtr
/*! @{
    \brief Computes the size of the work array required by #hipsolverDnSorgtr and
    #hipsolverDnDorgtr.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether sytrd was called with the upper or lower
                    part of the matrix stored.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix Q.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension n-1.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSorgtr_bufferSize(hipsolverHandle_t handle,
                                                                hipblasFillMode_t uplo,
                                                                int               n,
                                                                const float*      A,
                                                                int               lda,
                                                                const float*      tau,
                                                                int*              lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDorgtr_bufferSize(hipsolverHandle_t handle,
                                                                hipblasFillMode_t uplo,
                                                                int               n,
                                                                const double*     A,
                                                                int               lda,
                                                                const double*     tau,
                                                                int*              lwork);
//! @}

/*! @{
    \brief Computes the size of the work array required by #hipsolverDnCungtr and
    #hipsolverDnZungtr.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether hetrd was called with the upper or lower
                    part of the matrix stored.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix Q.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension n-1.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCungtr_bufferSize(hipsolverHandle_t      handle,
                                                                hipblasFillMode_t      uplo,
                                                                int                    n,
                                                                const hipFloatComplex* A,
                                                                int                    lda,
                                                                const hipFloatComplex* tau,
                                                                int*                   lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZungtr_bufferSize(hipsolverHandle_t       handle,
                                                                hipblasFillMode_t       uplo,
                                                                int                     n,
                                                                const hipDoubleComplex* A,
                                                                int                     lda,
                                                                const hipDoubleComplex* tau,
                                                                int*                    lwork);
//! @}

/*! @{
    \brief Generates the n-by-n orthogonal matrix Q defined as the product of n-1
    Householder reflectors as returned by sytrd.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether sytrd was called with the upper or lower
                    part of the matrix stored.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix Q.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the Householder vectors as returned by sytrd.
                    On exit, the matrix Q.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension n-1.
                    The Householder scalars as returned by sytrd.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    The rocSOLVER backend always sets devInfo to 0.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSorgtr(hipsolverHandle_t handle,
                                                     hipblasFillMode_t uplo,
                                                     int               n,
                                                     float*            A,
                                                     int               lda,
                                                     const float*      tau,
                                                     float*            work,
                                                     int               lwork,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDorgtr(hipsolverHandle_t handle,
                                                     hipblasFillMode_t uplo,
                                                     int               n,
                                                     double*           A,
                                                     int               lda,
                                                     const double*     tau,
                                                     double*           work,
                                                     int               lwork,
                                                     int*              devInfo);
//! @}

/*! @{
    \brief Generates the n-by-n unitary matrix Q defined as the product of n-1
    Householder reflectors as returned by hetrd.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether hetrd was called with the upper or lower
                    part of the matrix stored.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix Q.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the Householder vectors as returned by hetrd.
                    On exit, the matrix Q.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension n-1.
                    The Householder scalars as returned by hetrd.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    The rocSOLVER backend always sets devInfo to 0.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCungtr(hipsolverHandle_t      handle,
                                                     hipblasFillMode_t      uplo,
                                                     int                    n,
                                                     hipFloatComplex*       A,
                                                     int                    lda,
                                                     const hipFloatComplex* tau,
                                                     hipFloatComplex*       work,
                                                     int                    lwork,
                                                     int*                   devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZungtr(hipsolverHandle_t       handle,
                                                     hipblasFillMode_t       uplo,
                                                     int                     n,
                                                     hipDoubleComplex*       A,
                                                     int                     lda,
                                                     const hipDoubleComplex* tau,
                                                     hipDoubleComplex*       work,
                                                     int                     lwork,
                                                     int*                    devInfo);
//! @}

// ormqr/unmqr
/*! @{
    \brief Computes the size of the work array required by #hipsolverDnSormqr and
    #hipsolverDnDormqr.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    side            hipblasSideMode_t.
                    Specifies from which side to apply Q.
    @param[in]
    trans           hipblasOperation_t.
                    Specifies whether Q or its transpose is applied.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix C.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix C.
    @param[in]
    k               int. k >= 0; k <= m if side is HIPBLAS_SIDE_LEFT, and
                    k <= n if side is HIPBLAS_SIDE_RIGHT.
                    The number of Householder reflectors that form Q.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*k.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= m if side is HIPBLAS_SIDE_LEFT, and
                    lda >= n if side is HIPBLAS_SIDE_RIGHT.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension k.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    C               pointer to type. Array on the GPU of dimension ldc*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    ldc             int. ldc >= m.
                    Specifies the leading dimension of C.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSormqr_bufferSize(hipsolverHandle_t  handle,
                                                                hipblasSideMode_t  side,
                                                                hipblasOperation_t trans,
                                                                int                m,
                                                                int                n,
                                                                int                k,
                                                                const float*       A,
                                                                int                lda,
                                                                const float*       tau,
                                                                const float*       C,
                                                                int                ldc,
                                                                int*               lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDormqr_bufferSize(hipsolverHandle_t  handle,
                                                                hipblasSideMode_t  side,
                                                                hipblasOperation_t trans,
                                                                int                m,
                                                                int                n,
                                                                int                k,
                                                                const double*      A,
                                                                int                lda,
                                                                const double*      tau,
                                                                const double*      C,
                                                                int                ldc,
                                                                int*               lwork);
//! @}

/*! @{
    \brief Computes the size of the work array required by #hipsolverDnCunmqr and
    #hipsolverDnZunmqr.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    side            hipblasSideMode_t.
                    Specifies from which side to apply Q.
    @param[in]
    trans           hipblasOperation_t.
                    Specifies whether Q or its conjugate transpose is applied.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix C.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix C.
    @param[in]
    k               int. k >= 0; k <= m if side is HIPBLAS_SIDE_LEFT, and
                    k <= n if side is HIPBLAS_SIDE_RIGHT.
                    The number of Householder reflectors that form Q.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*k.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= m if side is HIPBLAS_SIDE_LEFT, and
                    lda >= n if side is HIPBLAS_SIDE_RIGHT.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension k.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    C               pointer to type. Array on the GPU of dimension ldc*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    ldc             int. ldc >= m.
                    Specifies the leading dimension of C.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCunmqr_bufferSize(hipsolverHandle_t      handle,
                                                                hipblasSideMode_t      side,
                                                                hipblasOperation_t     trans,
                                                                int                    m,
                                                                int                    n,
                                                                int                    k,
                                                                const hipFloatComplex* A,
                                                                int                    lda,
                                                                const hipFloatComplex* tau,
                                                                const hipFloatComplex* C,
                                                                int                    ldc,
                                                                int*                   lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZunmqr_bufferSize(hipsolverHandle_t       handle,
                                                                hipblasSideMode_t       side,
                                                                hipblasOperation_t      trans,
                                                                int                     m,
                                                                int                     n,
                                                                int                     k,
                                                                const hipDoubleComplex* A,
                                                                int                     lda,
                                                                const hipDoubleComplex* tau,
                                                                const hipDoubleComplex* C,
                                                                int                     ldc,
                                                                int*                    lwork);
//! @}

/*! @{
    \brief Multiplies a general m-by-n matrix C by the matrix Q of a QR factorization
    as returned by geqrf.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    side            hipblasSideMode_t.
                    Specifies from which side to apply Q.
    @param[in]
    trans           hipblasOperation_t.
                    Specifies whether Q or its transpose is applied.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix C.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix C.
    @param[in]
    k               int. k >= 0; k <= m if side is HIPBLAS_SIDE_LEFT, and
                    k <= n if side is HIPBLAS_SIDE_RIGHT.
                    The number of Householder reflectors that form Q.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*k.
                    The Householder vectors as returned by geqrf in the first k columns.
    @param[in]
    lda             int. lda >= m if side is HIPBLAS_SIDE_LEFT, and
                    lda >= n if side is HIPBLAS_SIDE_RIGHT.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension k.
                    The Householder scalars as returned by geqrf.
    @param[inout]
    C               pointer to type. Array on the GPU of dimension ldc*n.
                    On entry, the matrix C. On exit, C is overwritten by
                    Q*C, C*Q, Q^T*C, or C*Q^T.
    @param[in]
    ldc             int. ldc >= m.
                    Specifies the leading dimension of C.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    The rocSOLVER backend always sets devInfo to 0.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSormqr(hipsolverHandle_t  handle,
                                                     hipblasSideMode_t  side,
                                                     hipblasOperation_t trans,
                                                     int                m,
                                                     int                n,
                                                     int                k,
                                                     const float*       A,
                                                     int                lda,
                                                     const float*       tau,
                                                     float*             C,
                                                     int                ldc,
                                                     float*             work,
                                                     int                lwork,
                                                     int*               devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDormqr(hipsolverHandle_t  handle,
                                                     hipblasSideMode_t  side,
                                                     hipblasOperation_t trans,
                                                     int                m,
                                                     int                n,
                                                     int                k,
                                                     const double*      A,
                                                     int                lda,
                                                     const double*      tau,
                                                     double*            C,
                                                     int                ldc,
                                                     double*            work,
                                                     int                lwork,
                                                     int*               devInfo);
//! @}

/*! @{
    \brief Multiplies a general m-by-n matrix C by the matrix Q of a QR factorization
    as returned by geqrf.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    side            hipblasSideMode_t.
                    Specifies from which side to apply Q.
    @param[in]
    trans           hipblasOperation_t.
                    Specifies whether Q or its conjugate transpose is applied.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix C.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix C.
    @param[in]
    k               int. k >= 0; k <= m if side is HIPBLAS_SIDE_LEFT, and
                    k <= n if side is HIPBLAS_SIDE_RIGHT.
                    The number of Householder reflectors that form Q.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*k.
                    The Householder vectors as returned by geqrf in the first k columns.
    @param[in]
    lda             int. lda >= m if side is HIPBLAS_SIDE_LEFT, and
                    lda >= n if side is HIPBLAS_SIDE_RIGHT.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension k.
                    The Householder scalars as returned by geqrf.
    @param[inout]
    C               pointer to type. Array on the GPU of dimension ldc*n.
                    On entry, the matrix C. On exit, C is overwritten by
                    Q*C, C*Q, Q^H*C, or C*Q^H.
    @param[in]
    ldc             int. ldc >= m.
                    Specifies the leading dimension of C.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    The rocSOLVER backend always sets devInfo to 0.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCunmqr(hipsolverHandle_t      handle,
                                                     hipblasSideMode_t      side,
                                                     hipblasOperation_t     trans,
                                                     int                    m,
                                                     int                    n,
                                                     int                    k,
                                                     const hipFloatComplex* A,
                                                     int                    lda,
                                                     const hipFloatComplex* tau,
                                                     hipFloatComplex*       C,
                                                     int                    ldc,
                                                     hipFloatComplex*       work,
                                                     int                    lwork,
                                                     int*                   devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZunmqr(hipsolverHandle_t       handle,
                                                     hipblasSideMode_t       side,
                                                     hipblasOperation_t      trans,
                                                     int                     m,
                                                     int                     n,
                                                     int                     k,
                                                     const hipDoubleComplex* A,
                                                     int                     lda,
                                                     const hipDoubleComplex* tau,
                                                     hipDoubleComplex*       C,
                                                     int                     ldc,
                                                     hipDoubleComplex*       work,
                                                     int                     lwork,
                                                     int*                    devInfo);
//! @}

// ormtr/unmtr
/*! @{
    \brief Computes the size of the work array required by #hipsolverDnSormtr and
    #hipsolverDnDormtr.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    side            hipblasSideMode_t.
                    Specifies from which side to apply Q.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether sytrd was called with the upper or lower
                    part of the matrix stored.
    @param[in]
    trans           hipblasOperation_t.
                    Specifies whether Q or its transpose is applied.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix C.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix C.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*nq, where
                    nq = m if side is HIPBLAS_SIDE_LEFT, and nq = n if side is HIPBLAS_SIDE_RIGHT.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= nq.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension nq-1.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    C               pointer to type. Array on the GPU of dimension ldc*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    ldc             int. ldc >= m.
                    Specifies the leading dimension of C.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSormtr_bufferSize(hipsolverHandle_t  handle,
                                                                hipblasSideMode_t  side,
                                                                hipblasFillMode_t  uplo,
                                                                hipblasOperation_t trans,
                                                                int                m,
                                                                int                n,
                                                                const float*       A,
                                                                int                lda,
                                                                const float*       tau,
                                                                const float*       C,
                                                                int                ldc,
                                                                int*               lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDormtr_bufferSize(hipsolverHandle_t  handle,
                                                                hipblasSideMode_t  side,
                                                                hipblasFillMode_t  uplo,
                                                                hipblasOperation_t trans,
                                                                int                m,
                                                                int                n,
                                                                const double*      A,
                                                                int                lda,
                                                                const double*      tau,
                                                                const double*      C,
                                                                int                ldc,
                                                                int*               lwork);
//! @}

/*! @{
    \brief Computes the size of the work array required by #hipsolverDnCunmtr and
    #hipsolverDnZunmtr.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    side            hipblasSideMode_t.
                    Specifies from which side to apply Q.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether hetrd was called with the upper or lower
                    part of the matrix stored.
    @param[in]
    trans           hipblasOperation_t.
                    Specifies whether Q or its conjugate transpose is applied.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix C.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix C.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*nq, where
                    nq = m if side is HIPBLAS_SIDE_LEFT, and nq = n if side is HIPBLAS_SIDE_RIGHT.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= nq.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension nq-1.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    C               pointer to type. Array on the GPU of dimension ldc*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    ldc             int. ldc >= m.
                    Specifies the leading dimension of C.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCunmtr_bufferSize(hipsolverHandle_t      handle,
                                                                hipblasSideMode_t      side,
                                                                hipblasFillMode_t      uplo,
                                                                hipblasOperation_t     trans,
                                                                int                    m,
                                                                int                    n,
                                                                const hipFloatComplex* A,
                                                                int                    lda,
                                                                const hipFloatComplex* tau,
                                                                const hipFloatComplex* C,
                                                                int                    ldc,
                                                                int*                   lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZunmtr_bufferSize(hipsolverHandle_t       handle,
                                                                hipblasSideMode_t       side,
                                                                hipblasFillMode_t       uplo,
                                                                hipblasOperation_t      trans,
                                                                int                     m,
                                                                int                     n,
                                                                const hipDoubleComplex* A,
                                                                int                     lda,
                                                                const hipDoubleComplex* tau,
                                                                const hipDoubleComplex* C,
                                                                int                     ldc,
                                                                int*                    lwork);
//! @}

/*! @{
    \brief Multiplies a general m-by-n matrix C by the orthogonal matrix Q of a
    tridiagonal reduction as returned by sytrd.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    side            hipblasSideMode_t.
                    Specifies from which side to apply Q.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether sytrd was called with the upper or lower
                    part of the matrix stored.
    @param[in]
    trans           hipblasOperation_t.
                    Specifies whether Q or its transpose is applied.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix C.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix C.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*nq, where
                    nq = m if side is HIPBLAS_SIDE_LEFT, and nq = n if side is HIPBLAS_SIDE_RIGHT.
                    The Householder vectors as returned by sytrd.
    @param[in]
    lda             int. lda >= nq.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension nq-1.
                    The Householder scalars as returned by sytrd.
    @param[inout]
    C               pointer to type. Array on the GPU of dimension ldc*n.
                    On entry, the matrix C. On exit, C is overwritten by
                    Q*C, C*Q, Q^T*C, or C*Q^T.
    @param[in]
    ldc             int. ldc >= m.
                    Specifies the leading dimension of C.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    The rocSOLVER backend always sets devInfo to 0.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSormtr(hipsolverHandle_t  handle,
                                                     hipblasSideMode_t  side,
                                                     hipblasFillMode_t  uplo,
                                                     hipblasOperation_t trans,
                                                     int                m,
                                                     int                n,
                                                     float*             A,
                                                     int                lda,
                                                     float*             tau,
                                                     float*             C,
                                                     int                ldc,
                                                     float*             work,
                                                     int                lwork,
                                                     int*               devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDormtr(hipsolverHandle_t  handle,
                                                     hipblasSideMode_t  side,
                                                     hipblasFillMode_t  uplo,
                                                     hipblasOperation_t trans,
                                                     int                m,
                                                     int                n,
                                                     double*            A,
                                                     int                lda,
                                                     double*            tau,
                                                     double*            C,
                                                     int                ldc,
                                                     double*            work,
                                                     int                lwork,
                                                     int*               devInfo);
//! @}

/*! @{
    \brief Multiplies a general m-by-n matrix C by the unitary matrix Q of a
    tridiagonal reduction as returned by hetrd.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    side            hipblasSideMode_t.
                    Specifies from which side to apply Q.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether hetrd was called with the upper or lower
                    part of the matrix stored.
    @param[in]
    trans           hipblasOperation_t.
                    Specifies whether Q or its conjugate transpose is applied.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix C.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix C.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*nq, where
                    nq = m if side is HIPBLAS_SIDE_LEFT, and nq = n if side is HIPBLAS_SIDE_RIGHT.
                    The Householder vectors as returned by hetrd.
    @param[in]
    lda             int. lda >= nq.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension nq-1.
                    The Householder scalars as returned by hetrd.
    @param[inout]
    C               pointer to type. Array on the GPU of dimension ldc*n.
                    On entry, the matrix C. On exit, C is overwritten by
                    Q*C, C*Q, Q^H*C, or C*Q^H.
    @param[in]
    ldc             int. ldc >= m.
                    Specifies the leading dimension of C.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    The rocSOLVER backend always sets devInfo to 0.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCunmtr(hipsolverHandle_t  handle,
                                                     hipblasSideMode_t  side,
                                                     hipblasFillMode_t  uplo,
                                                     hipblasOperation_t trans,
                                                     int                m,
                                                     int                n,
                                                     hipFloatComplex*   A,
                                                     int                lda,
                                                     hipFloatComplex*   tau,
                                                     hipFloatComplex*   C,
                                                     int                ldc,
                                                     hipFloatComplex*   work,
                                                     int                lwork,
                                                     int*               devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZunmtr(hipsolverHandle_t  handle,
                                                     hipblasSideMode_t  side,
                                                     hipblasFillMode_t  uplo,
                                                     hipblasOperation_t trans,
                                                     int                m,
                                                     int                n,
                                                     hipDoubleComplex*  A,
                                                     int                lda,
                                                     hipDoubleComplex*  tau,
                                                     hipDoubleComplex*  C,
                                                     int                ldc,
                                                     hipDoubleComplex*  work,
                                                     int                lwork,
                                                     int*               devInfo);
//! @}

// gebrd
/*! @{
    \brief Computes the size of the work array required by #hipsolverDnSgebrd, #hipsolverDnDgebrd,
    #hipsolverDnCgebrd, and #hipsolverDnZgebrd.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix A.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix A.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine.
                    With the rocSOLVER backend the size is in bytes; with the cuSOLVER backend it
                    is in number of elements. Allocating lwork elements is sufficient for both.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSgebrd_bufferSize(hipsolverHandle_t handle,
                                                                int               m,
                                                                int               n,
                                                                int*              lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDgebrd_bufferSize(hipsolverHandle_t handle,
                                                                int               m,
                                                                int               n,
                                                                int*              lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCgebrd_bufferSize(hipsolverHandle_t handle,
                                                                int               m,
                                                                int               n,
                                                                int*              lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZgebrd_bufferSize(hipsolverHandle_t handle,
                                                                int               m,
                                                                int               n,
                                                                int*              lwork);
//! @}

/*! @{
    \brief Computes the bidiagonal form of a general m-by-n matrix A.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix A.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the m-by-n matrix to be reduced.
                    On exit, the elements on the diagonal and superdiagonal (if m >= n), or
                    subdiagonal (if m < n) contain the bidiagonal form B; the remaining elements
                    contain the Householder vectors that define Q and P.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[out]
    D               pointer to real type. Array on the GPU of dimension min(m,n).
                    The diagonal elements of B.
    @param[out]
    E               pointer to real type. Array on the GPU of dimension min(m,n)-1.
                    The off-diagonal elements of B.
    @param[out]
    tauq            pointer to type. Array on the GPU of dimension min(m,n).
                    The Householder scalars associated with the matrix Q.
    @param[out]
    taup            pointer to type. Array on the GPU of dimension min(m,n).
                    The Householder scalars associated with the matrix P.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work, as returned by the matching _bufferSize function.
                    The rocSOLVER backend interprets lwork as a number of bytes, the cuSOLVER
                    backend as a number of elements.
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    The rocSOLVER backend always sets devInfo to 0.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSgebrd(hipsolverHandle_t handle,
                                                     int               m,
                                                     int               n,
                                                     float*            A,
                                                     int               lda,
                                                     float*            D,
                                                     float*            E,
                                                     float*            tauq,
                                                     float*            taup,
                                                     float*            work,
                                                     int               lwork,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDgebrd(hipsolverHandle_t handle,
                                                     int               m,
                                                     int               n,
                                                     double*           A,
                                                     int               lda,
                                                     double*           D,
                                                     double*           E,
                                                     double*           tauq,
                                                     double*           taup,
                                                     double*           work,
                                                     int               lwork,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCgebrd(hipsolverHandle_t handle,
                                                     int               m,
                                                     int               n,
                                                     hipFloatComplex*  A,
                                                     int               lda,
                                                     float*            D,
                                                     float*            E,
                                                     hipFloatComplex*  tauq,
                                                     hipFloatComplex*  taup,
                                                     hipFloatComplex*  work,
                                                     int               lwork,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZgebrd(hipsolverHandle_t handle,
                                                     int               m,
                                                     int               n,
                                                     hipDoubleComplex* A,
                                                     int               lda,
                                                     double*           D,
                                                     double*           E,
                                                     hipDoubleComplex* tauq,
                                                     hipDoubleComplex* taup,
                                                     hipDoubleComplex* work,
                                                     int               lwork,
                                                     int*              devInfo);
//! @}

// gels
/*! @{
    \brief Computes the size of the work array required by #hipsolverDnSSgels, #hipsolverDnDDgels,
    #hipsolverDnCCgels, and #hipsolverDnZZgels.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix A. The cuSOLVER backend requires m >= n.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix A.
    @param[in]
    nrhs            int. nrhs >= 0.
                    The number of columns of the matrices B and X.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[in]
    B               pointer to type. Array on the GPU of dimension ldb*nrhs.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    ldb             int. ldb >= max(m,n).
                    Specifies the leading dimension of B.
    @param[in]
    X               pointer to type. Array on the GPU of dimension ldx*nrhs.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    ldx             int. ldx >= n.
                    Specifies the leading dimension of X.
    @param[in]
    work            pointer to void. Array on the GPU.
                    Not referenced; it can be null.
    @param[out]
    lwork           pointer to size_t on the host.
                    Returns the size in bytes of the work array required by the matching routine.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSSgels_bufferSize(hipsolverHandle_t handle,
                                                                int               m,
                                                                int               n,
                                                                int               nrhs,
                                                                float*            A,
                                                                int               lda,
                                                                float*            B,
                                                                int               ldb,
                                                                float*            X,
                                                                int               ldx,
                                                                void*             work,
                                                                size_t*           lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDDgels_bufferSize(hipsolverHandle_t handle,
                                                                int               m,
                                                                int               n,
                                                                int               nrhs,
                                                                double*           A,
                                                                int               lda,
                                                                double*           B,
                                                                int               ldb,
                                                                double*           X,
                                                                int               ldx,
                                                                void*             work,
                                                                size_t*           lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCCgels_bufferSize(hipsolverHandle_t handle,
                                                                int               m,
                                                                int               n,
                                                                int               nrhs,
                                                                hipFloatComplex*  A,
                                                                int               lda,
                                                                hipFloatComplex*  B,
                                                                int               ldb,
                                                                hipFloatComplex*  X,
                                                                int               ldx,
                                                                void*             work,
                                                                size_t*           lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZZgels_bufferSize(hipsolverHandle_t handle,
                                                                int               m,
                                                                int               n,
                                                                int               nrhs,
                                                                hipDoubleComplex* A,
                                                                int               lda,
                                                                hipDoubleComplex* B,
                                                                int               ldb,
                                                                hipDoubleComplex* X,
                                                                int               ldx,
                                                                void*             work,
                                                                size_t*           lwork);
//! @}

/*! @{
    \brief Solves the least-squares problem min ||B - A*X|| for a general m-by-n matrix A.

    \details
    The rocSOLVER backend uses a QR factorization if m >= n, or an LQ factorization if
    m < n, in the working precision and does not perform iterative refinement.
    With the rocSOLVER backend, X may be the same array as B (with ldx = ldb); the solution
    then overwrites B.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix A. The cuSOLVER backend requires m >= n.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix A.
    @param[in]
    nrhs            int. nrhs >= 0.
                    The number of columns of the matrices B and X.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the m-by-n matrix A.
                    On exit, the contents of A may be overwritten. The rocSOLVER backend returns
                    the QR factorization of A as computed by geqrf if m >= n, or the LQ
                    factorization of A as computed by gelqf if m < n.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[inout]
    B               pointer to type. Array on the GPU of dimension ldb*nrhs.
                    On entry, the right-hand side matrix B.
                    The rocSOLVER backend does not modify B unless X = B, in which case the
                    solution is computed in place.
    @param[in]
    ldb             int. ldb >= max(m,n).
                    Specifies the leading dimension of B.
    @param[out]
    X               pointer to type. Array on the GPU of dimension ldx*nrhs.
                    The n-by-nrhs solution matrix X.
    @param[in]
    ldx             int. ldx >= n.
                    Specifies the leading dimension of X. If X = B, ldx must equal ldb.
    @param[inout]
    work            pointer to void. Workspace array on the GPU of lwork bytes.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           size_t.
                    Size in bytes of work, as returned by the matching _bufferSize function.
    @param[out]
    niters          pointer to an int on the host.
                    The number of iterations of iterative refinement performed (cuSOLVER
                    backend). Not referenced by the rocSOLVER backend.
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    If devInfo = i > 0, the solution could not be computed because A is
                    rank deficient; the i-th diagonal element of its triangular factor is zero.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSSgels(hipsolverHandle_t handle,
                                                     int               m,
                                                     int               n,
                                                     int               nrhs,
                                                     float*            A,
                                                     int               lda,
                                                     float*            B,
                                                     int               ldb,
                                                     float*            X,
                                                     int               ldx,
                                                     void*             work,
                                                     size_t            lwork,
                                                     int*              niters,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDDgels(hipsolverHandle_t handle,
                                                     int               m,
                                                     int               n,
                                                     int               nrhs,
                                                     double*           A,
                                                     int               lda,
                                                     double*           B,
                                                     int               ldb,
                                                     double*           X,
                                                     int               ldx,
                                                     void*             work,
                                                     size_t            lwork,
                                                     int*              niters,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCCgels(hipsolverHandle_t handle,
                                                     int               m,
                                                     int               n,
                                                     int               nrhs,
                                                     hipFloatComplex*  A,
                                                     int               lda,
                                                     hipFloatComplex*  B,
                                                     int               ldb,
                                                     hipFloatComplex*  X,
                                                     int               ldx,
                                                     void*             work,
                                                     size_t            lwork,
                                                     int*              niters,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZZgels(hipsolverHandle_t handle,
                                                     int               m,
                                                     int               n,
                                                     int               nrhs,
                                                     hipDoubleComplex* A,
                                                     int               lda,
                                                     hipDoubleComplex* B,
                                                     int               ldb,
                                                     hipDoubleComplex* X,
                                                     int               ldx,
                                                     void*             work,
                                                     size_t            lwork,
                                                     int*              niters,
                                                     int*              devInfo);
//! @}

// geqrf
/*! @{
    \brief Computes the size of the work array required by #hipsolverDnSgeqrf, #hipsolverDnDgeqrf,
    #hipsolverDnCgeqrf, and #hipsolverDnZgeqrf.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix A.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine.
                    With the rocSOLVER backend the size is in bytes; with the cuSOLVER backend it
                    is in number of elements. Allocating lwork elements is sufficient for both.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSgeqrf_bufferSize(
    hipsolverHandle_t handle, int m, int n, float* A, int lda, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDgeqrf_bufferSize(
    hipsolverHandle_t handle, int m, int n, double* A, int lda, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCgeqrf_bufferSize(
    hipsolverHandle_t handle, int m, int n, hipFloatComplex* A, int lda, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZgeqrf_bufferSize(
    hipsolverHandle_t handle, int m, int n, hipDoubleComplex* A, int lda, int* lwork);
//! @}

/*! @{
    \brief Computes a QR factorization of a general m-by-n matrix A.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix A.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the m-by-n matrix A to be factored.
                    On exit, the elements on and above the diagonal contain the factor R; the
                    elements below the diagonal are the last m - i elements of Householder
                    vector v_i.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[out]
    tau             pointer to type. Array on the GPU of dimension min(m,n).
                    The Householder scalars.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work, as returned by the matching _bufferSize function.
                    The rocSOLVER backend interprets lwork as a number of bytes, the cuSOLVER
                    backend as a number of elements.
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    The rocSOLVER backend always sets devInfo to 0.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSgeqrf(hipsolverHandle_t handle,
                                                     int               m,
                                                     int               n,
                                                     float*            A,
                                                     int               lda,
                                                     float*            tau,
                                                     float*            work,
                                                     int               lwork,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDgeqrf(hipsolverHandle_t handle,
                                                     int               m,
                                                     int               n,
                                                     double*           A,
                                                     int               lda,
                                                     double*           tau,
                                                     double*           work,
                                                     int               lwork,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCgeqrf(hipsolverHandle_t handle,
                                                     int               m,
                                                     int               n,
                                                     hipFloatComplex*  A,
                                                     int               lda,
                                                     hipFloatComplex*  tau,
                                                     hipFloatComplex*  work,
                                                     int               lwork,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZgeqrf(hipsolverHandle_t handle,
                                                     int               m,
                                                     int               n,
                                                     hipDoubleComplex* A,
                                                     int               lda,
                                                     hipDoubleComplex* tau,
                                                     hipDoubleComplex* work,
                                                     int               lwork,
                                                     int*              devInfo);
//! @}

// gesv
/*! @{
    \brief Computes the size of the work array required by #hipsolverDnSSgesv, #hipsolverDnDDgesv,
    #hipsolverDnCCgesv, and #hipsolverDnZZgesv.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    nrhs            int. nrhs >= 0.
                    The number of columns of the matrices B and X.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    devIpiv         pointer to an int. Array on the GPU of dimension n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    B               pointer to type. Array on the GPU of dimension ldb*nrhs.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[in]
    X               pointer to type. Array on the GPU of dimension ldx*nrhs.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    ldx             int. ldx >= n.
                    Specifies the leading dimension of X.
    @param[in]
    work            pointer to void. Array on the GPU.
                    Not referenced; it can be null.
    @param[out]
    lwork           pointer to size_t on the host.
                    Returns the size in bytes of the work array required by the matching routine.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSSgesv_bufferSize(hipsolverHandle_t handle,
                                                                int               n,
                                                                int               nrhs,
                                                                float*            A,
                                                                int               lda,
                                                                int*              devIpiv,
                                                                float*            B,
                                                                int               ldb,
                                                                float*            X,
                                                                int               ldx,
                                                                void*             work,
                                                                size_t*           lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDDgesv_bufferSize(hipsolverHandle_t handle,
                                                                int               n,
                                                                int               nrhs,
                                                                double*           A,
                                                                int               lda,
                                                                int*              devIpiv,
                                                                double*           B,
                                                                int               ldb,
                                                                double*           X,
                                                                int               ldx,
                                                                void*             work,
                                                                size_t*           lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCCgesv_bufferSize(hipsolverHandle_t handle,
                                                                int               n,
                                                                int               nrhs,
                                                                hipFloatComplex*  A,
                                                                int               lda,
                                                                int*              devIpiv,
                                                                hipFloatComplex*  B,
                                                                int               ldb,
                                                                hipFloatComplex*  X,
                                                                int               ldx,
                                                                void*             work,
                                                                size_t*           lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZZgesv_bufferSize(hipsolverHandle_t handle,
                                                                int               n,
                                                                int               nrhs,
                                                                hipDoubleComplex* A,
                                                                int               lda,
                                                                int*              devIpiv,
                                                                hipDoubleComplex* B,
                                                                int               ldb,
                                                                hipDoubleComplex* X,
                                                                int               ldx,
                                                                void*             work,
                                                                size_t*           lwork);
//! @}

/*! @{
    \brief Solves the linear system A*X = B for a general n-by-n matrix A using its
    LU factorization with partial pivoting.

    \details
    The rocSOLVER backend factorizes A in the working precision and does not
    perform iterative refinement.
    With the rocSOLVER backend, X may be the same array as B (with ldx = ldb); the solution
    then overwrites B.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    nrhs            int. nrhs >= 0.
                    The number of columns of the matrices B and X.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the n-by-n matrix A.
                    On exit, the contents of A may be overwritten. The rocSOLVER backend returns
                    the factors L and U of the LU factorization of A.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[out]
    devIpiv         pointer to an int. Array on the GPU of dimension n.
                    The pivot indices of the LU factorization.
    @param[inout]
    B               pointer to type. Array on the GPU of dimension ldb*nrhs.
                    On entry, the right-hand side matrix B.
                    The rocSOLVER backend does not modify B unless X = B, in which case the
                    solution is computed in place.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[out]
    X               pointer to type. Array on the GPU of dimension ldx*nrhs.
                    The n-by-nrhs solution matrix X.
    @param[in]
    ldx             int. ldx >= n.
                    Specifies the leading dimension of X. If X = B, ldx must equal ldb.
    @param[inout]
    work            pointer to void. Workspace array on the GPU of lwork bytes.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           size_t.
                    Size in bytes of work, as returned by the matching _bufferSize function.
    @param[out]
    niters          pointer to an int on the host.
                    The number of iterations of iterative refinement performed (cuSOLVER
                    backend). Not referenced by the rocSOLVER backend.
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    If devInfo = i > 0, U is singular and the solution could not be computed;
                    U[i,i] is the first zero element in the diagonal.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSSgesv(hipsolverHandle_t handle,
                                                     int               n,
                                                     int               nrhs,
                                                     float*            A,
                                                     int               lda,
                                                     int*              devIpiv,
                                                     float*            B,
                                                     int               ldb,
                                                     float*            X,
                                                     int               ldx,
                                                     void*             work,
                                                     size_t            lwork,
                                                     int*              niters,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDDgesv(hipsolverHandle_t handle,
                                                     int               n,
                                                     int               nrhs,
                                                     double*           A,
                                                     int               lda,
                                                     int*              devIpiv,
                                                     double*           B,
                                                     int               ldb,
                                                     double*           X,
                                                     int               ldx,
                                                     void*             work,
                                                     size_t            lwork,
                                                     int*              niters,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCCgesv(hipsolverHandle_t handle,
                                                     int               n,
                                                     int               nrhs,
                                                     hipFloatComplex*  A,
                                                     int               lda,
                                                     int*              devIpiv,
                                                     hipFloatComplex*  B,
                                                     int               ldb,
                                                     hipFloatComplex*  X,
                                                     int               ldx,
                                                     void*             work,
                                                     size_t            lwork,
                                                     int*              niters,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZZgesv(hipsolverHandle_t handle,
                                                     int               n,
                                                     int               nrhs,
                                                     hipDoubleComplex* A,
                                                     int               lda,
                                                     int*              devIpiv,
                                                     hipDoubleComplex* B,
                                                     int               ldb,
                                                     hipDoubleComplex* X,
                                                     int               ldx,
                                                     void*             work,
                                                     size_t            lwork,
                                                     int*              niters,
                                                     int*              devInfo);
//! @}

// gesvd
/*! @{
    \brief Computes the size of the work array required by #hipsolverDnSgesvd, #hipsolverDnDgesvd,
    #hipsolverDnCgesvd, and #hipsolverDnZgesvd.

    \details
    Because jobu and jobv are not arguments of this function, the rocSOLVER backend
    computes the workspace required by every combination of jobu and jobv and
    returns the maximum. The returned size may be larger than needed and the
    function is slower than #hipsolverSgesvd_bufferSize.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix A.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix A.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSgesvd_bufferSize(hipsolverHandle_t handle,
                                                                int               m,
                                                                int               n,
                                                                int*              lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDgesvd_bufferSize(hipsolverHandle_t handle,
                                                                int               m,
                                                                int               n,
                                                                int*              lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCgesvd_bufferSize(hipsolverHandle_t handle,
                                                                int               m,
                                                                int               n,
                                                                int*              lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZgesvd_bufferSize(hipsolverHandle_t handle,
                                                                int               m,
                                                                int               n,
                                                                int*              lwork);
//! @}

/*! @{
    \brief Computes the singular value decomposition (SVD) A = U*S*V^H of a general
    m-by-n matrix A.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    jobu            signed char.
                    Specifies how the left singular vectors are computed:
                    'A': all m columns of U are computed;
                    'S': the first min(m,n) columns of U are computed;
                    'O': the first min(m,n) columns of U overwrite A;
                    'N': no left singular vectors are computed.
    @param[in]
    jobv            signed char.
                    Specifies how the right singular vectors (rows of V^H) are computed:
                    'A': all n rows of V^H are computed;
                    'S': the first min(m,n) rows of V^H are computed;
                    'O': the first min(m,n) rows of V^H overwrite A;
                    'N': no right singular vectors are computed.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix A.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the m-by-n matrix A.
                    On exit, if jobu = 'O' or jobv = 'O', the computed singular vectors;
                    otherwise, the contents of A are destroyed.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[out]
    S               pointer to real type. Array on the GPU of dimension min(m,n).
                    The singular values of A in decreasing order.
    @param[out]
    U               pointer to type. Array on the GPU of dimension ldu*m if jobu = 'A',
                    or ldu*min(m,n) if jobu = 'S'.
                    The left singular vectors stored as columns. Not referenced if jobu = 'N' or
                    'O'.
    @param[in]
    ldu             int. ldu >= m if jobu = 'A' or 'S', and ldu >= 1 otherwise.
                    Specifies the leading dimension of U.
    @param[out]
    V               pointer to type. Array on the GPU of dimension ldv*n.
                    The right singular vectors stored as rows, that is, the matrix V^H.
                    Not referenced if jobv = 'N' or 'O'.
    @param[in]
    ldv             int. ldv >= n if jobv = 'A', ldv >= min(m,n) if jobv = 'S',
                    and ldv >= 1 otherwise.
                    Specifies the leading dimension of V.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    rwork           pointer to real type. Array on the GPU of dimension min(m,n)-1.
                    On exit, the superdiagonal elements of the bidiagonal matrix that did not
                    converge to zero (if devInfo > 0). With the rocSOLVER backend, rwork can be
                    null, in which case the space is taken from work or, if work is null or
                    lwork is 0, allocated from the handle-managed device workspace.
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    If devInfo = i > 0, the algorithm did not converge; i elements of the
                    superdiagonal did not converge to zero.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSgesvd(hipsolverHandle_t handle,
                                                     signed char       jobu,
                                                     signed char       jobv,
                                                     int               m,
                                                     int               n,
                                                     float*            A,
                                                     int               lda,
                                                     float*            S,
                                                     float*            U,
                                                     int               ldu,
                                                     float*            V,
                                                     int               ldv,
                                                     float*            work,
                                                     int               lwork,
                                                     float*            rwork,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDgesvd(hipsolverHandle_t handle,
                                                     signed char       jobu,
                                                     signed char       jobv,
                                                     int               m,
                                                     int               n,
                                                     double*           A,
                                                     int               lda,
                                                     double*           S,
                                                     double*           U,
                                                     int               ldu,
                                                     double*           V,
                                                     int               ldv,
                                                     double*           work,
                                                     int               lwork,
                                                     double*           rwork,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCgesvd(hipsolverHandle_t handle,
                                                     signed char       jobu,
                                                     signed char       jobv,
                                                     int               m,
                                                     int               n,
                                                     hipFloatComplex*  A,
                                                     int               lda,
                                                     float*            S,
                                                     hipFloatComplex*  U,
                                                     int               ldu,
                                                     hipFloatComplex*  V,
                                                     int               ldv,
                                                     hipFloatComplex*  work,
                                                     int               lwork,
                                                     float*            rwork,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZgesvd(hipsolverHandle_t handle,
                                                     signed char       jobu,
                                                     signed char       jobv,
                                                     int               m,
                                                     int               n,
                                                     hipDoubleComplex* A,
                                                     int               lda,
                                                     double*           S,
                                                     hipDoubleComplex* U,
                                                     int               ldu,
                                                     hipDoubleComplex* V,
                                                     int               ldv,
                                                     hipDoubleComplex* work,
                                                     int               lwork,
                                                     double*           rwork,
                                                     int*              devInfo);
//! @}

// gesvdj
/*! @{
    \brief Computes the size of the work array required by #hipsolverDnSgesvdj, #hipsolverDnDgesvdj,
    #hipsolverDnCgesvdj, and #hipsolverDnZgesvdj.

    @param[in]
    handle          hipsolverDnHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the singular vectors are computed.
    @param[in]
    econ            int.
                    If econ is nonzero, only the first min(m,n) singular vectors are computed
                    (economy size); otherwise, U is m-by-m and V is n-by-n.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix A.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[in]
    S               pointer to real type. Array on the GPU of dimension min(m,n).
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    U               pointer to type. Array on the GPU of dimension
                    ldu*m, or ldu*min(m,n) if econ is nonzero.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    ldu             int. ldu >= m.
                    Specifies the leading dimension of U.
    @param[in]
    V               pointer to type. Array on the GPU of dimension
                    ldv*n, or ldv*min(m,n) if econ is nonzero.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    ldv             int. ldv >= n.
                    Specifies the leading dimension of V.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    @param[in]
    params          hipsolverGesvdjInfo_t.
                    Tolerance and maximum number of sweeps, as set with
                    #hipsolverDnXgesvdjSetTolerance and #hipsolverDnXgesvdjSetMaxSweeps.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSgesvdj_bufferSize(hipsolverDnHandle_t   handle,
                                                                 hipsolverEigMode_t    jobz,
                                                                 int                   econ,
                                                                 int                   m,
                                                                 int                   n,
                                                                 const float*          A,
                                                                 int                   lda,
                                                                 const float*          S,
                                                                 const float*          U,
                                                                 int                   ldu,
                                                                 const float*          V,
                                                                 int                   ldv,
                                                                 int*                  lwork,
                                                                 hipsolverGesvdjInfo_t params);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDgesvdj_bufferSize(hipsolverDnHandle_t   handle,
                                                                 hipsolverEigMode_t    jobz,
                                                                 int                   econ,
                                                                 int                   m,
                                                                 int                   n,
                                                                 const double*         A,
                                                                 int                   lda,
                                                                 const double*         S,
                                                                 const double*         U,
                                                                 int                   ldu,
                                                                 const double*         V,
                                                                 int                   ldv,
                                                                 int*                  lwork,
                                                                 hipsolverGesvdjInfo_t params);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCgesvdj_bufferSize(hipsolverDnHandle_t    handle,
                                                                 hipsolverEigMode_t     jobz,
                                                                 int                    econ,
                                                                 int                    m,
                                                                 int                    n,
                                                                 const hipFloatComplex* A,
                                                                 int                    lda,
                                                                 const float*           S,
                                                                 const hipFloatComplex* U,
                                                                 int                    ldu,
                                                                 const hipFloatComplex* V,
                                                                 int                    ldv,
                                                                 int*                   lwork,
                                                                 hipsolverGesvdjInfo_t  params);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZgesvdj_bufferSize(hipsolverDnHandle_t     handle,
                                                                 hipsolverEigMode_t      jobz,
                                                                 int                     econ,
                                                                 int                     m,
                                                                 int                     n,
                                                                 const hipDoubleComplex* A,
                                                                 int                     lda,
                                                                 const double*           S,
                                                                 const hipDoubleComplex* U,
                                                                 int                     ldu,
                                                                 const hipDoubleComplex* V,
                                                                 int                     ldv,
                                                                 int*                    lwork,
                                                                 hipsolverGesvdjInfo_t   params);
//! @}

/*! @{
    \brief Computes the singular value decomposition A = U*S*V^H of a general m-by-n
    matrix A using the one-sided Jacobi method.

    @param[in]
    handle          hipsolverDnHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the singular vectors are computed.
    @param[in]
    econ            int.
                    If econ is nonzero, only the first min(m,n) singular vectors are computed
                    (economy size); otherwise, U is m-by-m and V is n-by-n.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix A.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the m-by-n matrix A. On exit, the contents of A are destroyed.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[out]
    S               pointer to real type. Array on the GPU of dimension min(m,n).
                    The singular values of A in decreasing order.
    @param[out]
    U               pointer to type. Array on the GPU of dimension
                    ldu*m, or ldu*min(m,n) if econ is nonzero.
                    The left singular vectors stored as columns. Not referenced if
                    jobz = HIPSOLVER_EIG_MODE_NOVECTOR.
    @param[in]
    ldu             int. ldu >= m.
                    Specifies the leading dimension of U.
    @param[out]
    V               pointer to type. Array on the GPU of dimension
                    ldv*n, or ldv*min(m,n) if econ is nonzero.
                    The right singular vectors stored as columns (V, not V^H). Not
                    referenced if jobz = HIPSOLVER_EIG_MODE_NOVECTOR.
    @param[in]
    ldv             int. ldv >= n.
                    Specifies the leading dimension of V.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work in number of elements, as returned by
                    the matching _bufferSize function.
                    With the rocSOLVER backend, lwork is interpreted in bytes if the environment
                    variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    If devInfo = 1, the algorithm did not converge.
    @param[inout]
    params          hipsolverGesvdjInfo_t.
                    On entry, the tolerance and maximum number of sweeps, as set with
                    #hipsolverDnXgesvdjSetTolerance and #hipsolverDnXgesvdjSetMaxSweeps. On exit,
                    holds the residual and number of executed sweeps, which can be queried with
                    #hipsolverDnXgesvdjGetResidual and #hipsolverDnXgesvdjGetSweeps.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSgesvdj(hipsolverDnHandle_t   handle,
                                                      hipsolverEigMode_t    jobz,
                                                      int                   econ,
                                                      int                   m,
                                                      int                   n,
                                                      float*                A,
                                                      int                   lda,
                                                      float*                S,
                                                      float*                U,
                                                      int                   ldu,
                                                      float*                V,
                                                      int                   ldv,
                                                      float*                work,
                                                      int                   lwork,
                                                      int*                  devInfo,
                                                      hipsolverGesvdjInfo_t params);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDgesvdj(hipsolverDnHandle_t   handle,
                                                      hipsolverEigMode_t    jobz,
                                                      int                   econ,
                                                      int                   m,
                                                      int                   n,
                                                      double*               A,
                                                      int                   lda,
                                                      double*               S,
                                                      double*               U,
                                                      int                   ldu,
                                                      double*               V,
                                                      int                   ldv,
                                                      double*               work,
                                                      int                   lwork,
                                                      int*                  devInfo,
                                                      hipsolverGesvdjInfo_t params);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCgesvdj(hipsolverDnHandle_t   handle,
                                                      hipsolverEigMode_t    jobz,
                                                      int                   econ,
                                                      int                   m,
                                                      int                   n,
                                                      hipFloatComplex*      A,
                                                      int                   lda,
                                                      float*                S,
                                                      hipFloatComplex*      U,
                                                      int                   ldu,
                                                      hipFloatComplex*      V,
                                                      int                   ldv,
                                                      hipFloatComplex*      work,
                                                      int                   lwork,
                                                      int*                  devInfo,
                                                      hipsolverGesvdjInfo_t params);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZgesvdj(hipsolverDnHandle_t   handle,
                                                      hipsolverEigMode_t    jobz,
                                                      int                   econ,
                                                      int                   m,
                                                      int                   n,
                                                      hipDoubleComplex*     A,
                                                      int                   lda,
                                                      double*               S,
                                                      hipDoubleComplex*     U,
                                                      int                   ldu,
                                                      hipDoubleComplex*     V,
                                                      int                   ldv,
                                                      hipDoubleComplex*     work,
                                                      int                   lwork,
                                                      int*                  devInfo,
                                                      hipsolverGesvdjInfo_t params);
//! @}

// gesvdj_batched
/*! @{
    \brief Computes the size of the work array required by #hipsolverDnSgesvdjBatched,
    #hipsolverDnDgesvdjBatched, #hipsolverDnCgesvdjBatched, and #hipsolverDnZgesvdjBatched.

    @param[in]
    handle          hipsolverDnHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the singular vectors are computed.
    @param[in]
    m               int. m >= 0.
                    The number of rows of each matrix A_l.
    @param[in]
    n               int. n >= 0.
                    The number of columns of each matrix A_l.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n*batch_count.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of each A_l.
    @param[in]
    S               pointer to real type. Array on the GPU of dimension min(m,n)*batch_count.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    U               pointer to type. Array on the GPU of dimension ldu*m*batch_count.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    ldu             int. ldu >= m.
                    Specifies the leading dimension of each U_l.
    @param[in]
    V               pointer to type. Array on the GPU of dimension ldv*n*batch_count.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    ldv             int. ldv >= n.
                    Specifies the leading dimension of each V_l.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    @param[in]
    params          hipsolverGesvdjInfo_t.
                    Tolerance and maximum number of sweeps, as set with
                    #hipsolverDnXgesvdjSetTolerance and #hipsolverDnXgesvdjSetMaxSweeps.
    @param[in]
    batch_count     int. batch_count >= 0.
                    Number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t
    hipsolverDnSgesvdjBatched_bufferSize(hipsolverDnHandle_t   handle,
                                         hipsolverEigMode_t    jobz,
                                         int                   m,
                                         int                   n,
                                         const float*          A,
                                         int                   lda,
                                         const float*          S,
                                         const float*          U,
                                         int                   ldu,
                                         const float*          V,
                                         int                   ldv,
                                         int*                  lwork,
                                         hipsolverGesvdjInfo_t params,
                                         int                   batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t
    hipsolverDnDgesvdjBatched_bufferSize(hipsolverDnHandle_t   handle,
                                         hipsolverEigMode_t    jobz,
                                         int                   m,
                                         int                   n,
                                         const double*         A,
                                         int                   lda,
                                         const double*         S,
                                         const double*         U,
                                         int                   ldu,
                                         const double*         V,
                                         int                   ldv,
                                         int*                  lwork,
                                         hipsolverGesvdjInfo_t params,
                                         int                   batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t
    hipsolverDnCgesvdjBatched_bufferSize(hipsolverDnHandle_t    handle,
                                         hipsolverEigMode_t     jobz,
                                         int                    m,
                                         int                    n,
                                         const hipFloatComplex* A,
                                         int                    lda,
                                         const float*           S,
                                         const hipFloatComplex* U,
                                         int                    ldu,
                                         const hipFloatComplex* V,
                                         int                    ldv,
                                         int*                   lwork,
                                         hipsolverGesvdjInfo_t  params,
                                         int                    batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t
    hipsolverDnZgesvdjBatched_bufferSize(hipsolverDnHandle_t     handle,
                                         hipsolverEigMode_t      jobz,
                                         int                     m,
                                         int                     n,
                                         const hipDoubleComplex* A,
                                         int                     lda,
                                         const double*           S,
                                         const hipDoubleComplex* U,
                                         int                     ldu,
                                         const hipDoubleComplex* V,
                                         int                     ldv,
                                         int*                    lwork,
                                         hipsolverGesvdjInfo_t   params,
                                         int                     batch_count);
//! @}

/*! @{
    \brief Computes the singular value decompositions A_l = U_l*S_l*V_l^H of a batch of
    general m-by-n matrices A_l using the one-sided Jacobi method.

    \details
    The matrices A_l, U_l, and V_l and the vectors S_l are stored contiguously, with
    strides lda*n, ldu*m, ldv*n, and min(m,n), respectively.

    @param[in]
    handle          hipsolverDnHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the singular vectors are computed.
    @param[in]
    m               int. m >= 0.
                    The number of rows of each matrix A_l.
    @param[in]
    n               int. n >= 0.
                    The number of columns of each matrix A_l.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n*batch_count.
                    On entry, the m-by-n matrices A_l, stored contiguously with stride lda*n.
                    On exit, the contents of A are destroyed.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of each A_l.
    @param[out]
    S               pointer to real type. Array on the GPU of dimension min(m,n)*batch_count.
                    The singular values of each A_l in decreasing order, stored
                    contiguously with stride min(m,n).
    @param[out]
    U               pointer to type. Array on the GPU of dimension ldu*m*batch_count.
                    The m-by-m matrices U_l of left singular vectors, stored contiguously
                    with stride ldu*m. Not referenced if jobz = HIPSOLVER_EIG_MODE_NOVECTOR.
    @param[in]
    ldu             int. ldu >= m.
                    Specifies the leading dimension of each U_l.
    @param[out]
    V               pointer to type. Array on the GPU of dimension ldv*n*batch_count.
                    The n-by-n matrices V_l of right singular vectors (not transposed),
                    stored contiguously with stride ldv*n. Not referenced if
                    jobz = HIPSOLVER_EIG_MODE_NOVECTOR.
    @param[in]
    ldv             int. ldv >= n.
                    Specifies the leading dimension of each V_l.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work in number of elements, as returned by
                    the matching _bufferSize function.
                    With the rocSOLVER backend, lwork is interpreted in bytes if the environment
                    variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    @param[out]
    devInfo         pointer to an int. Array on the GPU of dimension batch_count.
                    If devInfo[l] = 0, successful exit for A_l.
                    If devInfo[l] = 1, the algorithm did not converge for A_l.
    @param[inout]
    params          hipsolverGesvdjInfo_t.
                    On entry, the tolerance and maximum number of sweeps, as set with
                    #hipsolverDnXgesvdjSetTolerance and #hipsolverDnXgesvdjSetMaxSweeps. The
                    residual and number of sweeps of a batched call cannot be queried.
    @param[in]
    batch_count     int. batch_count >= 0.
                    Number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSgesvdjBatched(hipsolverDnHandle_t   handle,
                                                             hipsolverEigMode_t    jobz,
                                                             int                   m,
                                                             int                   n,
                                                             float*                A,
                                                             int                   lda,
                                                             float*                S,
                                                             float*                U,
                                                             int                   ldu,
                                                             float*                V,
                                                             int                   ldv,
                                                             float*                work,
                                                             int                   lwork,
                                                             int*                  devInfo,
                                                             hipsolverGesvdjInfo_t params,
                                                             int                   batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDgesvdjBatched(hipsolverDnHandle_t   handle,
                                                             hipsolverEigMode_t    jobz,
                                                             int                   m,
                                                             int                   n,
                                                             double*               A,
                                                             int                   lda,
                                                             double*               S,
                                                             double*               U,
                                                             int                   ldu,
                                                             double*               V,
                                                             int                   ldv,
                                                             double*               work,
                                                             int                   lwork,
                                                             int*                  devInfo,
                                                             hipsolverGesvdjInfo_t params,
                                                             int                   batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCgesvdjBatched(hipsolverDnHandle_t   handle,
                                                             hipsolverEigMode_t    jobz,
                                                             int                   m,
                                                             int                   n,
                                                             hipFloatComplex*      A,
                                                             int                   lda,
                                                             float*                S,
                                                             hipFloatComplex*      U,
                                                             int                   ldu,
                                                             hipFloatComplex*      V,
                                                             int                   ldv,
                                                             hipFloatComplex*      work,
                                                             int                   lwork,
                                                             int*                  devInfo,
                                                             hipsolverGesvdjInfo_t params,
                                                             int                   batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZgesvdjBatched(hipsolverDnHandle_t   handle,
                                                             hipsolverEigMode_t    jobz,
                                                             int                   m,
                                                             int                   n,
                                                             hipDoubleComplex*     A,
                                                             int                   lda,
                                                             double*               S,
                                                             hipDoubleComplex*     U,
                                                             int                   ldu,
                                                             hipDoubleComplex*     V,
                                                             int                   ldv,
                                                             hipDoubleComplex*     work,
                                                             int                   lwork,
                                                             int*                  devInfo,
                                                             hipsolverGesvdjInfo_t params,
                                                             int                   batch_count);
//! @}

// gesvda_strided_batched
/*! @{
    \brief Computes the size of the work array required by #hipsolverDnSgesvdaStridedBatched,
    #hipsolverDnDgesvdaStridedBatched, #hipsolverDnCgesvdaStridedBatched, and
    #hipsolverDnZgesvdaStridedBatched.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the singular vectors are computed.
    @param[in]
    rank            int. 0 < rank <= min(m,n).
                    The number of largest singular values (and vectors) to compute.
    @param[in]
    m               int. m >= 0.
                    The number of rows of each matrix A_l.
    @param[in]
    n               int. n >= 0.
                    The number of columns of each matrix A_l.
    @param[in]
    A               pointer to type. Array on the GPU of dimension strideA*batch_count.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of each A_l.
    @param[in]
    strideA         long long int. strideA >= lda*n.
                    Stride from the start of one matrix A_l to the next one A_(l+1).
    @param[in]
    S               pointer to real type. Array on the GPU of dimension strideS*batch_count.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    strideS         long long int. strideS >= rank.
                    Stride from the start of one vector S_l to the next one S_(l+1).
    @param[in]
    U               pointer to type. Array on the GPU of dimension strideU*batch_count.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    ldu             int. ldu >= m.
                    Specifies the leading dimension of each U_l.
    @param[in]
    strideU         long long int. strideU >= ldu*rank.
                    Stride from the start of one matrix U_l to the next one U_(l+1).
    @param[in]
    V               pointer to type. Array on the GPU of dimension strideV*batch_count.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    ldv             int. ldv >= n.
                    Specifies the leading dimension of each V_l.
    @param[in]
    strideV         long long int. strideV >= ldv*rank.
                    Stride from the start of one matrix V_l to the next one V_(l+1).
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    @param[in]
    batch_count     int. batch_count >= 0.
                    Number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t
    hipsolverDnSgesvdaStridedBatched_bufferSize(hipsolverHandle_t  handle,
                                                hipsolverEigMode_t jobz,
                                                int                rank,
                                                int                m,
                                                int                n,
                                                const float*       A,
                                                int                lda,
                                                long long int      strideA,
                                                const float*       S,
                                                long long int      strideS,
                                                const float*       U,
                                                int                ldu,
                                                long long int      strideU,
                                                const float*       V,
                                                int                ldv,
                                                long long int      strideV,
                                                int*               lwork,
                                                int                batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t
    hipsolverDnDgesvdaStridedBatched_bufferSize(hipsolverHandle_t  handle,
                                                hipsolverEigMode_t jobz,
                                                int                rank,
                                                int                m,
                                                int                n,
                                                const double*      A,
                                                int                lda,
                                                long long int      strideA,
                                                const double*      S,
                                                long long int      strideS,
                                                const double*      U,
                                                int                ldu,
                                                long long int      strideU,
                                                const double*      V,
                                                int                ldv,
                                                long long int      strideV,
                                                int*               lwork,
                                                int                batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t
    hipsolverDnCgesvdaStridedBatched_bufferSize(hipsolverHandle_t      handle,
                                                hipsolverEigMode_t     jobz,
                                                int                    rank,
                                                int                    m,
                                                int                    n,
                                                const hipFloatComplex* A,
                                                int                    lda,
                                                long long int          strideA,
                                                const float*           S,
                                                long long int          strideS,
                                                const hipFloatComplex* U,
                                                int                    ldu,
                                                long long int          strideU,
                                                const hipFloatComplex* V,
                                                int                    ldv,
                                                long long int          strideV,
                                                int*                   lwork,
                                                int                    batch_count);
HIPSOLVER_EXPORT hipsolverStatus_t
    hipsolverDnZgesvdaStridedBatched_bufferSize(hipsolverHandle_t       handle,
                                                hipsolverEigMode_t      jobz,
                                                int                     rank,
                                                int                     m,
                                                int                     n,
                                                const hipDoubleComplex* A,
                                                int                     lda,
                                                long long int           strideA,
                                                const double*           S,
                                                long long int           strideS,
                                                const hipDoubleComplex* U,
                                                int                     ldu,
                                                long long int           strideU,
                                                const hipDoubleComplex* V,
                                                int                     ldv,
                                                long long int           strideV,
                                                int*                    lwork,
                                                int                     batch_count);
//! @}

/*! @{
    \brief Computes the rank largest singular values and, optionally, the corresponding
    singular vectors of a batch of general m-by-n matrices A_l.

    \details
    The rocSOLVER backend computes the partial SVD with rocsolver_gesvdx (index range 1
    through rank).

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the singular vectors are computed.
    @param[in]
    rank            int. 0 < rank <= min(m,n).
                    The number of largest singular values (and vectors) to compute.
    @param[in]
    m               int. m >= 0.
                    The number of rows of each matrix A_l.
    @param[in]
    n               int. n >= 0.
                    The number of columns of each matrix A_l.
    @param[in]
    A               pointer to type. Array on the GPU of dimension strideA*batch_count.
                    The m-by-n matrices A_l. Although A is declared const, the rocSOLVER
                    backend overwrites (destroys) the contents of A.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of each A_l.
    @param[in]
    strideA         long long int. strideA >= lda*n.
                    Stride from the start of one matrix A_l to the next one A_(l+1).
    @param[out]
    S               pointer to real type. Array on the GPU of dimension strideS*batch_count.
                    The rank largest singular values of each A_l in decreasing order.
    @param[in]
    strideS         long long int. strideS >= rank.
                    Stride from the start of one vector S_l to the next one S_(l+1).
    @param[out]
    U               pointer to type. Array on the GPU of dimension strideU*batch_count.
                    The m-by-rank matrices U_l of left singular vectors.
                    Not referenced if jobz = HIPSOLVER_EIG_MODE_NOVECTOR.
    @param[in]
    ldu             int. ldu >= m.
                    Specifies the leading dimension of each U_l.
    @param[in]
    strideU         long long int. strideU >= ldu*rank.
                    Stride from the start of one matrix U_l to the next one U_(l+1).
    @param[out]
    V               pointer to type. Array on the GPU of dimension strideV*batch_count.
                    The n-by-rank matrices V_l of right singular vectors (not transposed).
                    Not referenced if jobz = HIPSOLVER_EIG_MODE_NOVECTOR.
    @param[in]
    ldv             int. ldv >= n.
                    Specifies the leading dimension of each V_l.
    @param[in]
    strideV         long long int. strideV >= ldv*rank.
                    Stride from the start of one matrix V_l to the next one V_(l+1).
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work in number of elements, as returned by
                    the matching _bufferSize function.
                    With the rocSOLVER backend, lwork is interpreted in bytes if the environment
                    variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    @param[out]
    devInfo         pointer to an int. Array on the GPU of dimension batch_count.
                    If devInfo[l] = 0, successful exit for A_l.
                    If devInfo[l] = i > 0, the rocSOLVER backend failed to converge for i
                    singular vectors of A_l.
    @param[out]
    hRnrmF          pointer to double. Array on the host of dimension batch_count.
                    The Frobenius norm of the residual of each A_l (cuSOLVER backend).
                    Not referenced by the rocSOLVER backend.
    @param[in]
    batch_count     int. batch_count >= 0.
                    Number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSgesvdaStridedBatched(hipsolverHandle_t  handle,
                                                                    hipsolverEigMode_t jobz,
                                                                    int                rank,
                                                                    int                m,
                                                                    int                n,
                                                                    const float*       A,
                                                                    int                lda,
                                                                    long long int      strideA,
                                                                    float*             S,
                                                                    long long int      strideS,
                                                                    float*             U,
                                                                    int                ldu,
                                                                    long long int      strideU,
                                                                    float*             V,
                                                                    int                ldv,
                                                                    long long int      strideV,
                                                                    float*             work,
                                                                    int                lwork,
                                                                    int*               devInfo,
                                                                    double*            hRnrmF,
                                                                    int                batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDgesvdaStridedBatched(hipsolverHandle_t  handle,
                                                                    hipsolverEigMode_t jobz,
                                                                    int                rank,
                                                                    int                m,
                                                                    int                n,
                                                                    const double*      A,
                                                                    int                lda,
                                                                    long long int      strideA,
                                                                    double*            S,
                                                                    long long int      strideS,
                                                                    double*            U,
                                                                    int                ldu,
                                                                    long long int      strideU,
                                                                    double*            V,
                                                                    int                ldv,
                                                                    long long int      strideV,
                                                                    double*            work,
                                                                    int                lwork,
                                                                    int*               devInfo,
                                                                    double*            hRnrmF,
                                                                    int                batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCgesvdaStridedBatched(hipsolverHandle_t      handle,
                                                                    hipsolverEigMode_t     jobz,
                                                                    int                    rank,
                                                                    int                    m,
                                                                    int                    n,
                                                                    const hipFloatComplex* A,
                                                                    int                    lda,
                                                                    long long int          strideA,
                                                                    float*                 S,
                                                                    long long int          strideS,
                                                                    hipFloatComplex*       U,
                                                                    int                    ldu,
                                                                    long long int          strideU,
                                                                    hipFloatComplex*       V,
                                                                    int                    ldv,
                                                                    long long int          strideV,
                                                                    hipFloatComplex*       work,
                                                                    int                    lwork,
                                                                    int*                   devInfo,
                                                                    double*                hRnrmF,
                                                                    int batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZgesvdaStridedBatched(hipsolverHandle_t       handle,
                                                                    hipsolverEigMode_t      jobz,
                                                                    int                     rank,
                                                                    int                     m,
                                                                    int                     n,
                                                                    const hipDoubleComplex* A,
                                                                    int                     lda,
                                                                    long long int           strideA,
                                                                    double*                 S,
                                                                    long long int           strideS,
                                                                    hipDoubleComplex*       U,
                                                                    int                     ldu,
                                                                    long long int           strideU,
                                                                    hipDoubleComplex*       V,
                                                                    int                     ldv,
                                                                    long long int           strideV,
                                                                    hipDoubleComplex*       work,
                                                                    int                     lwork,
                                                                    int*                    devInfo,
                                                                    double*                 hRnrmF,
                                                                    int batch_count);
//! @}

// getrf
/*! @{
    \brief Computes the size of the work array required by #hipsolverDnSgetrf, #hipsolverDnDgetrf,
    #hipsolverDnCgetrf, and #hipsolverDnZgetrf.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix A.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine.
                    With the rocSOLVER backend the size is in bytes; with the cuSOLVER backend it
                    is in number of elements. Allocating lwork elements is sufficient for both.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSgetrf_bufferSize(
    hipsolverHandle_t handle, int m, int n, float* A, int lda, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDgetrf_bufferSize(
    hipsolverHandle_t handle, int m, int n, double* A, int lda, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCgetrf_bufferSize(
    hipsolverHandle_t handle, int m, int n, hipFloatComplex* A, int lda, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZgetrf_bufferSize(
    hipsolverHandle_t handle, int m, int n, hipDoubleComplex* A, int lda, int* lwork);
//! @}

/*! @{
    \brief Computes the LU factorization of a general m-by-n matrix A using partial
    pivoting with row interchanges.

    \details
    This function has no lwork argument. The rocSOLVER backend calls
    the matching _bufferSize function internally to obtain the size of work.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix A.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the m-by-n matrix A to be factored.
                    On exit, the factors L and U from the factorization. The unit diagonal
                    elements of L are not stored.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork, as
                    returned by the matching _bufferSize function.
                    If work is null, or the required size is 0, the rocSOLVER backend uses the
                    device workspace managed by the handle instead.
    @param[out]
    devIpiv         pointer to an int. Array on the GPU of dimension min(m,n).
                    The vector of pivot indices. Row i of A was interchanged with row
                    devIpiv[i]. If devIpiv is null, the rocSOLVER backend computes the
                    factorization without pivoting.
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    If devInfo = i > 0, U is singular. U[i,i] is the first zero pivot.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSgetrf(hipsolverHandle_t handle,
                                                     int               m,
                                                     int               n,
                                                     float*            A,
                                                     int               lda,
                                                     float*            work,
                                                     int*              devIpiv,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDgetrf(hipsolverHandle_t handle,
                                                     int               m,
                                                     int               n,
                                                     double*           A,
                                                     int               lda,
                                                     double*           work,
                                                     int*              devIpiv,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCgetrf(hipsolverHandle_t handle,
                                                     int               m,
                                                     int               n,
                                                     hipFloatComplex*  A,
                                                     int               lda,
                                                     hipFloatComplex*  work,
                                                     int*              devIpiv,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZgetrf(hipsolverHandle_t handle,
                                                     int               m,
                                                     int               n,
                                                     hipDoubleComplex* A,
                                                     int               lda,
                                                     hipDoubleComplex* work,
                                                     int*              devIpiv,
                                                     int*              devInfo);
//! @}

// getrs
/*! @{
    \brief Solves a system of n linear equations A*X = B, A^T*X = B, or A^H*X = B with a
    general n-by-n matrix A, using its LU factorization computed by getrf.

    \details
    This function has no work arguments. The rocSOLVER backend uses the device
    workspace managed by the handle, which may cause device memory reallocations.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    trans           hipblasOperation_t.
                    Specifies the form of the system of equations.
    @param[in]
    n               int. n >= 0.
                    The order of the system, that is, the number of rows and columns of A.
    @param[in]
    nrhs            int. nrhs >= 0.
                    The number of right-hand sides, that is, the number of columns of B.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The factors L and U of the LU factorization of A, as returned by
                    getrf.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    devIpiv         pointer to an int. Array on the GPU of dimension n.
                    The pivot indices returned by getrf. If devIpiv is null, the
                    rocSOLVER backend solves the system without pivoting.
    @param[inout]
    B               pointer to type. Array on the GPU of dimension ldb*nrhs.
                    On entry, the right-hand side matrix B. On exit, the solution matrix X.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    The rocSOLVER backend always sets devInfo to 0.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSgetrs(hipsolverHandle_t  handle,
                                                     hipblasOperation_t trans,
                                                     int                n,
                                                     int                nrhs,
                                                     const float*       A,
                                                     int                lda,
                                                     const int*         devIpiv,
                                                     float*             B,
                                                     int                ldb,
                                                     int*               devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDgetrs(hipsolverHandle_t  handle,
                                                     hipblasOperation_t trans,
                                                     int                n,
                                                     int                nrhs,
                                                     const double*      A,
                                                     int                lda,
                                                     const int*         devIpiv,
                                                     double*            B,
                                                     int                ldb,
                                                     int*               devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCgetrs(hipsolverHandle_t      handle,
                                                     hipblasOperation_t     trans,
                                                     int                    n,
                                                     int                    nrhs,
                                                     const hipFloatComplex* A,
                                                     int                    lda,
                                                     const int*             devIpiv,
                                                     hipFloatComplex*       B,
                                                     int                    ldb,
                                                     int*                   devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZgetrs(hipsolverHandle_t       handle,
                                                     hipblasOperation_t      trans,
                                                     int                     n,
                                                     int                     nrhs,
                                                     const hipDoubleComplex* A,
                                                     int                     lda,
                                                     const int*              devIpiv,
                                                     hipDoubleComplex*       B,
                                                     int                     ldb,
                                                     int*                    devInfo);
//! @}

// potrf
/*! @{
    \brief Computes the size of the work array required by #hipsolverDnSpotrf, #hipsolverDnDpotrf,
    #hipsolverDnCpotrf, and #hipsolverDnZpotrf.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower part of A is stored.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine.
                    With the rocSOLVER backend the size is in bytes; with the cuSOLVER backend it
                    is in number of elements. Allocating lwork elements is sufficient for both.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSpotrf_bufferSize(
    hipsolverHandle_t handle, hipblasFillMode_t uplo, int n, float* A, int lda, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDpotrf_bufferSize(
    hipsolverHandle_t handle, hipblasFillMode_t uplo, int n, double* A, int lda, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCpotrf_bufferSize(hipsolverHandle_t handle,
                                                                hipblasFillMode_t uplo,
                                                                int               n,
                                                                hipFloatComplex*  A,
                                                                int               lda,
                                                                int*              lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZpotrf_bufferSize(hipsolverHandle_t handle,
                                                                hipblasFillMode_t uplo,
                                                                int               n,
                                                                hipDoubleComplex* A,
                                                                int               lda,
                                                                int*              lwork);
//! @}

/*! @{
    \brief Computes the Cholesky factorization of a real symmetric (complex Hermitian)
    positive definite matrix A.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the factorization is upper or lower triangular.
                    If uplo indicates lower (or upper), then the upper (or lower) part of A is not
                    used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the matrix A to be factored. On exit, the lower or upper triangular
                    factor.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work, as returned by the matching _bufferSize function.
                    The rocSOLVER backend interprets lwork as a number of bytes, the cuSOLVER
                    backend as a number of elements.
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful factorization of the matrix A.
                    If devInfo = i > 0, the leading minor of order i of A is not positive definite.
                    The factorization stopped at this point.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSpotrf(hipsolverHandle_t handle,
                                                     hipblasFillMode_t uplo,
                                                     int               n,
                                                     float*            A,
                                                     int               lda,
                                                     float*            work,
                                                     int               lwork,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDpotrf(hipsolverHandle_t handle,
                                                     hipblasFillMode_t uplo,
                                                     int               n,
                                                     double*           A,
                                                     int               lda,
                                                     double*           work,
                                                     int               lwork,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCpotrf(hipsolverHandle_t handle,
                                                     hipblasFillMode_t uplo,
                                                     int               n,
                                                     hipFloatComplex*  A,
                                                     int               lda,
                                                     hipFloatComplex*  work,
                                                     int               lwork,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZpotrf(hipsolverHandle_t handle,
                                                     hipblasFillMode_t uplo,
                                                     int               n,
                                                     hipDoubleComplex* A,
                                                     int               lda,
                                                     hipDoubleComplex* work,
                                                     int               lwork,
                                                     int*              devInfo);
//! @}

// potrf_batched
/*! @{
    \brief Computes the Cholesky factorization of a batch of real symmetric (complex
    Hermitian) positive definite matrices A_l.

    \details
    This function has no work arguments. The rocSOLVER backend uses the device
    workspace managed by the handle, which may cause device memory reallocations.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the factorization is upper or lower triangular.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of each matrix A_l.
    @param[inout]
    A               array of pointers to type. Each pointer points to an array on the GPU of
                    dimension lda*n. The array of pointers itself must also be on the GPU.
                    On entry, the matrices A_l to be factored. On exit, the lower or upper
                    triangular factors.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of each A_l.
    @param[out]
    devInfo         pointer to an int. Array on the GPU of dimension batch_count.
                    If devInfo[l] = 0, successful factorization of A_l.
                    If devInfo[l] = i > 0, the leading minor of order i of A_l is not positive
                    definite. The l-th factorization stopped at this point.
    @param[in]
    batch_count     int. batch_count >= 0.
                    Number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSpotrfBatched(hipsolverHandle_t handle,
                                                            hipblasFillMode_t uplo,
                                                            int               n,
                                                            float*            A[],
                                                            int               lda,
                                                            int*              devInfo,
                                                            int               batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDpotrfBatched(hipsolverHandle_t handle,
                                                            hipblasFillMode_t uplo,
                                                            int               n,
                                                            double*           A[],
                                                            int               lda,
                                                            int*              devInfo,
                                                            int               batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCpotrfBatched(hipsolverHandle_t handle,
                                                            hipblasFillMode_t uplo,
                                                            int               n,
                                                            hipFloatComplex*  A[],
                                                            int               lda,
                                                            int*              devInfo,
                                                            int               batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZpotrfBatched(hipsolverHandle_t handle,
                                                            hipblasFillMode_t uplo,
                                                            int               n,
                                                            hipDoubleComplex* A[],
                                                            int               lda,
                                                            int*              devInfo,
                                                            int               batch_count);
//! @}

// potri
/*! @{
    \brief Computes the size of the work array required by #hipsolverDnSpotri, #hipsolverDnDpotri,
    #hipsolverDnCpotri, and #hipsolverDnZpotri.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower part of A is stored.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine.
                    With the rocSOLVER backend the size is in bytes; with the cuSOLVER backend it
                    is in number of elements. Allocating lwork elements is sufficient for both.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSpotri_bufferSize(
    hipsolverHandle_t handle, hipblasFillMode_t uplo, int n, float* A, int lda, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDpotri_bufferSize(
    hipsolverHandle_t handle, hipblasFillMode_t uplo, int n, double* A, int lda, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCpotri_bufferSize(hipsolverHandle_t handle,
                                                                hipblasFillMode_t uplo,
                                                                int               n,
                                                                hipFloatComplex*  A,
                                                                int               lda,
                                                                int*              lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZpotri_bufferSize(hipsolverHandle_t handle,
                                                                hipblasFillMode_t uplo,
                                                                int               n,
                                                                hipDoubleComplex* A,
                                                                int               lda,
                                                                int*              lwork);
//! @}

/*! @{
    \brief Computes the inverse of a real symmetric (complex Hermitian) positive definite
    matrix A using its Cholesky factorization computed by potrf.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the factor stored in A is upper or lower triangular.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the triangular factor of A as returned by potrf.
                    On exit, the upper or lower triangular part of the inverse of A.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work, as returned by the matching _bufferSize function.
                    The rocSOLVER backend interprets lwork as a number of bytes, the cuSOLVER
                    backend as a number of elements.
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    If devInfo = i > 0, A is singular. L[i,i] or U[i,i] is zero.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSpotri(hipsolverHandle_t handle,
                                                     hipblasFillMode_t uplo,
                                                     int               n,
                                                     float*            A,
                                                     int               lda,
                                                     float*            work,
                                                     int               lwork,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDpotri(hipsolverHandle_t handle,
                                                     hipblasFillMode_t uplo,
                                                     int               n,
                                                     double*           A,
                                                     int               lda,
                                                     double*           work,
                                                     int               lwork,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCpotri(hipsolverHandle_t handle,
                                                     hipblasFillMode_t uplo,
                                                     int               n,
                                                     hipFloatComplex*  A,
                                                     int               lda,
                                                     hipFloatComplex*  work,
                                                     int               lwork,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZpotri(hipsolverHandle_t handle,
                                                     hipblasFillMode_t uplo,
                                                     int               n,
                                                     hipDoubleComplex* A,
                                                     int               lda,
                                                     hipDoubleComplex* work,
                                                     int               lwork,
                                                     int*              devInfo);
//! @}

// potrs
/*! @{
    \brief Solves a system of n linear equations A*X = B with a real symmetric (complex
    Hermitian) positive definite matrix A, using its Cholesky factorization
    computed by potrf.

    \details
    This function has no work arguments. The rocSOLVER backend uses the device
    workspace managed by the handle, which may cause device memory reallocations.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the factor stored in A is upper or lower triangular.
    @param[in]
    n               int. n >= 0.
                    The order of the system, that is, the number of rows and columns of A.
    @param[in]
    nrhs            int. nrhs >= 0.
                    The number of right-hand sides, that is, the number of columns of B.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The triangular factor of A as returned by potrf.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[inout]
    B               pointer to type. Array on the GPU of dimension ldb*nrhs.
                    On entry, the right-hand side matrix B. On exit, the solution matrix X.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    The rocSOLVER backend always sets devInfo to 0.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSpotrs(hipsolverHandle_t handle,
                                                     hipblasFillMode_t uplo,
                                                     int               n,
                                                     int               nrhs,
                                                     const float*      A,
                                                     int               lda,
                                                     float*            B,
                                                     int               ldb,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDpotrs(hipsolverHandle_t handle,
                                                     hipblasFillMode_t uplo,
                                                     int               n,
                                                     int               nrhs,
                                                     const double*     A,
                                                     int               lda,
                                                     double*           B,
                                                     int               ldb,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCpotrs(hipsolverHandle_t      handle,
                                                     hipblasFillMode_t      uplo,
                                                     int                    n,
                                                     int                    nrhs,
                                                     const hipFloatComplex* A,
                                                     int                    lda,
                                                     hipFloatComplex*       B,
                                                     int                    ldb,
                                                     int*                   devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZpotrs(hipsolverHandle_t       handle,
                                                     hipblasFillMode_t       uplo,
                                                     int                     n,
                                                     int                     nrhs,
                                                     const hipDoubleComplex* A,
                                                     int                     lda,
                                                     hipDoubleComplex*       B,
                                                     int                     ldb,
                                                     int*                    devInfo);
//! @}

// potrs_batched
/*! @{
    \brief Solves a batch of systems of n linear equations A_l*X_l = B_l with real
    symmetric (complex Hermitian) positive definite matrices A_l, using their
    Cholesky factorizations computed by potrfBatched.

    \details
    This function has no work arguments. The rocSOLVER backend uses the device
    workspace managed by the handle, which may cause device memory reallocations.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the factors stored in A_l are upper or lower triangular.
    @param[in]
    n               int. n >= 0.
                    The order of the systems, that is, the number of rows and columns of A_l.
    @param[in]
    nrhs            int. nrhs >= 0.
                    The number of right-hand sides, that is, the number of columns of B_l.
    @param[in]
    A               array of pointers to type. Each pointer points to an array on the GPU of
                    dimension lda*n. The array of pointers itself must also be on the GPU.
                    The triangular factors of A_l as returned by potrfBatched.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of each A_l.
    @param[inout]
    B               array of pointers to type. Each pointer points to an array on the GPU of
                    dimension ldb*nrhs. The array of pointers itself must also be on the GPU.
                    On entry, the right-hand side matrices B_l. On exit, the solution matrices X_l.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of each B_l.
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit. The rocSOLVER backend sets
                    batch_count consecutive entries to 0, so devInfo must point to an array of
                    at least batch_count ints on the GPU.
    @param[in]
    batch_count     int. batch_count >= 0.
                    Number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSpotrsBatched(hipsolverHandle_t handle,
                                                            hipblasFillMode_t uplo,
                                                            int               n,
                                                            int               nrhs,
                                                            float*            A[],
                                                            int               lda,
                                                            float*            B[],
                                                            int               ldb,
                                                            int*              devInfo,
                                                            int               batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDpotrsBatched(hipsolverHandle_t handle,
                                                            hipblasFillMode_t uplo,
                                                            int               n,
                                                            int               nrhs,
                                                            double*           A[],
                                                            int               lda,
                                                            double*           B[],
                                                            int               ldb,
                                                            int*              devInfo,
                                                            int               batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCpotrsBatched(hipsolverHandle_t handle,
                                                            hipblasFillMode_t uplo,
                                                            int               n,
                                                            int               nrhs,
                                                            hipFloatComplex*  A[],
                                                            int               lda,
                                                            hipFloatComplex*  B[],
                                                            int               ldb,
                                                            int*              devInfo,
                                                            int               batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZpotrsBatched(hipsolverHandle_t handle,
                                                            hipblasFillMode_t uplo,
                                                            int               n,
                                                            int               nrhs,
                                                            hipDoubleComplex* A[],
                                                            int               lda,
                                                            hipDoubleComplex* B[],
                                                            int               ldb,
                                                            int*              devInfo,
                                                            int               batch_count);
//! @}

// syevd/heevd
/*! @{
    \brief Computes the size of the work array required by #hipsolverDnSsyevd and
    #hipsolverDnDsyevd.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower part of the symmetric matrix A
                    is stored. The other part is not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    W               pointer to type. Array on the GPU of dimension n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSsyevd_bufferSize(hipsolverHandle_t  handle,
                                                                hipsolverEigMode_t jobz,
                                                                hipblasFillMode_t  uplo,
                                                                int                n,
                                                                const float*       A,
                                                                int                lda,
                                                                const float*       W,
                                                                int*               lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDsyevd_bufferSize(hipsolverHandle_t  handle,
                                                                hipsolverEigMode_t jobz,
                                                                hipblasFillMode_t  uplo,
                                                                int                n,
                                                                const double*      A,
                                                                int                lda,
                                                                const double*      W,
                                                                int*               lwork);
//! @}

/*! @{
    \brief Computes the size of the work array required by #hipsolverDnCheevd and
    #hipsolverDnZheevd.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower part of the Hermitian matrix A
                    is stored. The other part is not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    W               pointer to real type. Array on the GPU of dimension n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCheevd_bufferSize(hipsolverHandle_t      handle,
                                                                hipsolverEigMode_t     jobz,
                                                                hipblasFillMode_t      uplo,
                                                                int                    n,
                                                                const hipFloatComplex* A,
                                                                int                    lda,
                                                                const float*           W,
                                                                int*                   lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZheevd_bufferSize(hipsolverHandle_t       handle,
                                                                hipsolverEigMode_t      jobz,
                                                                hipblasFillMode_t       uplo,
                                                                int                     n,
                                                                const hipDoubleComplex* A,
                                                                int                     lda,
                                                                const double*           W,
                                                                int*                    lwork);
//! @}

/*! @{
    \brief Computes the eigenvalues and, optionally, the eigenvectors of a real symmetric
    n-by-n matrix A using a divide-and-conquer method.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower part of the symmetric matrix A
                    is stored. The other part is not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the matrix A. On exit, the orthonormal eigenvectors of A if
                    jobz = HIPSOLVER_EIG_MODE_VECTOR and the algorithm converged; otherwise, the
                    contents of A are destroyed.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[out]
    W               pointer to type. Array on the GPU of dimension n.
                    The eigenvalues in ascending order.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    If devInfo = i > 0, the algorithm did not converge.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSsyevd(hipsolverHandle_t  handle,
                                                     hipsolverEigMode_t jobz,
                                                     hipblasFillMode_t  uplo,
                                                     int                n,
                                                     float*             A,
                                                     int                lda,
                                                     float*             W,
                                                     float*             work,
                                                     int                lwork,
                                                     int*               devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDsyevd(hipsolverHandle_t  handle,
                                                     hipsolverEigMode_t jobz,
                                                     hipblasFillMode_t  uplo,
                                                     int                n,
                                                     double*            A,
                                                     int                lda,
                                                     double*            W,
                                                     double*            work,
                                                     int                lwork,
                                                     int*               devInfo);
//! @}

/*! @{
    \brief Computes the eigenvalues and, optionally, the eigenvectors of a complex Hermitian
    n-by-n matrix A using a divide-and-conquer method.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower part of the Hermitian matrix A
                    is stored. The other part is not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the matrix A. On exit, the orthonormal eigenvectors of A if
                    jobz = HIPSOLVER_EIG_MODE_VECTOR and the algorithm converged; otherwise, the
                    contents of A are destroyed.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[out]
    W               pointer to real type. Array on the GPU of dimension n.
                    The eigenvalues in ascending order.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    If devInfo = i > 0, the algorithm did not converge.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCheevd(hipsolverHandle_t  handle,
                                                     hipsolverEigMode_t jobz,
                                                     hipblasFillMode_t  uplo,
                                                     int                n,
                                                     hipFloatComplex*   A,
                                                     int                lda,
                                                     float*             W,
                                                     hipFloatComplex*   work,
                                                     int                lwork,
                                                     int*               devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZheevd(hipsolverHandle_t  handle,
                                                     hipsolverEigMode_t jobz,
                                                     hipblasFillMode_t  uplo,
                                                     int                n,
                                                     hipDoubleComplex*  A,
                                                     int                lda,
                                                     double*            W,
                                                     hipDoubleComplex*  work,
                                                     int                lwork,
                                                     int*               devInfo);
//! @}

// syevdx/heevdx
/*! @{
    \brief Computes the size of the work array required by #hipsolverDnSsyevdx and
    #hipsolverDnDsyevdx.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    range           hipsolverEigRange_t.
                    Specifies the eigenvalues to compute: HIPSOLVER_EIG_RANGE_ALL for all of
                    them, HIPSOLVER_EIG_RANGE_V for those in the half-open interval (vl, vu], or
                    HIPSOLVER_EIG_RANGE_I for the il-th through iu-th eigenvalues.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower part of the symmetric matrix A
                    is stored. The other part is not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    vl              type. vl < vu.
                    The lower bound of the search interval (vl, vu]. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_V.
    @param[in]
    vu              type. vl < vu.
                    The upper bound of the search interval (vl, vu]. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_V.
    @param[in]
    il              int. il = 1 if n = 0, and 1 <= il <= iu otherwise.
                    The index of the smallest eigenvalue to be computed. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_I.
    @param[in]
    iu              int. iu = 0 if n = 0, and il <= iu <= n otherwise.
                    The index of the largest eigenvalue to be computed. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_I.
    @param[out]
    nev             pointer to an int on the host.
                    The argument that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    W               pointer to type. Array on the GPU of dimension n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSsyevdx_bufferSize(hipsolverHandle_t   handle,
                                                                 hipsolverEigMode_t  jobz,
                                                                 hipsolverEigRange_t range,
                                                                 hipblasFillMode_t   uplo,
                                                                 int                 n,
                                                                 const float*        A,
                                                                 int                 lda,
                                                                 float               vl,
                                                                 float               vu,
                                                                 int                 il,
                                                                 int                 iu,
                                                                 int*                nev,
                                                                 const float*        W,
                                                                 int*                lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDsyevdx_bufferSize(hipsolverHandle_t   handle,
                                                                 hipsolverEigMode_t  jobz,
                                                                 hipsolverEigRange_t range,
                                                                 hipblasFillMode_t   uplo,
                                                                 int                 n,
                                                                 const double*       A,
                                                                 int                 lda,
                                                                 double              vl,
                                                                 double              vu,
                                                                 int                 il,
                                                                 int                 iu,
                                                                 int*                nev,
                                                                 const double*       W,
                                                                 int*                lwork);
//! @}

/*! @{
    \brief Computes the size of the work array required by #hipsolverDnCheevdx and
    #hipsolverDnZheevdx.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    range           hipsolverEigRange_t.
                    Specifies the eigenvalues to compute: HIPSOLVER_EIG_RANGE_ALL for all of
                    them, HIPSOLVER_EIG_RANGE_V for those in the half-open interval (vl, vu], or
                    HIPSOLVER_EIG_RANGE_I for the il-th through iu-th eigenvalues.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower part of the Hermitian matrix A
                    is stored. The other part is not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    vl              real type. vl < vu.
                    The lower bound of the search interval (vl, vu]. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_V.
    @param[in]
    vu              real type. vl < vu.
                    The upper bound of the search interval (vl, vu]. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_V.
    @param[in]
    il              int. il = 1 if n = 0, and 1 <= il <= iu otherwise.
                    The index of the smallest eigenvalue to be computed. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_I.
    @param[in]
    iu              int. iu = 0 if n = 0, and il <= iu <= n otherwise.
                    The index of the largest eigenvalue to be computed. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_I.
    @param[out]
    nev             pointer to an int on the host.
                    The argument that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    W               pointer to real type. Array on the GPU of dimension n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCheevdx_bufferSize(hipsolverHandle_t      handle,
                                                                 hipsolverEigMode_t     jobz,
                                                                 hipsolverEigRange_t    range,
                                                                 hipblasFillMode_t      uplo,
                                                                 int                    n,
                                                                 const hipFloatComplex* A,
                                                                 int                    lda,
                                                                 float                  vl,
                                                                 float                  vu,
                                                                 int                    il,
                                                                 int                    iu,
                                                                 int*                   nev,
                                                                 const float*           W,
                                                                 int*                   lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZheevdx_bufferSize(hipsolverHandle_t       handle,
                                                                 hipsolverEigMode_t      jobz,
                                                                 hipsolverEigRange_t     range,
                                                                 hipblasFillMode_t       uplo,
                                                                 int                     n,
                                                                 const hipDoubleComplex* A,
                                                                 int                     lda,
                                                                 double                  vl,
                                                                 double                  vu,
                                                                 int                     il,
                                                                 int                     iu,
                                                                 int*                    nev,
                                                                 const double*           W,
                                                                 int*                    lwork);
//! @}

/*! @{
    \brief Computes a set of the eigenvalues and, optionally, the corresponding
    eigenvectors of a real symmetric n-by-n matrix A.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    range           hipsolverEigRange_t.
                    Specifies the eigenvalues to compute: HIPSOLVER_EIG_RANGE_ALL for all of
                    them, HIPSOLVER_EIG_RANGE_V for those in the half-open interval (vl, vu], or
                    HIPSOLVER_EIG_RANGE_I for the il-th through iu-th eigenvalues.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower part of the symmetric matrix A
                    is stored. The other part is not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the matrix A. On exit, if jobz = HIPSOLVER_EIG_MODE_VECTOR,
                    the first nev columns contain the orthonormal eigenvectors corresponding
                    to the computed eigenvalues; otherwise, the contents of A are destroyed.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    vl              type. vl < vu.
                    The lower bound of the search interval (vl, vu]. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_V.
    @param[in]
    vu              type. vl < vu.
                    The upper bound of the search interval (vl, vu]. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_V.
    @param[in]
    il              int. il = 1 if n = 0, and 1 <= il <= iu otherwise.
                    The index of the smallest eigenvalue to be computed. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_I.
    @param[in]
    iu              int. iu = 0 if n = 0, and il <= iu <= n otherwise.
                    The index of the largest eigenvalue to be computed. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_I.
    @param[out]
    nev             pointer to an int on the host.
                    Returns the number of eigenvalues found, that is, the number of valid
                    elements of W and of computed eigenvectors.
    @param[out]
    W               pointer to type. Array on the GPU of dimension n.
                    The first nev elements contain the computed eigenvalues in ascending order.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work in number of elements, as returned by
                    the matching _bufferSize function.
                    With the rocSOLVER backend, lwork is interpreted in bytes if the environment
                    variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    If devInfo = i > 0, the algorithm did not converge; i eigenvectors did not
                    converge.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSsyevdx(hipsolverHandle_t   handle,
                                                      hipsolverEigMode_t  jobz,
                                                      hipsolverEigRange_t range,
                                                      hipblasFillMode_t   uplo,
                                                      int                 n,
                                                      float*              A,
                                                      int                 lda,
                                                      float               vl,
                                                      float               vu,
                                                      int                 il,
                                                      int                 iu,
                                                      int*                nev,
                                                      float*              W,
                                                      float*              work,
                                                      int                 lwork,
                                                      int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDsyevdx(hipsolverHandle_t   handle,
                                                      hipsolverEigMode_t  jobz,
                                                      hipsolverEigRange_t range,
                                                      hipblasFillMode_t   uplo,
                                                      int                 n,
                                                      double*             A,
                                                      int                 lda,
                                                      double              vl,
                                                      double              vu,
                                                      int                 il,
                                                      int                 iu,
                                                      int*                nev,
                                                      double*             W,
                                                      double*             work,
                                                      int                 lwork,
                                                      int*                devInfo);
//! @}

/*! @{
    \brief Computes a set of the eigenvalues and, optionally, the corresponding
    eigenvectors of a complex Hermitian n-by-n matrix A.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    range           hipsolverEigRange_t.
                    Specifies the eigenvalues to compute: HIPSOLVER_EIG_RANGE_ALL for all of
                    them, HIPSOLVER_EIG_RANGE_V for those in the half-open interval (vl, vu], or
                    HIPSOLVER_EIG_RANGE_I for the il-th through iu-th eigenvalues.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower part of the Hermitian matrix A
                    is stored. The other part is not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the matrix A. On exit, if jobz = HIPSOLVER_EIG_MODE_VECTOR,
                    the first nev columns contain the orthonormal eigenvectors corresponding
                    to the computed eigenvalues; otherwise, the contents of A are destroyed.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    vl              real type. vl < vu.
                    The lower bound of the search interval (vl, vu]. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_V.
    @param[in]
    vu              real type. vl < vu.
                    The upper bound of the search interval (vl, vu]. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_V.
    @param[in]
    il              int. il = 1 if n = 0, and 1 <= il <= iu otherwise.
                    The index of the smallest eigenvalue to be computed. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_I.
    @param[in]
    iu              int. iu = 0 if n = 0, and il <= iu <= n otherwise.
                    The index of the largest eigenvalue to be computed. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_I.
    @param[out]
    nev             pointer to an int on the host.
                    Returns the number of eigenvalues found, that is, the number of valid
                    elements of W and of computed eigenvectors.
    @param[out]
    W               pointer to real type. Array on the GPU of dimension n.
                    The first nev elements contain the computed eigenvalues in ascending order.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work in number of elements, as returned by
                    the matching _bufferSize function.
                    With the rocSOLVER backend, lwork is interpreted in bytes if the environment
                    variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    If devInfo = i > 0, the algorithm did not converge; i eigenvectors did not
                    converge.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCheevdx(hipsolverHandle_t   handle,
                                                      hipsolverEigMode_t  jobz,
                                                      hipsolverEigRange_t range,
                                                      hipblasFillMode_t   uplo,
                                                      int                 n,
                                                      hipFloatComplex*    A,
                                                      int                 lda,
                                                      float               vl,
                                                      float               vu,
                                                      int                 il,
                                                      int                 iu,
                                                      int*                nev,
                                                      float*              W,
                                                      hipFloatComplex*    work,
                                                      int                 lwork,
                                                      int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZheevdx(hipsolverHandle_t   handle,
                                                      hipsolverEigMode_t  jobz,
                                                      hipsolverEigRange_t range,
                                                      hipblasFillMode_t   uplo,
                                                      int                 n,
                                                      hipDoubleComplex*   A,
                                                      int                 lda,
                                                      double              vl,
                                                      double              vu,
                                                      int                 il,
                                                      int                 iu,
                                                      int*                nev,
                                                      double*             W,
                                                      hipDoubleComplex*   work,
                                                      int                 lwork,
                                                      int*                devInfo);
//! @}

// syevj/heevj
/*! @{
    \brief Computes the size of the work array required by #hipsolverDnSsyevj and
    #hipsolverDnDsyevj.

    @param[in]
    handle          hipsolverDnHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower part of the symmetric matrix A
                    is stored. The other part is not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    W               pointer to type. Array on the GPU of dimension n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    @param[in]
    params          hipsolverSyevjInfo_t.
                    Tolerance and maximum number of sweeps, as set with
                    #hipsolverDnXsyevjSetTolerance and #hipsolverDnXsyevjSetMaxSweeps.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSsyevj_bufferSize(hipsolverDnHandle_t  handle,
                                                                hipsolverEigMode_t   jobz,
                                                                hipblasFillMode_t    uplo,
                                                                int                  n,
                                                                const float*         A,
                                                                int                  lda,
                                                                const float*         W,
                                                                int*                 lwork,
                                                                hipsolverSyevjInfo_t params);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDsyevj_bufferSize(hipsolverDnHandle_t  handle,
                                                                hipsolverEigMode_t   jobz,
                                                                hipblasFillMode_t    uplo,
                                                                int                  n,
                                                                const double*        A,
                                                                int                  lda,
                                                                const double*        W,
                                                                int*                 lwork,
                                                                hipsolverSyevjInfo_t params);
//! @}

/*! @{
    \brief Computes the size of the work array required by #hipsolverDnCheevj and
    #hipsolverDnZheevj.

    @param[in]
    handle          hipsolverDnHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower part of the Hermitian matrix A
                    is stored. The other part is not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    W               pointer to real type. Array on the GPU of dimension n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    @param[in]
    params          hipsolverSyevjInfo_t.
                    Tolerance and maximum number of sweeps, as set with
                    #hipsolverDnXsyevjSetTolerance and #hipsolverDnXsyevjSetMaxSweeps.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCheevj_bufferSize(hipsolverDnHandle_t    handle,
                                                                hipsolverEigMode_t     jobz,
                                                                hipblasFillMode_t      uplo,
                                                                int                    n,
                                                                const hipFloatComplex* A,
                                                                int                    lda,
                                                                const float*           W,
                                                                int*                   lwork,
                                                                hipsolverSyevjInfo_t   params);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZheevj_bufferSize(hipsolverDnHandle_t     handle,
                                                                hipsolverEigMode_t      jobz,
                                                                hipblasFillMode_t       uplo,
                                                                int                     n,
                                                                const hipDoubleComplex* A,
                                                                int                     lda,
                                                                const double*           W,
                                                                int*                    lwork,
                                                                hipsolverSyevjInfo_t    params);
//! @}

/*! @{
    \brief Computes the eigenvalues and, optionally, the eigenvectors of a real symmetric
    n-by-n matrix A using the Jacobi method.

    @param[in]
    handle          hipsolverDnHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower part of the symmetric matrix A
                    is stored. The other part is not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the matrix A. On exit, the orthonormal eigenvectors of A if
                    jobz = HIPSOLVER_EIG_MODE_VECTOR and the algorithm converged; otherwise, the
                    contents of A may be destroyed.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[out]
    W               pointer to type. Array on the GPU of dimension n.
                    The eigenvalues in ascending order. The rocSOLVER backend always sorts
                    them, regardless of the sort_eig setting of params.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    If devInfo = 1, the algorithm did not converge.
    @param[inout]
    params          hipsolverSyevjInfo_t.
                    On entry, the tolerance and maximum number of sweeps, as set with
                    #hipsolverDnXsyevjSetTolerance and #hipsolverDnXsyevjSetMaxSweeps. On exit,
                    holds the residual and number of executed sweeps, which can be queried with
                    #hipsolverDnXsyevjGetResidual and #hipsolverDnXsyevjGetSweeps.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSsyevj(hipsolverDnHandle_t  handle,
                                                     hipsolverEigMode_t   jobz,
                                                     hipblasFillMode_t    uplo,
                                                     int                  n,
                                                     float*               A,
                                                     int                  lda,
                                                     float*               W,
                                                     float*               work,
                                                     int                  lwork,
                                                     int*                 devInfo,
                                                     hipsolverSyevjInfo_t params);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDsyevj(hipsolverDnHandle_t  handle,
                                                     hipsolverEigMode_t   jobz,
                                                     hipblasFillMode_t    uplo,
                                                     int                  n,
                                                     double*              A,
                                                     int                  lda,
                                                     double*              W,
                                                     double*              work,
                                                     int                  lwork,
                                                     int*                 devInfo,
                                                     hipsolverSyevjInfo_t params);
//! @}

/*! @{
    \brief Computes the eigenvalues and, optionally, the eigenvectors of a complex Hermitian
    n-by-n matrix A using the Jacobi method.

    @param[in]
    handle          hipsolverDnHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower part of the Hermitian matrix A
                    is stored. The other part is not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the matrix A. On exit, the orthonormal eigenvectors of A if
                    jobz = HIPSOLVER_EIG_MODE_VECTOR and the algorithm converged; otherwise, the
                    contents of A may be destroyed.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[out]
    W               pointer to real type. Array on the GPU of dimension n.
                    The eigenvalues in ascending order. The rocSOLVER backend always sorts
                    them, regardless of the sort_eig setting of params.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    If devInfo = 1, the algorithm did not converge.
    @param[inout]
    params          hipsolverSyevjInfo_t.
                    On entry, the tolerance and maximum number of sweeps, as set with
                    #hipsolverDnXsyevjSetTolerance and #hipsolverDnXsyevjSetMaxSweeps. On exit,
                    holds the residual and number of executed sweeps, which can be queried with
                    #hipsolverDnXsyevjGetResidual and #hipsolverDnXsyevjGetSweeps.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCheevj(hipsolverDnHandle_t  handle,
                                                     hipsolverEigMode_t   jobz,
                                                     hipblasFillMode_t    uplo,
                                                     int                  n,
                                                     hipFloatComplex*     A,
                                                     int                  lda,
                                                     float*               W,
                                                     hipFloatComplex*     work,
                                                     int                  lwork,
                                                     int*                 devInfo,
                                                     hipsolverSyevjInfo_t params);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZheevj(hipsolverDnHandle_t  handle,
                                                     hipsolverEigMode_t   jobz,
                                                     hipblasFillMode_t    uplo,
                                                     int                  n,
                                                     hipDoubleComplex*    A,
                                                     int                  lda,
                                                     double*              W,
                                                     hipDoubleComplex*    work,
                                                     int                  lwork,
                                                     int*                 devInfo,
                                                     hipsolverSyevjInfo_t params);
//! @}

// syevj_batched/heevj_batched
/*! @{
    \brief Computes the size of the work array required by #hipsolverDnSsyevjBatched and
    #hipsolverDnDsyevjBatched.

    @param[in]
    handle          hipsolverDnHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower part of the symmetric matrix A
                    is stored. The other part is not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of each matrix A_l.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n*batch_count.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of each A_l.
    @param[in]
    W               pointer to type. Array on the GPU of dimension n*batch_count.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    @param[in]
    params          hipsolverSyevjInfo_t.
                    Tolerance and maximum number of sweeps, as set with
                    #hipsolverDnXsyevjSetTolerance and #hipsolverDnXsyevjSetMaxSweeps.
    @param[in]
    batch_count     int. batch_count >= 0.
                    Number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSsyevjBatched_bufferSize(hipsolverDnHandle_t  handle,
                                                                       hipsolverEigMode_t   jobz,
                                                                       hipblasFillMode_t    uplo,
                                                                       int                  n,
                                                                       const float*         A,
                                                                       int                  lda,
                                                                       const float*         W,
                                                                       int*                 lwork,
                                                                       hipsolverSyevjInfo_t params,
                                                                       int batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDsyevjBatched_bufferSize(hipsolverDnHandle_t  handle,
                                                                       hipsolverEigMode_t   jobz,
                                                                       hipblasFillMode_t    uplo,
                                                                       int                  n,
                                                                       const double*        A,
                                                                       int                  lda,
                                                                       const double*        W,
                                                                       int*                 lwork,
                                                                       hipsolverSyevjInfo_t params,
                                                                       int batch_count);
//! @}

/*! @{
    \brief Computes the size of the work array required by #hipsolverDnCheevjBatched and
    #hipsolverDnZheevjBatched.

    @param[in]
    handle          hipsolverDnHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower part of the Hermitian matrix A
                    is stored. The other part is not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of each matrix A_l.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n*batch_count.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of each A_l.
    @param[in]
    W               pointer to real type. Array on the GPU of dimension n*batch_count.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    @param[in]
    params          hipsolverSyevjInfo_t.
                    Tolerance and maximum number of sweeps, as set with
                    #hipsolverDnXsyevjSetTolerance and #hipsolverDnXsyevjSetMaxSweeps.
    @param[in]
    batch_count     int. batch_count >= 0.
                    Number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCheevjBatched_bufferSize(hipsolverDnHandle_t handle,
                                                                       hipsolverEigMode_t  jobz,
                                                                       hipblasFillMode_t   uplo,
                                                                       int                 n,
                                                                       const hipFloatComplex* A,
                                                                       int                    lda,
                                                                       const float*           W,
                                                                       int*                   lwork,
                                                                       hipsolverSyevjInfo_t params,
                                                                       int batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZheevjBatched_bufferSize(hipsolverDnHandle_t handle,
                                                                       hipsolverEigMode_t  jobz,
                                                                       hipblasFillMode_t   uplo,
                                                                       int                 n,
                                                                       const hipDoubleComplex* A,
                                                                       int                     lda,
                                                                       const double*           W,
                                                                       int*                 lwork,
                                                                       hipsolverSyevjInfo_t params,
                                                                       int batch_count);
//! @}

/*! @{
    \brief Computes the eigenvalues and, optionally, the eigenvectors of a batch of
    real symmetric n-by-n matrices A_l using the Jacobi method.

    \details
    The matrices A_l and the vectors W_l are stored contiguously, with strides lda*n
    and n, respectively.

    @param[in]
    handle          hipsolverDnHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower part of the symmetric matrix A
                    is stored. The other part is not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of each matrix A_l.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n*batch_count.
                    On entry, the matrices A_l. On exit, the orthonormal eigenvectors of A_l if
                    jobz = HIPSOLVER_EIG_MODE_VECTOR and the algorithm converged; otherwise, the
                    contents of A_l may be destroyed.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of each A_l.
    @param[out]
    W               pointer to type. Array on the GPU of dimension n*batch_count.
                    The eigenvalues of each A_l, sorted in ascending order if the sort_eig
                    setting of params is nonzero.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work in number of elements, as returned by
                    the matching _bufferSize function.
                    With the rocSOLVER backend, lwork is interpreted in bytes if the environment
                    variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    @param[out]
    devInfo         pointer to an int. Array on the GPU of dimension batch_count.
                    If devInfo[l] = 0, successful exit for A_l.
                    If devInfo[l] = 1, the algorithm did not converge for A_l.
    @param[inout]
    params          hipsolverSyevjInfo_t.
                    On entry, the tolerance, maximum number of sweeps, and sort_eig setting, as
                    set with #hipsolverDnXsyevjSetTolerance, #hipsolverDnXsyevjSetMaxSweeps, and
                    #hipsolverDnXsyevjSetSortEig. The residual and number of sweeps of a batched
                    call cannot be queried.
    @param[in]
    batch_count     int. batch_count >= 0.
                    Number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSsyevjBatched(hipsolverDnHandle_t  handle,
                                                            hipsolverEigMode_t   jobz,
                                                            hipblasFillMode_t    uplo,
                                                            int                  n,
                                                            float*               A,
                                                            int                  lda,
                                                            float*               W,
                                                            float*               work,
                                                            int                  lwork,
                                                            int*                 devInfo,
                                                            hipsolverSyevjInfo_t params,
                                                            int                  batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDsyevjBatched(hipsolverDnHandle_t  handle,
                                                            hipsolverEigMode_t   jobz,
                                                            hipblasFillMode_t    uplo,
                                                            int                  n,
                                                            double*              A,
                                                            int                  lda,
                                                            double*              W,
                                                            double*              work,
                                                            int                  lwork,
                                                            int*                 devInfo,
                                                            hipsolverSyevjInfo_t params,
                                                            int                  batch_count);
//! @}

/*! @{
    \brief Computes the eigenvalues and, optionally, the eigenvectors of a batch of
    complex Hermitian n-by-n matrices A_l using the Jacobi method.

    \details
    The matrices A_l and the vectors W_l are stored contiguously, with strides lda*n
    and n, respectively.

    @param[in]
    handle          hipsolverDnHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower part of the Hermitian matrix A
                    is stored. The other part is not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of each matrix A_l.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n*batch_count.
                    On entry, the matrices A_l. On exit, the orthonormal eigenvectors of A_l if
                    jobz = HIPSOLVER_EIG_MODE_VECTOR and the algorithm converged; otherwise, the
                    contents of A_l may be destroyed.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of each A_l.
    @param[out]
    W               pointer to real type. Array on the GPU of dimension n*batch_count.
                    The eigenvalues of each A_l, sorted in ascending order if the sort_eig
                    setting of params is nonzero.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work in number of elements, as returned by
                    the matching _bufferSize function.
                    With the rocSOLVER backend, lwork is interpreted in bytes if the environment
                    variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    @param[out]
    devInfo         pointer to an int. Array on the GPU of dimension batch_count.
                    If devInfo[l] = 0, successful exit for A_l.
                    If devInfo[l] = 1, the algorithm did not converge for A_l.
    @param[inout]
    params          hipsolverSyevjInfo_t.
                    On entry, the tolerance, maximum number of sweeps, and sort_eig setting, as
                    set with #hipsolverDnXsyevjSetTolerance, #hipsolverDnXsyevjSetMaxSweeps, and
                    #hipsolverDnXsyevjSetSortEig. The residual and number of sweeps of a batched
                    call cannot be queried.
    @param[in]
    batch_count     int. batch_count >= 0.
                    Number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCheevjBatched(hipsolverDnHandle_t  handle,
                                                            hipsolverEigMode_t   jobz,
                                                            hipblasFillMode_t    uplo,
                                                            int                  n,
                                                            hipFloatComplex*     A,
                                                            int                  lda,
                                                            float*               W,
                                                            hipFloatComplex*     work,
                                                            int                  lwork,
                                                            int*                 devInfo,
                                                            hipsolverSyevjInfo_t params,
                                                            int                  batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZheevjBatched(hipsolverDnHandle_t  handle,
                                                            hipsolverEigMode_t   jobz,
                                                            hipblasFillMode_t    uplo,
                                                            int                  n,
                                                            hipDoubleComplex*    A,
                                                            int                  lda,
                                                            double*              W,
                                                            hipDoubleComplex*    work,
                                                            int                  lwork,
                                                            int*                 devInfo,
                                                            hipsolverSyevjInfo_t params,
                                                            int                  batch_count);
//! @}

// sygvd/hegvd
/*! @{
    \brief Computes the size of the work array required by #hipsolverDnSsygvd and
    #hipsolverDnDsygvd.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    itype           hipsolverEigType_t.
                    Specifies the form of the generalized eigenproblem:
                    HIPSOLVER_EIG_TYPE_1: A*x = lambda*B*x;
                    HIPSOLVER_EIG_TYPE_2: A*B*x = lambda*x;
                    HIPSOLVER_EIG_TYPE_3: B*A*x = lambda*x.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower parts of the symmetric matrices
                    A and B are stored. The other parts are not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    B               pointer to type. Array on the GPU of dimension ldb*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[in]
    W               pointer to type. Array on the GPU of dimension n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSsygvd_bufferSize(hipsolverHandle_t  handle,
                                                                hipsolverEigType_t itype,
                                                                hipsolverEigMode_t jobz,
                                                                hipblasFillMode_t  uplo,
                                                                int                n,
                                                                const float*       A,
                                                                int                lda,
                                                                const float*       B,
                                                                int                ldb,
                                                                const float*       W,
                                                                int*               lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDsygvd_bufferSize(hipsolverHandle_t  handle,
                                                                hipsolverEigType_t itype,
                                                                hipsolverEigMode_t jobz,
                                                                hipblasFillMode_t  uplo,
                                                                int                n,
                                                                const double*      A,
                                                                int                lda,
                                                                const double*      B,
                                                                int                ldb,
                                                                const double*      W,
                                                                int*               lwork);
//! @}

/*! @{
    \brief Computes the size of the work array required by #hipsolverDnChegvd and
    #hipsolverDnZhegvd.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    itype           hipsolverEigType_t.
                    Specifies the form of the generalized eigenproblem:
                    HIPSOLVER_EIG_TYPE_1: A*x = lambda*B*x;
                    HIPSOLVER_EIG_TYPE_2: A*B*x = lambda*x;
                    HIPSOLVER_EIG_TYPE_3: B*A*x = lambda*x.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower parts of the Hermitian matrices
                    A and B are stored. The other parts are not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    B               pointer to type. Array on the GPU of dimension ldb*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[in]
    W               pointer to real type. Array on the GPU of dimension n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnChegvd_bufferSize(hipsolverHandle_t      handle,
                                                                hipsolverEigType_t     itype,
                                                                hipsolverEigMode_t     jobz,
                                                                hipblasFillMode_t      uplo,
                                                                int                    n,
                                                                const hipFloatComplex* A,
                                                                int                    lda,
                                                                const hipFloatComplex* B,
                                                                int                    ldb,
                                                                const float*           W,
                                                                int*                   lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZhegvd_bufferSize(hipsolverHandle_t       handle,
                                                                hipsolverEigType_t      itype,
                                                                hipsolverEigMode_t      jobz,
                                                                hipblasFillMode_t       uplo,
                                                                int                     n,
                                                                const hipDoubleComplex* A,
                                                                int                     lda,
                                                                const hipDoubleComplex* B,
                                                                int                     ldb,
                                                                const double*           W,
                                                                int*                    lwork);
//! @}

/*! @{
    \brief Computes the eigenvalues and, optionally, the eigenvectors of a real symmetric-
    definite generalized eigenproblem using a divide-and-conquer method.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    itype           hipsolverEigType_t.
                    Specifies the form of the generalized eigenproblem:
                    HIPSOLVER_EIG_TYPE_1: A*x = lambda*B*x;
                    HIPSOLVER_EIG_TYPE_2: A*B*x = lambda*x;
                    HIPSOLVER_EIG_TYPE_3: B*A*x = lambda*x.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower parts of the symmetric matrices
                    A and B are stored. The other parts are not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the matrix A. On exit, the normalized eigenvectors if
                    jobz = HIPSOLVER_EIG_MODE_VECTOR and the algorithm converged; otherwise, the
                    contents of A are destroyed.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[inout]
    B               pointer to type. Array on the GPU of dimension ldb*n.
                    On entry, the positive definite matrix B. On exit, the triangular factor
                    of B as returned by potrf.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[out]
    W               pointer to type. Array on the GPU of dimension n.
                    The eigenvalues in ascending order.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    If 0 < devInfo = i <= n, the algorithm did not converge.
                    If devInfo = n + i, the leading minor of order i of B is not positive definite.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSsygvd(hipsolverHandle_t  handle,
                                                     hipsolverEigType_t itype,
                                                     hipsolverEigMode_t jobz,
                                                     hipblasFillMode_t  uplo,
                                                     int                n,
                                                     float*             A,
                                                     int                lda,
                                                     float*             B,
                                                     int                ldb,
                                                     float*             W,
                                                     float*             work,
                                                     int                lwork,
                                                     int*               devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDsygvd(hipsolverHandle_t  handle,
                                                     hipsolverEigType_t itype,
                                                     hipsolverEigMode_t jobz,
                                                     hipblasFillMode_t  uplo,
                                                     int                n,
                                                     double*            A,
                                                     int                lda,
                                                     double*            B,
                                                     int                ldb,
                                                     double*            W,
                                                     double*            work,
                                                     int                lwork,
                                                     int*               devInfo);
//! @}

/*! @{
    \brief Computes the eigenvalues and, optionally, the eigenvectors of a complex Hermitian-
    definite generalized eigenproblem using a divide-and-conquer method.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    itype           hipsolverEigType_t.
                    Specifies the form of the generalized eigenproblem:
                    HIPSOLVER_EIG_TYPE_1: A*x = lambda*B*x;
                    HIPSOLVER_EIG_TYPE_2: A*B*x = lambda*x;
                    HIPSOLVER_EIG_TYPE_3: B*A*x = lambda*x.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower parts of the Hermitian matrices
                    A and B are stored. The other parts are not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the matrix A. On exit, the normalized eigenvectors if
                    jobz = HIPSOLVER_EIG_MODE_VECTOR and the algorithm converged; otherwise, the
                    contents of A are destroyed.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[inout]
    B               pointer to type. Array on the GPU of dimension ldb*n.
                    On entry, the positive definite matrix B. On exit, the triangular factor
                    of B as returned by potrf.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[out]
    W               pointer to real type. Array on the GPU of dimension n.
                    The eigenvalues in ascending order.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    If 0 < devInfo = i <= n, the algorithm did not converge.
                    If devInfo = n + i, the leading minor of order i of B is not positive definite.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnChegvd(hipsolverHandle_t  handle,
                                                     hipsolverEigType_t itype,
                                                     hipsolverEigMode_t jobz,
                                                     hipblasFillMode_t  uplo,
                                                     int                n,
                                                     hipFloatComplex*   A,
                                                     int                lda,
                                                     hipFloatComplex*   B,
                                                     int                ldb,
                                                     float*             W,
                                                     hipFloatComplex*   work,
                                                     int                lwork,
                                                     int*               devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZhegvd(hipsolverHandle_t  handle,
                                                     hipsolverEigType_t itype,
                                                     hipsolverEigMode_t jobz,
                                                     hipblasFillMode_t  uplo,
                                                     int                n,
                                                     hipDoubleComplex*  A,
                                                     int                lda,
                                                     hipDoubleComplex*  B,
                                                     int                ldb,
                                                     double*            W,
                                                     hipDoubleComplex*  work,
                                                     int                lwork,
                                                     int*               devInfo);
//! @}

// sygvdx/hegvdx
/*! @{
    \brief Computes the size of the work array required by #hipsolverDnSsygvdx and
    #hipsolverDnDsygvdx.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    itype           hipsolverEigType_t.
                    Specifies the form of the generalized eigenproblem:
                    HIPSOLVER_EIG_TYPE_1: A*x = lambda*B*x;
                    HIPSOLVER_EIG_TYPE_2: A*B*x = lambda*x;
                    HIPSOLVER_EIG_TYPE_3: B*A*x = lambda*x.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    range           hipsolverEigRange_t.
                    Specifies the eigenvalues to compute: HIPSOLVER_EIG_RANGE_ALL for all of
                    them, HIPSOLVER_EIG_RANGE_V for those in the half-open interval (vl, vu], or
                    HIPSOLVER_EIG_RANGE_I for the il-th through iu-th eigenvalues.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower parts of the symmetric matrices
                    A and B are stored. The other parts are not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    B               pointer to type. Array on the GPU of dimension ldb*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[in]
    vl              type. vl < vu.
                    The lower bound of the search interval (vl, vu]. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_V.
    @param[in]
    vu              type. vl < vu.
                    The upper bound of the search interval (vl, vu]. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_V.
    @param[in]
    il              int. il = 1 if n = 0, and 1 <= il <= iu otherwise.
                    The index of the smallest eigenvalue to be computed. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_I.
    @param[in]
    iu              int. iu = 0 if n = 0, and il <= iu <= n otherwise.
                    The index of the largest eigenvalue to be computed. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_I.
    @param[out]
    nev             pointer to an int on the host.
                    The argument that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    W               pointer to type. Array on the GPU of dimension n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSsygvdx_bufferSize(hipsolverHandle_t   handle,
                                                                 hipsolverEigType_t  itype,
                                                                 hipsolverEigMode_t  jobz,
                                                                 hipsolverEigRange_t range,
                                                                 hipblasFillMode_t   uplo,
                                                                 int                 n,
                                                                 const float*        A,
                                                                 int                 lda,
                                                                 const float*        B,
                                                                 int                 ldb,
                                                                 float               vl,
                                                                 float               vu,
                                                                 int                 il,
                                                                 int                 iu,
                                                                 int*                nev,
                                                                 const float*        W,
                                                                 int*                lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDsygvdx_bufferSize(hipsolverHandle_t   handle,
                                                                 hipsolverEigType_t  itype,
                                                                 hipsolverEigMode_t  jobz,
                                                                 hipsolverEigRange_t range,
                                                                 hipblasFillMode_t   uplo,
                                                                 int                 n,
                                                                 const double*       A,
                                                                 int                 lda,
                                                                 const double*       B,
                                                                 int                 ldb,
                                                                 double              vl,
                                                                 double              vu,
                                                                 int                 il,
                                                                 int                 iu,
                                                                 int*                nev,
                                                                 const double*       W,
                                                                 int*                lwork);
//! @}

/*! @{
    \brief Computes the size of the work array required by #hipsolverDnChegvdx and
    #hipsolverDnZhegvdx.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    itype           hipsolverEigType_t.
                    Specifies the form of the generalized eigenproblem:
                    HIPSOLVER_EIG_TYPE_1: A*x = lambda*B*x;
                    HIPSOLVER_EIG_TYPE_2: A*B*x = lambda*x;
                    HIPSOLVER_EIG_TYPE_3: B*A*x = lambda*x.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    range           hipsolverEigRange_t.
                    Specifies the eigenvalues to compute: HIPSOLVER_EIG_RANGE_ALL for all of
                    them, HIPSOLVER_EIG_RANGE_V for those in the half-open interval (vl, vu], or
                    HIPSOLVER_EIG_RANGE_I for the il-th through iu-th eigenvalues.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower parts of the Hermitian matrices
                    A and B are stored. The other parts are not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    B               pointer to type. Array on the GPU of dimension ldb*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[in]
    vl              real type. vl < vu.
                    The lower bound of the search interval (vl, vu]. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_V.
    @param[in]
    vu              real type. vl < vu.
                    The upper bound of the search interval (vl, vu]. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_V.
    @param[in]
    il              int. il = 1 if n = 0, and 1 <= il <= iu otherwise.
                    The index of the smallest eigenvalue to be computed. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_I.
    @param[in]
    iu              int. iu = 0 if n = 0, and il <= iu <= n otherwise.
                    The index of the largest eigenvalue to be computed. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_I.
    @param[out]
    nev             pointer to an int on the host.
                    The argument that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    W               pointer to real type. Array on the GPU of dimension n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnChegvdx_bufferSize(hipsolverHandle_t      handle,
                                                                 hipsolverEigType_t     itype,
                                                                 hipsolverEigMode_t     jobz,
                                                                 hipsolverEigRange_t    range,
                                                                 hipblasFillMode_t      uplo,
                                                                 int                    n,
                                                                 const hipFloatComplex* A,
                                                                 int                    lda,
                                                                 const hipFloatComplex* B,
                                                                 int                    ldb,
                                                                 float                  vl,
                                                                 float                  vu,
                                                                 int                    il,
                                                                 int                    iu,
                                                                 int*                   nev,
                                                                 const float*           W,
                                                                 int*                   lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZhegvdx_bufferSize(hipsolverHandle_t       handle,
                                                                 hipsolverEigType_t      itype,
                                                                 hipsolverEigMode_t      jobz,
                                                                 hipsolverEigRange_t     range,
                                                                 hipblasFillMode_t       uplo,
                                                                 int                     n,
                                                                 const hipDoubleComplex* A,
                                                                 int                     lda,
                                                                 const hipDoubleComplex* B,
                                                                 int                     ldb,
                                                                 double                  vl,
                                                                 double                  vu,
                                                                 int                     il,
                                                                 int                     iu,
                                                                 int*                    nev,
                                                                 const double*           W,
                                                                 int*                    lwork);
//! @}

/*! @{
    \brief Computes a set of the eigenvalues and, optionally, the corresponding
    eigenvectors of a real symmetric-definite generalized eigenproblem.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    itype           hipsolverEigType_t.
                    Specifies the form of the generalized eigenproblem:
                    HIPSOLVER_EIG_TYPE_1: A*x = lambda*B*x;
                    HIPSOLVER_EIG_TYPE_2: A*B*x = lambda*x;
                    HIPSOLVER_EIG_TYPE_3: B*A*x = lambda*x.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    range           hipsolverEigRange_t.
                    Specifies the eigenvalues to compute: HIPSOLVER_EIG_RANGE_ALL for all of
                    them, HIPSOLVER_EIG_RANGE_V for those in the half-open interval (vl, vu], or
                    HIPSOLVER_EIG_RANGE_I for the il-th through iu-th eigenvalues.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower parts of the symmetric matrices
                    A and B are stored. The other parts are not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the matrix A. On exit, if jobz = HIPSOLVER_EIG_MODE_VECTOR, the
                    first nev columns contain the normalized eigenvectors corresponding to the
                    computed eigenvalues; otherwise, the contents of A are destroyed.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[inout]
    B               pointer to type. Array on the GPU of dimension ldb*n.
                    On entry, the positive definite matrix B. On exit, the triangular factor
                    of B as returned by potrf.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[in]
    vl              type. vl < vu.
                    The lower bound of the search interval (vl, vu]. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_V.
    @param[in]
    vu              type. vl < vu.
                    The upper bound of the search interval (vl, vu]. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_V.
    @param[in]
    il              int. il = 1 if n = 0, and 1 <= il <= iu otherwise.
                    The index of the smallest eigenvalue to be computed. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_I.
    @param[in]
    iu              int. iu = 0 if n = 0, and il <= iu <= n otherwise.
                    The index of the largest eigenvalue to be computed. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_I.
    @param[out]
    nev             pointer to an int on the host.
                    Returns the number of eigenvalues found, that is, the number of valid
                    elements of W and of computed eigenvectors.
    @param[out]
    W               pointer to type. Array on the GPU of dimension n.
                    The first nev elements contain the computed eigenvalues in ascending order.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work in number of elements, as returned by
                    the matching _bufferSize function.
                    With the rocSOLVER backend, lwork is interpreted in bytes if the environment
                    variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    If 0 < devInfo = i <= n, i eigenvectors did not converge.
                    If devInfo = n + i, the leading minor of order i of B is not positive definite.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSsygvdx(hipsolverHandle_t   handle,
                                                      hipsolverEigType_t  itype,
                                                      hipsolverEigMode_t  jobz,
                                                      hipsolverEigRange_t range,
                                                      hipblasFillMode_t   uplo,
                                                      int                 n,
                                                      float*              A,
                                                      int                 lda,
                                                      float*              B,
                                                      int                 ldb,
                                                      float               vl,
                                                      float               vu,
                                                      int                 il,
                                                      int                 iu,
                                                      int*                nev,
                                                      float*              W,
                                                      float*              work,
                                                      int                 lwork,
                                                      int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDsygvdx(hipsolverHandle_t   handle,
                                                      hipsolverEigType_t  itype,
                                                      hipsolverEigMode_t  jobz,
                                                      hipsolverEigRange_t range,
                                                      hipblasFillMode_t   uplo,
                                                      int                 n,
                                                      double*             A,
                                                      int                 lda,
                                                      double*             B,
                                                      int                 ldb,
                                                      double              vl,
                                                      double              vu,
                                                      int                 il,
                                                      int                 iu,
                                                      int*                nev,
                                                      double*             W,
                                                      double*             work,
                                                      int                 lwork,
                                                      int*                devInfo);
//! @}

/*! @{
    \brief Computes a set of the eigenvalues and, optionally, the corresponding
    eigenvectors of a complex Hermitian-definite generalized eigenproblem.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    itype           hipsolverEigType_t.
                    Specifies the form of the generalized eigenproblem:
                    HIPSOLVER_EIG_TYPE_1: A*x = lambda*B*x;
                    HIPSOLVER_EIG_TYPE_2: A*B*x = lambda*x;
                    HIPSOLVER_EIG_TYPE_3: B*A*x = lambda*x.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    range           hipsolverEigRange_t.
                    Specifies the eigenvalues to compute: HIPSOLVER_EIG_RANGE_ALL for all of
                    them, HIPSOLVER_EIG_RANGE_V for those in the half-open interval (vl, vu], or
                    HIPSOLVER_EIG_RANGE_I for the il-th through iu-th eigenvalues.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower parts of the Hermitian matrices
                    A and B are stored. The other parts are not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the matrix A. On exit, if jobz = HIPSOLVER_EIG_MODE_VECTOR, the
                    first nev columns contain the normalized eigenvectors corresponding to the
                    computed eigenvalues; otherwise, the contents of A are destroyed.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[inout]
    B               pointer to type. Array on the GPU of dimension ldb*n.
                    On entry, the positive definite matrix B. On exit, the triangular factor
                    of B as returned by potrf.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[in]
    vl              real type. vl < vu.
                    The lower bound of the search interval (vl, vu]. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_V.
    @param[in]
    vu              real type. vl < vu.
                    The upper bound of the search interval (vl, vu]. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_V.
    @param[in]
    il              int. il = 1 if n = 0, and 1 <= il <= iu otherwise.
                    The index of the smallest eigenvalue to be computed. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_I.
    @param[in]
    iu              int. iu = 0 if n = 0, and il <= iu <= n otherwise.
                    The index of the largest eigenvalue to be computed. Ignored unless
                    range = HIPSOLVER_EIG_RANGE_I.
    @param[out]
    nev             pointer to an int on the host.
                    Returns the number of eigenvalues found, that is, the number of valid
                    elements of W and of computed eigenvectors.
    @param[out]
    W               pointer to real type. Array on the GPU of dimension n.
                    The first nev elements contain the computed eigenvalues in ascending order.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work in number of elements, as returned by
                    the matching _bufferSize function.
                    With the rocSOLVER backend, lwork is interpreted in bytes if the environment
                    variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    If 0 < devInfo = i <= n, i eigenvectors did not converge.
                    If devInfo = n + i, the leading minor of order i of B is not positive definite.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnChegvdx(hipsolverHandle_t   handle,
                                                      hipsolverEigType_t  itype,
                                                      hipsolverEigMode_t  jobz,
                                                      hipsolverEigRange_t range,
                                                      hipblasFillMode_t   uplo,
                                                      int                 n,
                                                      hipFloatComplex*    A,
                                                      int                 lda,
                                                      hipFloatComplex*    B,
                                                      int                 ldb,
                                                      float               vl,
                                                      float               vu,
                                                      int                 il,
                                                      int                 iu,
                                                      int*                nev,
                                                      float*              W,
                                                      hipFloatComplex*    work,
                                                      int                 lwork,
                                                      int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZhegvdx(hipsolverHandle_t   handle,
                                                      hipsolverEigType_t  itype,
                                                      hipsolverEigMode_t  jobz,
                                                      hipsolverEigRange_t range,
                                                      hipblasFillMode_t   uplo,
                                                      int                 n,
                                                      hipDoubleComplex*   A,
                                                      int                 lda,
                                                      hipDoubleComplex*   B,
                                                      int                 ldb,
                                                      double              vl,
                                                      double              vu,
                                                      int                 il,
                                                      int                 iu,
                                                      int*                nev,
                                                      double*             W,
                                                      hipDoubleComplex*   work,
                                                      int                 lwork,
                                                      int*                devInfo);
//! @}

// sygvj/hegvj
/*! @{
    \brief Computes the size of the work array required by #hipsolverDnSsygvj and
    #hipsolverDnDsygvj.

    @param[in]
    handle          hipsolverDnHandle_t.
    @param[in]
    itype           hipsolverEigType_t.
                    Specifies the form of the generalized eigenproblem:
                    HIPSOLVER_EIG_TYPE_1: A*x = lambda*B*x;
                    HIPSOLVER_EIG_TYPE_2: A*B*x = lambda*x;
                    HIPSOLVER_EIG_TYPE_3: B*A*x = lambda*x.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower parts of the symmetric matrices
                    A and B are stored. The other parts are not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    B               pointer to type. Array on the GPU of dimension ldb*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[in]
    W               pointer to type. Array on the GPU of dimension n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    @param[in]
    params          hipsolverSyevjInfo_t.
                    Tolerance and maximum number of sweeps, as set with
                    #hipsolverDnXsyevjSetTolerance and #hipsolverDnXsyevjSetMaxSweeps.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSsygvj_bufferSize(hipsolverDnHandle_t  handle,
                                                                hipsolverEigType_t   itype,
                                                                hipsolverEigMode_t   jobz,
                                                                hipblasFillMode_t    uplo,
                                                                int                  n,
                                                                const float*         A,
                                                                int                  lda,
                                                                const float*         B,
                                                                int                  ldb,
                                                                const float*         W,
                                                                int*                 lwork,
                                                                hipsolverSyevjInfo_t params);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDsygvj_bufferSize(hipsolverDnHandle_t  handle,
                                                                hipsolverEigType_t   itype,
                                                                hipsolverEigMode_t   jobz,
                                                                hipblasFillMode_t    uplo,
                                                                int                  n,
                                                                const double*        A,
                                                                int                  lda,
                                                                const double*        B,
                                                                int                  ldb,
                                                                const double*        W,
                                                                int*                 lwork,
                                                                hipsolverSyevjInfo_t params);
//! @}

/*! @{
    \brief Computes the size of the work array required by #hipsolverDnChegvj and
    #hipsolverDnZhegvj.

    @param[in]
    handle          hipsolverDnHandle_t.
    @param[in]
    itype           hipsolverEigType_t.
                    Specifies the form of the generalized eigenproblem:
                    HIPSOLVER_EIG_TYPE_1: A*x = lambda*B*x;
                    HIPSOLVER_EIG_TYPE_2: A*B*x = lambda*x;
                    HIPSOLVER_EIG_TYPE_3: B*A*x = lambda*x.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower parts of the Hermitian matrices
                    A and B are stored. The other parts are not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    B               pointer to type. Array on the GPU of dimension ldb*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[in]
    W               pointer to real type. Array on the GPU of dimension n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    @param[in]
    params          hipsolverSyevjInfo_t.
                    Tolerance and maximum number of sweeps, as set with
                    #hipsolverDnXsyevjSetTolerance and #hipsolverDnXsyevjSetMaxSweeps.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnChegvj_bufferSize(hipsolverDnHandle_t    handle,
                                                                hipsolverEigType_t     itype,
                                                                hipsolverEigMode_t     jobz,
                                                                hipblasFillMode_t      uplo,
                                                                int                    n,
                                                                const hipFloatComplex* A,
                                                                int                    lda,
                                                                const hipFloatComplex* B,
                                                                int                    ldb,
                                                                const float*           W,
                                                                int*                   lwork,
                                                                hipsolverSyevjInfo_t   params);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZhegvj_bufferSize(hipsolverDnHandle_t     handle,
                                                                hipsolverEigType_t      itype,
                                                                hipsolverEigMode_t      jobz,
                                                                hipblasFillMode_t       uplo,
                                                                int                     n,
                                                                const hipDoubleComplex* A,
                                                                int                     lda,
                                                                const hipDoubleComplex* B,
                                                                int                     ldb,
                                                                const double*           W,
                                                                int*                    lwork,
                                                                hipsolverSyevjInfo_t    params);
//! @}

/*! @{
    \brief Computes the eigenvalues and, optionally, the eigenvectors of a real symmetric-
    definite generalized eigenproblem using the Jacobi method.

    @param[in]
    handle          hipsolverDnHandle_t.
    @param[in]
    itype           hipsolverEigType_t.
                    Specifies the form of the generalized eigenproblem:
                    HIPSOLVER_EIG_TYPE_1: A*x = lambda*B*x;
                    HIPSOLVER_EIG_TYPE_2: A*B*x = lambda*x;
                    HIPSOLVER_EIG_TYPE_3: B*A*x = lambda*x.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower parts of the symmetric matrices
                    A and B are stored. The other parts are not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the matrix A. On exit, the normalized eigenvectors if
                    jobz = HIPSOLVER_EIG_MODE_VECTOR and the algorithm converged; otherwise, the
                    contents of A may be destroyed.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[inout]
    B               pointer to type. Array on the GPU of dimension ldb*n.
                    On entry, the positive definite matrix B. On exit, the triangular factor
                    of B as returned by potrf.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[out]
    W               pointer to type. Array on the GPU of dimension n.
                    The eigenvalues in ascending order. The rocSOLVER backend always sorts
                    them, regardless of the sort_eig setting of params.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    If devInfo = 1, the algorithm did not converge.
                    If devInfo = n + i, the leading minor of order i of B is not positive definite.
    @param[inout]
    params          hipsolverSyevjInfo_t.
                    On entry, the tolerance and maximum number of sweeps, as set with
                    #hipsolverDnXsyevjSetTolerance and #hipsolverDnXsyevjSetMaxSweeps. On exit,
                    holds the residual and number of executed sweeps, which can be queried with
                    #hipsolverDnXsyevjGetResidual and #hipsolverDnXsyevjGetSweeps.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSsygvj(hipsolverDnHandle_t  handle,
                                                     hipsolverEigType_t   itype,
                                                     hipsolverEigMode_t   jobz,
                                                     hipblasFillMode_t    uplo,
                                                     int                  n,
                                                     float*               A,
                                                     int                  lda,
                                                     float*               B,
                                                     int                  ldb,
                                                     float*               W,
                                                     float*               work,
                                                     int                  lwork,
                                                     int*                 devInfo,
                                                     hipsolverSyevjInfo_t params);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDsygvj(hipsolverDnHandle_t  handle,
                                                     hipsolverEigType_t   itype,
                                                     hipsolverEigMode_t   jobz,
                                                     hipblasFillMode_t    uplo,
                                                     int                  n,
                                                     double*              A,
                                                     int                  lda,
                                                     double*              B,
                                                     int                  ldb,
                                                     double*              W,
                                                     double*              work,
                                                     int                  lwork,
                                                     int*                 devInfo,
                                                     hipsolverSyevjInfo_t params);
//! @}

/*! @{
    \brief Computes the eigenvalues and, optionally, the eigenvectors of a complex Hermitian-
    definite generalized eigenproblem using the Jacobi method.

    @param[in]
    handle          hipsolverDnHandle_t.
    @param[in]
    itype           hipsolverEigType_t.
                    Specifies the form of the generalized eigenproblem:
                    HIPSOLVER_EIG_TYPE_1: A*x = lambda*B*x;
                    HIPSOLVER_EIG_TYPE_2: A*B*x = lambda*x;
                    HIPSOLVER_EIG_TYPE_3: B*A*x = lambda*x.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower parts of the Hermitian matrices
                    A and B are stored. The other parts are not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the matrix A. On exit, the normalized eigenvectors if
                    jobz = HIPSOLVER_EIG_MODE_VECTOR and the algorithm converged; otherwise, the
                    contents of A may be destroyed.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[inout]
    B               pointer to type. Array on the GPU of dimension ldb*n.
                    On entry, the positive definite matrix B. On exit, the triangular factor
                    of B as returned by potrf.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[out]
    W               pointer to real type. Array on the GPU of dimension n.
                    The eigenvalues in ascending order. The rocSOLVER backend always sorts
                    them, regardless of the sort_eig setting of params.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    If devInfo = 1, the algorithm did not converge.
                    If devInfo = n + i, the leading minor of order i of B is not positive definite.
    @param[inout]
    params          hipsolverSyevjInfo_t.
                    On entry, the tolerance and maximum number of sweeps, as set with
                    #hipsolverDnXsyevjSetTolerance and #hipsolverDnXsyevjSetMaxSweeps. On exit,
                    holds the residual and number of executed sweeps, which can be queried with
                    #hipsolverDnXsyevjGetResidual and #hipsolverDnXsyevjGetSweeps.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnChegvj(hipsolverDnHandle_t  handle,
                                                     hipsolverEigType_t   itype,
                                                     hipsolverEigMode_t   jobz,
                                                     hipblasFillMode_t    uplo,
                                                     int                  n,
                                                     hipFloatComplex*     A,
                                                     int                  lda,
                                                     hipFloatComplex*     B,
                                                     int                  ldb,
                                                     float*               W,
                                                     hipFloatComplex*     work,
                                                     int                  lwork,
                                                     int*                 devInfo,
                                                     hipsolverSyevjInfo_t params);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZhegvj(hipsolverDnHandle_t  handle,
                                                     hipsolverEigType_t   itype,
                                                     hipsolverEigMode_t   jobz,
                                                     hipblasFillMode_t    uplo,
                                                     int                  n,
                                                     hipDoubleComplex*    A,
                                                     int                  lda,
                                                     hipDoubleComplex*    B,
                                                     int                  ldb,
                                                     double*              W,
                                                     hipDoubleComplex*    work,
                                                     int                  lwork,
                                                     int*                 devInfo,
                                                     hipsolverSyevjInfo_t params);
//! @}

// sytrd/hetrd
/*! @{
    \brief Computes the size of the work array required by #hipsolverDnSsytrd and
    #hipsolverDnDsytrd.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower part of the symmetric matrix A
                    is stored. The other part is not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    D               pointer to real type. Array on the GPU of dimension n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    E               pointer to real type. Array on the GPU of dimension n-1.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension n-1.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSsytrd_bufferSize(hipsolverHandle_t handle,
                                                                hipblasFillMode_t uplo,
                                                                int               n,
                                                                const float*      A,
                                                                int               lda,
                                                                const float*      D,
                                                                const float*      E,
                                                                const float*      tau,
                                                                int*              lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDsytrd_bufferSize(hipsolverHandle_t handle,
                                                                hipblasFillMode_t uplo,
                                                                int               n,
                                                                const double*     A,
                                                                int               lda,
                                                                const double*     D,
                                                                const double*     E,
                                                                const double*     tau,
                                                                int*              lwork);
//! @}

/*! @{
    \brief Computes the size of the work array required by #hipsolverDnChetrd and
    #hipsolverDnZhetrd.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower part of the Hermitian matrix A
                    is stored. The other part is not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    D               pointer to real type. Array on the GPU of dimension n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    E               pointer to real type. Array on the GPU of dimension n-1.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension n-1.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnChetrd_bufferSize(hipsolverHandle_t      handle,
                                                                hipblasFillMode_t      uplo,
                                                                int                    n,
                                                                const hipFloatComplex* A,
                                                                int                    lda,
                                                                const float*           D,
                                                                const float*           E,
                                                                const hipFloatComplex* tau,
                                                                int*                   lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZhetrd_bufferSize(hipsolverHandle_t       handle,
                                                                hipblasFillMode_t       uplo,
                                                                int                     n,
                                                                const hipDoubleComplex* A,
                                                                int                     lda,
                                                                const double*           D,
                                                                const double*           E,
                                                                const hipDoubleComplex* tau,
                                                                int*                    lwork);
//! @}

/*! @{
    \brief Computes the tridiagonal form T of a real symmetric n-by-n matrix A.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower part of the symmetric matrix A
                    is stored. The other part is not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the matrix to be reduced.
                    On exit, the diagonal and superdiagonal (if uplo is upper) or subdiagonal (if
                    uplo is lower) contain the tridiagonal form T; the remaining elements of
                    the referenced triangle contain the Householder vectors.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[out]
    D               pointer to real type. Array on the GPU of dimension n.
                    The diagonal elements of T.
    @param[out]
    E               pointer to real type. Array on the GPU of dimension n-1.
                    The off-diagonal elements of T.
    @param[out]
    tau             pointer to type. Array on the GPU of dimension n-1.
                    The Householder scalars.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    The rocSOLVER backend always sets devInfo to 0.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSsytrd(hipsolverHandle_t handle,
                                                     hipblasFillMode_t uplo,
                                                     int               n,
                                                     float*            A,
                                                     int               lda,
                                                     float*            D,
                                                     float*            E,
                                                     float*            tau,
                                                     float*            work,
                                                     int               lwork,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDsytrd(hipsolverHandle_t handle,
                                                     hipblasFillMode_t uplo,
                                                     int               n,
                                                     double*           A,
                                                     int               lda,
                                                     double*           D,
                                                     double*           E,
                                                     double*           tau,
                                                     double*           work,
                                                     int               lwork,
                                                     int*              devInfo);
//! @}

/*! @{
    \brief Computes the tridiagonal form T of a complex Hermitian n-by-n matrix A.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower part of the Hermitian matrix A
                    is stored. The other part is not referenced.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the matrix to be reduced.
                    On exit, the diagonal and superdiagonal (if uplo is upper) or subdiagonal (if
                    uplo is lower) contain the tridiagonal form T; the remaining elements of
                    the referenced triangle contain the Householder vectors.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[out]
    D               pointer to real type. Array on the GPU of dimension n.
                    The diagonal elements of T.
    @param[out]
    E               pointer to real type. Array on the GPU of dimension n-1.
                    The off-diagonal elements of T.
    @param[out]
    tau             pointer to type. Array on the GPU of dimension n-1.
                    The Householder scalars.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    The rocSOLVER backend always sets devInfo to 0.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnChetrd(hipsolverHandle_t handle,
                                                     hipblasFillMode_t uplo,
                                                     int               n,
                                                     hipFloatComplex*  A,
                                                     int               lda,
                                                     float*            D,
                                                     float*            E,
                                                     hipFloatComplex*  tau,
                                                     hipFloatComplex*  work,
                                                     int               lwork,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZhetrd(hipsolverHandle_t handle,
                                                     hipblasFillMode_t uplo,
                                                     int               n,
                                                     hipDoubleComplex* A,
                                                     int               lda,
                                                     double*           D,
                                                     double*           E,
                                                     hipDoubleComplex* tau,
                                                     hipDoubleComplex* work,
                                                     int               lwork,
                                                     int*              devInfo);
//! @}

// sytrf
/*! @{
    \brief Computes the size of the work array required by #hipsolverDnSsytrf, #hipsolverDnDsytrf,
    #hipsolverDnCsytrf, and #hipsolverDnZsytrf.

    \details
    This function has no uplo argument. The rocSOLVER backend computes the size
    required for uplo = HIPBLAS_FILL_MODE_UPPER.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[out]
    lwork           pointer to an int on the host.
                    Returns the size of the work array required by the matching routine,
                    in number of elements. With the rocSOLVER backend, the size is returned in
                    bytes if the environment variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t
    hipsolverDnSsytrf_bufferSize(hipsolverHandle_t handle, int n, float* A, int lda, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t
    hipsolverDnDsytrf_bufferSize(hipsolverHandle_t handle, int n, double* A, int lda, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCsytrf_bufferSize(
    hipsolverHandle_t handle, int n, hipFloatComplex* A, int lda, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZsytrf_bufferSize(
    hipsolverHandle_t handle, int n, hipDoubleComplex* A, int lda, int* lwork);
//! @}

/*! @{
    \brief Computes the factorization of a symmetric n-by-n matrix A using the
    Bunch-Kaufman diagonal pivoting method.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper (A = U*D*U^T) or lower (A = L*D*L^T) part of A
                    is stored and factored.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the symmetric matrix A to be factored.
                    On exit, the block diagonal matrix D and the multipliers needed to
                    compute U or L.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[out]
    ipiv            pointer to an int. Array on the GPU of dimension n.
                    The vector of pivot indices. Elements of ipiv are 1-based indices.
                    If ipiv[k] > 0, rows and columns k and ipiv[k] were interchanged and D[k,k]
                    is a 1-by-1 diagonal block. If ipiv[k] = ipiv[k-1] < 0 and uplo is upper (or
                    ipiv[k] = ipiv[k+1] < 0 and uplo is lower), rows and columns k-1 and -ipiv[k]
                    (or k+1 and -ipiv[k]) were interchanged and D[k-1,k-1] to D[k,k] (or D[k,k]
                    to D[k+1,k+1]) is a 2-by-2 diagonal block.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of dimension lwork.
                    If work is null or lwork is 0, the rocSOLVER backend uses the device
                    workspace managed by the handle instead.
    @param[in]
    lwork           int.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    If devInfo = i > 0, D is singular. D[i,i] is the first diagonal zero.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnSsytrf(hipsolverHandle_t handle,
                                                     hipblasFillMode_t uplo,
                                                     int               n,
                                                     float*            A,
                                                     int               lda,
                                                     int*              ipiv,
                                                     float*            work,
                                                     int               lwork,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnDsytrf(hipsolverHandle_t handle,
                                                     hipblasFillMode_t uplo,
                                                     int               n,
                                                     double*           A,
                                                     int               lda,
                                                     int*              ipiv,
                                                     double*           work,
                                                     int               lwork,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnCsytrf(hipsolverHandle_t handle,
                                                     hipblasFillMode_t uplo,
                                                     int               n,
                                                     hipFloatComplex*  A,
                                                     int               lda,
                                                     int*              ipiv,
                                                     hipFloatComplex*  work,
                                                     int               lwork,
                                                     int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDnZsytrf(hipsolverHandle_t handle,
                                                     hipblasFillMode_t uplo,
                                                     int               n,
                                                     hipDoubleComplex* A,
                                                     int               lda,
                                                     int*              ipiv,
                                                     hipDoubleComplex* work,
                                                     int               lwork,
                                                     int*              devInfo);
//! @}

#ifdef __cplusplus
}
#endif

#endif // HIPSOLVER_DENSE_H

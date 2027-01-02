/* ************************************************************************
 * Copyright (C) 2020-2026 Advanced Micro Devices, Inc.
 * ************************************************************************ */

/*! \file
 *  \brief hipsolver-functions.h provides function wrappers around cuSOLVER
 *  and rocSOLVER functions. Some differences with the cuSOLVER API are
 *  present in order to accommodate the needs of rocSOLVER.
 */

#ifndef HIPSOLVER_FUNCTIONS_H
#define HIPSOLVER_FUNCTIONS_H

#include "hipsolver-types.h"

#ifdef __cplusplus
extern "C" {
#endif

/*! \brief Creates a hipSOLVER handle.

    \details
    With the rocSOLVER backend, the handle is a rocBLAS handle, and rocSOLVER logging is
    started if the environment variable ROCSOLVER_LAYER or ROCSOLVER_LEVELS is set.

    @param[out]
    handle          pointer to hipsolverHandle_t on the host.
                    Returns the created handle. It must be released with #hipsolverDestroy.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCreate(hipsolverHandle_t* handle);

/*! \brief Destroys a hipSOLVER handle created with #hipsolverCreate.

    @param[in]
    handle          hipsolverHandle_t.
                    The handle to destroy.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDestroy(hipsolverHandle_t handle);

/*! \brief Sets the stream used by the hipSOLVER handle.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    streamId        hipStream_t.
                    The stream to be used by subsequent calls with handle.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSetStream(hipsolverHandle_t handle,
                                                      hipStream_t       streamId);

/*! \brief Gets the stream used by the hipSOLVER handle.

    @param[in]
    handle          hipsolverHandle_t.
    @param[out]
    streamId        pointer to hipStream_t on the host.
                    Returns the stream used by handle.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverGetStream(hipsolverHandle_t handle,
                                                      hipStream_t*      streamId);

/*! \brief Sets whether functions called with the handle may use non-deterministic algorithms.

    \details
    With the rocSOLVER backend, this sets the rocBLAS atomics mode of the handle:
    HIPSOLVER_DETERMINISTIC_RESULTS disallows atomics.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    mode            hipsolverDeterministicMode_t.
                    HIPSOLVER_DETERMINISTIC_RESULTS or
                    HIPSOLVER_ALLOW_NON_DETERMINISTIC_RESULTS.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSetDeterministicMode(hipsolverHandle_t handle,
                                                                 hipsolverDeterministicMode_t mode);

/*! \brief Gets the deterministic mode of the hipSOLVER handle.

    @param[in]
    handle          hipsolverHandle_t.
    @param[out]
    mode            pointer to hipsolverDeterministicMode_t on the host.
                    Returns the current mode.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t
    hipsolverGetDeterministicMode(hipsolverHandle_t handle, hipsolverDeterministicMode_t* mode);

// gesvdj params
/*! \brief Creates a hipsolverGesvdjInfo_t object holding the configuration and results of the
    gesvdj and gesvdjBatched functions.

    \details
    With the rocSOLVER backend, the defaults are max_sweeps = 100, tolerance = 0 (machine
    precision), and sort_eig = 1.

    @param[out]
    info            pointer to hipsolverGesvdjInfo_t on the host.
                    Returns the created object. It must be released with
                    #hipsolverDestroyGesvdjInfo.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCreateGesvdjInfo(hipsolverGesvdjInfo_t* info);

/*! \brief Destroys a hipsolverGesvdjInfo_t object created with #hipsolverCreateGesvdjInfo.

    \details
    With the rocSOLVER backend, this also releases the device memory used to store the
    residual and the number of executed sweeps.

    @param[in]
    info            hipsolverGesvdjInfo_t.
                    The object to destroy.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDestroyGesvdjInfo(hipsolverGesvdjInfo_t info);

/*! \brief Sets the maximum number of sweeps of the Jacobi method used by the gesvdj and
    gesvdjBatched functions.

    @param[in]
    info            hipsolverGesvdjInfo_t.
                    The object to configure.
    @param[in]
    max_sweeps      int. max_sweeps > 0.
                    The maximum number of sweeps (iterations). Values <= 0 return
                    HIPSOLVER_STATUS_INVALID_VALUE with the rocSOLVER backend.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverXgesvdjSetMaxSweeps(hipsolverGesvdjInfo_t info,
                                                                int                   max_sweeps);

/*! \brief Sets whether the computed singular values are sorted.

    \details
    With the rocSOLVER backend, this setting is not used: gesvdj and gesvdjBatched always sort
    the singular values in decreasing order.

    @param[in]
    info            hipsolverGesvdjInfo_t.
                    The object to configure.
    @param[in]
    sort_eig        int.
                    If sort_eig is 0, the results are not sorted; otherwise, they are sorted.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverXgesvdjSetSortEig(hipsolverGesvdjInfo_t info,
                                                              int                   sort_eig);

/*! \brief Sets the convergence tolerance of the Jacobi method used by the gesvdj and
    gesvdjBatched functions.

    @param[in]
    info            hipsolverGesvdjInfo_t.
                    The object to configure.
    @param[in]
    tolerance       double.
                    The convergence tolerance. With the rocSOLVER backend, if tolerance <= 0,
                    machine precision is used.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverXgesvdjSetTolerance(hipsolverGesvdjInfo_t info,
                                                                double                tolerance);

/*! \brief Gets the residual of the last gesvdj call that used info.

    \details
    With the rocSOLVER backend, the value is copied synchronously from device memory held by
    info. HIPSOLVER_STATUS_NOT_SUPPORTED is returned if info was last used by a batched
    function, and HIPSOLVER_STATUS_INTERNAL_ERROR if info has not been used by any function
    yet.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    info            hipsolverGesvdjInfo_t.
                    The object passed to the computation.
    @param[out]
    residual        pointer to double on the host.
                    Returns the Frobenius norm of the off-diagonal elements at the final
                    iteration.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverXgesvdjGetResidual(hipsolverHandle_t     handle,
                                                               hipsolverGesvdjInfo_t info,
                                                               double*               residual);

/*! \brief Gets the number of sweeps executed by the last gesvdj call that used info.

    \details
    With the rocSOLVER backend, the value is copied synchronously from device memory held by
    info. HIPSOLVER_STATUS_NOT_SUPPORTED is returned if info was last used by a batched
    function, and HIPSOLVER_STATUS_INTERNAL_ERROR if info has not been used by any function
    yet.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    info            hipsolverGesvdjInfo_t.
                    The object passed to the computation.
    @param[out]
    executed_sweeps pointer to int on the host.
                    Returns the number of sweeps (iterations) executed.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverXgesvdjGetSweeps(hipsolverHandle_t     handle,
                                                             hipsolverGesvdjInfo_t info,
                                                             int*                  executed_sweeps);

// syevj params
/*! \brief Creates a hipsolverSyevjInfo_t object holding the configuration and results of the
    syevj, syevjBatched, and sygvj functions.

    \details
    With the rocSOLVER backend, the defaults are max_sweeps = 100, tolerance = 0 (machine
    precision), and sort_eig = 1.

    @param[out]
    info            pointer to hipsolverSyevjInfo_t on the host.
                    Returns the created object. It must be released with
                    #hipsolverDestroySyevjInfo.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCreateSyevjInfo(hipsolverSyevjInfo_t* info);

/*! \brief Destroys a hipsolverSyevjInfo_t object created with #hipsolverCreateSyevjInfo.

    \details
    With the rocSOLVER backend, this also releases the device memory used to store the
    residual and the number of executed sweeps.

    @param[in]
    info            hipsolverSyevjInfo_t.
                    The object to destroy.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDestroySyevjInfo(hipsolverSyevjInfo_t info);

/*! \brief Sets the maximum number of sweeps of the Jacobi method used by the syevj,
    syevjBatched, and sygvj functions.

    @param[in]
    info            hipsolverSyevjInfo_t.
                    The object to configure.
    @param[in]
    max_sweeps      int. max_sweeps > 0.
                    The maximum number of sweeps (iterations). Values <= 0 return
                    HIPSOLVER_STATUS_INVALID_VALUE with the rocSOLVER backend.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverXsyevjSetMaxSweeps(hipsolverSyevjInfo_t info,
                                                               int                  max_sweeps);

/*! \brief Sets whether the computed eigenvalues are sorted.

    \details
    With the rocSOLVER backend, this setting is only used by syevjBatched; syevj and sygvj
    always sort the eigenvalues in ascending order.

    @param[in]
    info            hipsolverSyevjInfo_t.
                    The object to configure.
    @param[in]
    sort_eig        int.
                    If sort_eig is 0, the results are not sorted; otherwise, they are sorted.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverXsyevjSetSortEig(hipsolverSyevjInfo_t info,
                                                             int                  sort_eig);

/*! \brief Sets the convergence tolerance of the Jacobi method used by the syevj, syevjBatched,
    and sygvj functions.

    @param[in]
    info            hipsolverSyevjInfo_t.
                    The object to configure.
    @param[in]
    tolerance       double.
                    The convergence tolerance. With the rocSOLVER backend, if tolerance <= 0,
                    machine precision is used.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverXsyevjSetTolerance(hipsolverSyevjInfo_t info,
                                                               double               tolerance);

/*! \brief Gets the residual of the last syevj or sygvj call that used info.

    \details
    With the rocSOLVER backend, the value is copied synchronously from device memory held by
    info. HIPSOLVER_STATUS_NOT_SUPPORTED is returned if info was last used by a batched
    function, and HIPSOLVER_STATUS_INTERNAL_ERROR if info has not been used by any function
    yet.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    info            hipsolverSyevjInfo_t.
                    The object passed to the computation.
    @param[out]
    residual        pointer to double on the host.
                    Returns the Frobenius norm of the off-diagonal elements at the final
                    iteration.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverXsyevjGetResidual(hipsolverHandle_t    handle,
                                                              hipsolverSyevjInfo_t info,
                                                              double*              residual);

/*! \brief Gets the number of sweeps executed by the last syevj or sygvj call that used info.

    \details
    With the rocSOLVER backend, the value is copied synchronously from device memory held by
    info. HIPSOLVER_STATUS_NOT_SUPPORTED is returned if info was last used by a batched
    function, and HIPSOLVER_STATUS_INTERNAL_ERROR if info has not been used by any function
    yet.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    info            hipsolverSyevjInfo_t.
                    The object passed to the computation.
    @param[out]
    executed_sweeps pointer to int on the host.
                    Returns the number of sweeps (iterations) executed.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverXsyevjGetSweeps(hipsolverHandle_t    handle,
                                                            hipsolverSyevjInfo_t info,
                                                            int*                 executed_sweeps);

// orgbr/ungbr
/*! @{
    \brief Computes the size of the workspace required by #hipsolverSorgbr, #hipsolverDorgbr,
    #hipsolverCungbr, and #hipsolverZungbr.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    side            hipsolverSideMode_t.
                    Specifies whether to generate Q (HIPSOLVER_SIDE_LEFT) or P**H
                    (HIPSOLVER_SIDE_RIGHT).
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix to generate. If side is
                    HIPSOLVER_SIDE_RIGHT, min(n,k) <= m <= n.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix to generate. If side is
                    HIPSOLVER_SIDE_LEFT, min(m,k) <= n <= m.
    @param[in]
    k               int. k >= 0.
                    The number of columns (if side is HIPSOLVER_SIDE_LEFT) or rows (if side is
                    HIPSOLVER_SIDE_RIGHT) of the original matrix reduced by gebrd.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension min(m,k) if side is
                    HIPSOLVER_SIDE_LEFT, or min(n,k) if side is HIPSOLVER_SIDE_RIGHT.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[out]
    lwork           pointer to int on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in number of elements of the matrix type. With the
                    rocSOLVER backend, it is given in bytes instead if the environment
                    variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSorgbr_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverSideMode_t side,
                                                              int                 m,
                                                              int                 n,
                                                              int                 k,
                                                              float*              A,
                                                              int                 lda,
                                                              float*              tau,
                                                              int*                lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDorgbr_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverSideMode_t side,
                                                              int                 m,
                                                              int                 n,
                                                              int                 k,
                                                              double*             A,
                                                              int                 lda,
                                                              double*             tau,
                                                              int*                lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCungbr_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverSideMode_t side,
                                                              int                 m,
                                                              int                 n,
                                                              int                 k,
                                                              hipFloatComplex*    A,
                                                              int                 lda,
                                                              hipFloatComplex*    tau,
                                                              int*                lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZungbr_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverSideMode_t side,
                                                              int                 m,
                                                              int                 n,
                                                              int                 k,
                                                              hipDoubleComplex*   A,
                                                              int                 lda,
                                                              hipDoubleComplex*   tau,
                                                              int*                lwork);
//! @}

/*! @{
    \brief Generates one of the orthogonal/unitary matrices Q or P**H determined by gebrd when
    reducing a matrix to bidiagonal form.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    side            hipsolverSideMode_t.
                    Specifies whether to generate Q (HIPSOLVER_SIDE_LEFT) or P**H
                    (HIPSOLVER_SIDE_RIGHT).
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix to generate. If side is
                    HIPSOLVER_SIDE_RIGHT, min(n,k) <= m <= n.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix to generate. If side is
                    HIPSOLVER_SIDE_LEFT, min(m,k) <= n <= m.
    @param[in]
    k               int. k >= 0.
                    The number of columns (if side is HIPSOLVER_SIDE_LEFT) or rows (if side is
                    HIPSOLVER_SIDE_RIGHT) of the original matrix reduced by gebrd.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the Householder vectors as returned by gebrd. On exit, the
                    computed matrix.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension min(m,k) if side is
                    HIPSOLVER_SIDE_LEFT, or min(n,k) if side is HIPSOLVER_SIDE_RIGHT.
                    The Householder scalars as returned by gebrd (tauq or taup, respectively).
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead.
    @param[in]
    lwork           int. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    The rocSOLVER backend always sets devInfo to 0, as the rocSOLVER function
                    it calls has no info argument; invalid arguments are reported through the
                    returned status.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSorgbr(hipsolverHandle_t   handle,
                                                   hipsolverSideMode_t side,
                                                   int                 m,
                                                   int                 n,
                                                   int                 k,
                                                   float*              A,
                                                   int                 lda,
                                                   float*              tau,
                                                   float*              work,
                                                   int                 lwork,
                                                   int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDorgbr(hipsolverHandle_t   handle,
                                                   hipsolverSideMode_t side,
                                                   int                 m,
                                                   int                 n,
                                                   int                 k,
                                                   double*             A,
                                                   int                 lda,
                                                   double*             tau,
                                                   double*             work,
                                                   int                 lwork,
                                                   int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCungbr(hipsolverHandle_t   handle,
                                                   hipsolverSideMode_t side,
                                                   int                 m,
                                                   int                 n,
                                                   int                 k,
                                                   hipFloatComplex*    A,
                                                   int                 lda,
                                                   hipFloatComplex*    tau,
                                                   hipFloatComplex*    work,
                                                   int                 lwork,
                                                   int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZungbr(hipsolverHandle_t   handle,
                                                   hipsolverSideMode_t side,
                                                   int                 m,
                                                   int                 n,
                                                   int                 k,
                                                   hipDoubleComplex*   A,
                                                   int                 lda,
                                                   hipDoubleComplex*   tau,
                                                   hipDoubleComplex*   work,
                                                   int                 lwork,
                                                   int*                devInfo);
//! @}

// orgqr/ungqr
/*! @{
    \brief Computes the size of the workspace required by #hipsolverSorgqr, #hipsolverDorgqr,
    #hipsolverCungqr, and #hipsolverZungqr.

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
                    The number of Householder reflectors.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension k.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[out]
    lwork           pointer to int on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in number of elements of the matrix type. With the
                    rocSOLVER backend, it is given in bytes instead if the environment
                    variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSorgqr_bufferSize(
    hipsolverHandle_t handle, int m, int n, int k, float* A, int lda, float* tau, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDorgqr_bufferSize(
    hipsolverHandle_t handle, int m, int n, int k, double* A, int lda, double* tau, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCungqr_bufferSize(hipsolverHandle_t handle,
                                                              int               m,
                                                              int               n,
                                                              int               k,
                                                              hipFloatComplex*  A,
                                                              int               lda,
                                                              hipFloatComplex*  tau,
                                                              int*              lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZungqr_bufferSize(hipsolverHandle_t handle,
                                                              int               m,
                                                              int               n,
                                                              int               k,
                                                              hipDoubleComplex* A,
                                                              int               lda,
                                                              hipDoubleComplex* tau,
                                                              int*              lwork);
//! @}

/*! @{
    \brief Generates an m-by-n matrix Q with orthonormal columns, defined as the first n columns
    of a product of k Householder reflectors as returned by geqrf.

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
                    The number of Householder reflectors.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the Householder vectors as returned by geqrf in the first k
                    columns. On exit, the computed matrix Q.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension k.
                    The Householder scalars as returned by geqrf.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead.
    @param[in]
    lwork           int. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    The rocSOLVER backend always sets devInfo to 0, as the rocSOLVER function
                    it calls has no info argument; invalid arguments are reported through the
                    returned status.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSorgqr(hipsolverHandle_t handle,
                                                   int               m,
                                                   int               n,
                                                   int               k,
                                                   float*            A,
                                                   int               lda,
                                                   float*            tau,
                                                   float*            work,
                                                   int               lwork,
                                                   int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDorgqr(hipsolverHandle_t handle,
                                                   int               m,
                                                   int               n,
                                                   int               k,
                                                   double*           A,
                                                   int               lda,
                                                   double*           tau,
                                                   double*           work,
                                                   int               lwork,
                                                   int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCungqr(hipsolverHandle_t handle,
                                                   int               m,
                                                   int               n,
                                                   int               k,
                                                   hipFloatComplex*  A,
                                                   int               lda,
                                                   hipFloatComplex*  tau,
                                                   hipFloatComplex*  work,
                                                   int               lwork,
                                                   int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZungqr(hipsolverHandle_t handle,
                                                   int               m,
                                                   int               n,
                                                   int               k,
                                                   hipDoubleComplex* A,
                                                   int               lda,
                                                   hipDoubleComplex* tau,
                                                   hipDoubleComplex* work,
                                                   int               lwork,
                                                   int*              devInfo);
//! @}

// orgtr/ungtr
/*! @{
    \brief Computes the size of the workspace required by #hipsolverSorgtr, #hipsolverDorgtr,
    #hipsolverCungtr, and #hipsolverZungtr.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipsolverFillMode_t.
                    Specifies whether the sytrd/hetrd factorization was upper or lower
                    triangular.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix Q.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension n-1.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[out]
    lwork           pointer to int on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in number of elements of the matrix type. With the
                    rocSOLVER backend, it is given in bytes instead if the environment
                    variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSorgtr_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverFillMode_t uplo,
                                                              int                 n,
                                                              float*              A,
                                                              int                 lda,
                                                              float*              tau,
                                                              int*                lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDorgtr_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverFillMode_t uplo,
                                                              int                 n,
                                                              double*             A,
                                                              int                 lda,
                                                              double*             tau,
                                                              int*                lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCungtr_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverFillMode_t uplo,
                                                              int                 n,
                                                              hipFloatComplex*    A,
                                                              int                 lda,
                                                              hipFloatComplex*    tau,
                                                              int*                lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZungtr_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverFillMode_t uplo,
                                                              int                 n,
                                                              hipDoubleComplex*   A,
                                                              int                 lda,
                                                              hipDoubleComplex*   tau,
                                                              int*                lwork);
//! @}

/*! @{
    \brief Generates the n-by-n orthogonal/unitary matrix Q determined by sytrd/hetrd when
    reducing a symmetric/Hermitian matrix to tridiagonal form.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipsolverFillMode_t.
                    Specifies whether the sytrd/hetrd factorization was upper or lower
                    triangular.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix Q.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the Householder vectors as returned by sytrd/hetrd. On exit, the
                    computed matrix Q.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension n-1.
                    The Householder scalars as returned by sytrd/hetrd.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead.
    @param[in]
    lwork           int. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    The rocSOLVER backend always sets devInfo to 0, as the rocSOLVER function
                    it calls has no info argument; invalid arguments are reported through the
                    returned status.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSorgtr(hipsolverHandle_t   handle,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   float*              A,
                                                   int                 lda,
                                                   float*              tau,
                                                   float*              work,
                                                   int                 lwork,
                                                   int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDorgtr(hipsolverHandle_t   handle,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   double*             A,
                                                   int                 lda,
                                                   double*             tau,
                                                   double*             work,
                                                   int                 lwork,
                                                   int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCungtr(hipsolverHandle_t   handle,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   hipFloatComplex*    A,
                                                   int                 lda,
                                                   hipFloatComplex*    tau,
                                                   hipFloatComplex*    work,
                                                   int                 lwork,
                                                   int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZungtr(hipsolverHandle_t   handle,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   hipDoubleComplex*   A,
                                                   int                 lda,
                                                   hipDoubleComplex*   tau,
                                                   hipDoubleComplex*   work,
                                                   int                 lwork,
                                                   int*                devInfo);
//! @}

// ormqr/unmqr
/*! @{
    \brief Computes the size of the workspace required by #hipsolverSormqr, #hipsolverDormqr,
    #hipsolverCunmqr, and #hipsolverZunmqr.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    side            hipsolverSideMode_t.
                    Specifies from which side to apply Q: Q*C or Q**H*C (HIPSOLVER_SIDE_LEFT),
                    or C*Q or C*Q**H (HIPSOLVER_SIDE_RIGHT).
    @param[in]
    trans           hipsolverOperation_t.
                    Specifies whether Q (HIPSOLVER_OP_N) or its transpose/conjugate transpose
                    (HIPSOLVER_OP_T for real types, HIPSOLVER_OP_C for complex types) is
                    applied.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix C.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix C.
    @param[in]
    k               int. k >= 0; k <= m if side is HIPSOLVER_SIDE_LEFT, k <= n if side is
                    HIPSOLVER_SIDE_RIGHT.
                    The number of Householder reflectors that form Q.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*k.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= m if side is HIPSOLVER_SIDE_LEFT, lda >= n if side is
                    HIPSOLVER_SIDE_RIGHT.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension k.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    C               pointer to type. Array on the GPU of dimension ldc*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    ldc             int. ldc >= m.
                    Specifies the leading dimension of C.
    @param[out]
    lwork           pointer to int on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in number of elements of the matrix type. With the
                    rocSOLVER backend, it is given in bytes instead if the environment
                    variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSormqr_bufferSize(hipsolverHandle_t    handle,
                                                              hipsolverSideMode_t  side,
                                                              hipsolverOperation_t trans,
                                                              int                  m,
                                                              int                  n,
                                                              int                  k,
                                                              float*               A,
                                                              int                  lda,
                                                              float*               tau,
                                                              float*               C,
                                                              int                  ldc,
                                                              int*                 lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDormqr_bufferSize(hipsolverHandle_t    handle,
                                                              hipsolverSideMode_t  side,
                                                              hipsolverOperation_t trans,
                                                              int                  m,
                                                              int                  n,
                                                              int                  k,
                                                              double*              A,
                                                              int                  lda,
                                                              double*              tau,
                                                              double*              C,
                                                              int                  ldc,
                                                              int*                 lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCunmqr_bufferSize(hipsolverHandle_t    handle,
                                                              hipsolverSideMode_t  side,
                                                              hipsolverOperation_t trans,
                                                              int                  m,
                                                              int                  n,
                                                              int                  k,
                                                              hipFloatComplex*     A,
                                                              int                  lda,
                                                              hipFloatComplex*     tau,
                                                              hipFloatComplex*     C,
                                                              int                  ldc,
                                                              int*                 lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZunmqr_bufferSize(hipsolverHandle_t    handle,
                                                              hipsolverSideMode_t  side,
                                                              hipsolverOperation_t trans,
                                                              int                  m,
                                                              int                  n,
                                                              int                  k,
                                                              hipDoubleComplex*    A,
                                                              int                  lda,
                                                              hipDoubleComplex*    tau,
                                                              hipDoubleComplex*    C,
                                                              int                  ldc,
                                                              int*                 lwork);
//! @}

/*! @{
    \brief Multiplies a matrix C by the orthogonal/unitary matrix Q defined as the product of k
    Householder reflectors as returned by geqrf.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    side            hipsolverSideMode_t.
                    Specifies from which side to apply Q: Q*C or Q**H*C (HIPSOLVER_SIDE_LEFT),
                    or C*Q or C*Q**H (HIPSOLVER_SIDE_RIGHT).
    @param[in]
    trans           hipsolverOperation_t.
                    Specifies whether Q (HIPSOLVER_OP_N) or its transpose/conjugate transpose
                    (HIPSOLVER_OP_T for real types, HIPSOLVER_OP_C for complex types) is
                    applied.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix C.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix C.
    @param[in]
    k               int. k >= 0; k <= m if side is HIPSOLVER_SIDE_LEFT, k <= n if side is
                    HIPSOLVER_SIDE_RIGHT.
                    The number of Householder reflectors that form Q.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*k.
                    The Householder vectors as returned by geqrf in the first k columns.
    @param[in]
    lda             int. lda >= m if side is HIPSOLVER_SIDE_LEFT, lda >= n if side is
                    HIPSOLVER_SIDE_RIGHT.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension k.
                    The Householder scalars as returned by geqrf.
    @param[inout]
    C               pointer to type. Array on the GPU of dimension ldc*n.
                    On entry, the matrix C. On exit, C is overwritten by Q*C, C*Q, Q**H*C, or
                    C*Q**H.
    @param[in]
    ldc             int. ldc >= m.
                    Specifies the leading dimension of C.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead.
    @param[in]
    lwork           int. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    The rocSOLVER backend always sets devInfo to 0, as the rocSOLVER function
                    it calls has no info argument; invalid arguments are reported through the
                    returned status.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSormqr(hipsolverHandle_t    handle,
                                                   hipsolverSideMode_t  side,
                                                   hipsolverOperation_t trans,
                                                   int                  m,
                                                   int                  n,
                                                   int                  k,
                                                   float*               A,
                                                   int                  lda,
                                                   float*               tau,
                                                   float*               C,
                                                   int                  ldc,
                                                   float*               work,
                                                   int                  lwork,
                                                   int*                 devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDormqr(hipsolverHandle_t    handle,
                                                   hipsolverSideMode_t  side,
                                                   hipsolverOperation_t trans,
                                                   int                  m,
                                                   int                  n,
                                                   int                  k,
                                                   double*              A,
                                                   int                  lda,
                                                   double*              tau,
                                                   double*              C,
                                                   int                  ldc,
                                                   double*              work,
                                                   int                  lwork,
                                                   int*                 devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCunmqr(hipsolverHandle_t    handle,
                                                   hipsolverSideMode_t  side,
                                                   hipsolverOperation_t trans,
                                                   int                  m,
                                                   int                  n,
                                                   int                  k,
                                                   hipFloatComplex*     A,
                                                   int                  lda,
                                                   hipFloatComplex*     tau,
                                                   hipFloatComplex*     C,
                                                   int                  ldc,
                                                   hipFloatComplex*     work,
                                                   int                  lwork,
                                                   int*                 devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZunmqr(hipsolverHandle_t    handle,
                                                   hipsolverSideMode_t  side,
                                                   hipsolverOperation_t trans,
                                                   int                  m,
                                                   int                  n,
                                                   int                  k,
                                                   hipDoubleComplex*    A,
                                                   int                  lda,
                                                   hipDoubleComplex*    tau,
                                                   hipDoubleComplex*    C,
                                                   int                  ldc,
                                                   hipDoubleComplex*    work,
                                                   int                  lwork,
                                                   int*                 devInfo);
//! @}

// ormtr/unmtr
/*! @{
    \brief Computes the size of the workspace required by #hipsolverSormtr, #hipsolverDormtr,
    #hipsolverCunmtr, and #hipsolverZunmtr.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    side            hipsolverSideMode_t.
                    Specifies from which side to apply Q: Q*C or Q**H*C (HIPSOLVER_SIDE_LEFT),
                    or C*Q or C*Q**H (HIPSOLVER_SIDE_RIGHT).
    @param[in]
    uplo            hipsolverFillMode_t.
                    Specifies whether the sytrd/hetrd factorization was upper or lower
                    triangular.
    @param[in]
    trans           hipsolverOperation_t.
                    Specifies whether Q (HIPSOLVER_OP_N) or its transpose/conjugate transpose
                    (HIPSOLVER_OP_T for real types, HIPSOLVER_OP_C for complex types) is
                    applied.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix C.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix C.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*q, where q = m if side
                    is HIPSOLVER_SIDE_LEFT and q = n if side is HIPSOLVER_SIDE_RIGHT.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= q.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension q-1.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    C               pointer to type. Array on the GPU of dimension ldc*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    ldc             int. ldc >= m.
                    Specifies the leading dimension of C.
    @param[out]
    lwork           pointer to int on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in number of elements of the matrix type. With the
                    rocSOLVER backend, it is given in bytes instead if the environment
                    variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSormtr_bufferSize(hipsolverHandle_t    handle,
                                                              hipsolverSideMode_t  side,
                                                              hipsolverFillMode_t  uplo,
                                                              hipsolverOperation_t trans,
                                                              int                  m,
                                                              int                  n,
                                                              float*               A,
                                                              int                  lda,
                                                              float*               tau,
                                                              float*               C,
                                                              int                  ldc,
                                                              int*                 lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDormtr_bufferSize(hipsolverHandle_t    handle,
                                                              hipsolverSideMode_t  side,
                                                              hipsolverFillMode_t  uplo,
                                                              hipsolverOperation_t trans,
                                                              int                  m,
                                                              int                  n,
                                                              double*              A,
                                                              int                  lda,
                                                              double*              tau,
                                                              double*              C,
                                                              int                  ldc,
                                                              int*                 lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCunmtr_bufferSize(hipsolverHandle_t    handle,
                                                              hipsolverSideMode_t  side,
                                                              hipsolverFillMode_t  uplo,
                                                              hipsolverOperation_t trans,
                                                              int                  m,
                                                              int                  n,
                                                              hipFloatComplex*     A,
                                                              int                  lda,
                                                              hipFloatComplex*     tau,
                                                              hipFloatComplex*     C,
                                                              int                  ldc,
                                                              int*                 lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZunmtr_bufferSize(hipsolverHandle_t    handle,
                                                              hipsolverSideMode_t  side,
                                                              hipsolverFillMode_t  uplo,
                                                              hipsolverOperation_t trans,
                                                              int                  m,
                                                              int                  n,
                                                              hipDoubleComplex*    A,
                                                              int                  lda,
                                                              hipDoubleComplex*    tau,
                                                              hipDoubleComplex*    C,
                                                              int                  ldc,
                                                              int*                 lwork);
//! @}

/*! @{
    \brief Multiplies a matrix C by the orthogonal/unitary matrix Q determined by sytrd/hetrd
    when reducing a symmetric/Hermitian matrix to tridiagonal form.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    side            hipsolverSideMode_t.
                    Specifies from which side to apply Q: Q*C or Q**H*C (HIPSOLVER_SIDE_LEFT),
                    or C*Q or C*Q**H (HIPSOLVER_SIDE_RIGHT).
    @param[in]
    uplo            hipsolverFillMode_t.
                    Specifies whether the sytrd/hetrd factorization was upper or lower
                    triangular.
    @param[in]
    trans           hipsolverOperation_t.
                    Specifies whether Q (HIPSOLVER_OP_N) or its transpose/conjugate transpose
                    (HIPSOLVER_OP_T for real types, HIPSOLVER_OP_C for complex types) is
                    applied.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix C.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix C.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*q, where q = m if side
                    is HIPSOLVER_SIDE_LEFT and q = n if side is HIPSOLVER_SIDE_RIGHT.
                    The Householder vectors as returned by sytrd/hetrd.
    @param[in]
    lda             int. lda >= q.
                    Specifies the leading dimension of A.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension q-1.
                    The Householder scalars as returned by sytrd/hetrd.
    @param[inout]
    C               pointer to type. Array on the GPU of dimension ldc*n.
                    On entry, the matrix C. On exit, C is overwritten by Q*C, C*Q, Q**H*C, or
                    C*Q**H.
    @param[in]
    ldc             int. ldc >= m.
                    Specifies the leading dimension of C.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead.
    @param[in]
    lwork           int. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    The rocSOLVER backend always sets devInfo to 0, as the rocSOLVER function
                    it calls has no info argument; invalid arguments are reported through the
                    returned status.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSormtr(hipsolverHandle_t    handle,
                                                   hipsolverSideMode_t  side,
                                                   hipsolverFillMode_t  uplo,
                                                   hipsolverOperation_t trans,
                                                   int                  m,
                                                   int                  n,
                                                   float*               A,
                                                   int                  lda,
                                                   float*               tau,
                                                   float*               C,
                                                   int                  ldc,
                                                   float*               work,
                                                   int                  lwork,
                                                   int*                 devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDormtr(hipsolverHandle_t    handle,
                                                   hipsolverSideMode_t  side,
                                                   hipsolverFillMode_t  uplo,
                                                   hipsolverOperation_t trans,
                                                   int                  m,
                                                   int                  n,
                                                   double*              A,
                                                   int                  lda,
                                                   double*              tau,
                                                   double*              C,
                                                   int                  ldc,
                                                   double*              work,
                                                   int                  lwork,
                                                   int*                 devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCunmtr(hipsolverHandle_t    handle,
                                                   hipsolverSideMode_t  side,
                                                   hipsolverFillMode_t  uplo,
                                                   hipsolverOperation_t trans,
                                                   int                  m,
                                                   int                  n,
                                                   hipFloatComplex*     A,
                                                   int                  lda,
                                                   hipFloatComplex*     tau,
                                                   hipFloatComplex*     C,
                                                   int                  ldc,
                                                   hipFloatComplex*     work,
                                                   int                  lwork,
                                                   int*                 devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZunmtr(hipsolverHandle_t    handle,
                                                   hipsolverSideMode_t  side,
                                                   hipsolverFillMode_t  uplo,
                                                   hipsolverOperation_t trans,
                                                   int                  m,
                                                   int                  n,
                                                   hipDoubleComplex*    A,
                                                   int                  lda,
                                                   hipDoubleComplex*    tau,
                                                   hipDoubleComplex*    C,
                                                   int                  ldc,
                                                   hipDoubleComplex*    work,
                                                   int                  lwork,
                                                   int*                 devInfo);
//! @}

// gebrd
/*! @{
    \brief Computes the size of the workspace required by #hipsolverSgebrd, #hipsolverDgebrd,
    #hipsolverCgebrd, and #hipsolverZgebrd.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix A.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix A.
    @param[out]
    lwork           pointer to int on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in bytes with the rocSOLVER backend, and in number of
                    elements of the matrix type with the cuSOLVER backend.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSgebrd_bufferSize(hipsolverHandle_t handle,
                                                              int               m,
                                                              int               n,
                                                              int*              lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDgebrd_bufferSize(hipsolverHandle_t handle,
                                                              int               m,
                                                              int               n,
                                                              int*              lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCgebrd_bufferSize(hipsolverHandle_t handle,
                                                              int               m,
                                                              int               n,
                                                              int*              lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZgebrd_bufferSize(hipsolverHandle_t handle,
                                                              int               m,
                                                              int               n,
                                                              int*              lwork);
//! @}

/*! @{
    \brief Reduces a general m-by-n matrix A to bidiagonal form B = Q**H * A * P by
    orthogonal/unitary transformations.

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
                    On entry, the matrix A. On exit, the diagonal and superdiagonal (if m >=
                    n) or subdiagonal (if m < n) contain the bidiagonal form B; the remaining
                    elements contain the Householder vectors that define Q and P.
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
                    The Householder scalars associated with Q.
    @param[out]
    taup            pointer to type. Array on the GPU of dimension min(m,n).
                    The Householder scalars associated with P.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead.
    @param[in]
    lwork           int. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In bytes
                    with the rocSOLVER backend, and in number of elements of the matrix type
                    with the cuSOLVER backend.
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    The rocSOLVER backend always sets devInfo to 0, as the rocSOLVER function
                    it calls has no info argument; invalid arguments are reported through the
                    returned status.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSgebrd(hipsolverHandle_t handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDgebrd(hipsolverHandle_t handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCgebrd(hipsolverHandle_t handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZgebrd(hipsolverHandle_t handle,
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
    \brief Computes the size of the workspace required by #hipsolverSSgels, #hipsolverDDgels,
    #hipsolverCCgels, and #hipsolverZZgels.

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
                    The number of right-hand sides (columns of B).
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[in]
    B               pointer to type. Array on the GPU of dimension ldb*nrhs.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    ldb             int. ldb >= max(m,n).
                    Specifies the leading dimension of B.
    @param[in]
    X               pointer to type. Array on the GPU of dimension ldx*nrhs.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    ldx             int. ldx >= n.
                    Specifies the leading dimension of X.
    @param[out]
    lwork           pointer to size_t on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in bytes.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSSgels_bufferSize(hipsolverHandle_t handle,
                                                              int               m,
                                                              int               n,
                                                              int               nrhs,
                                                              float*            A,
                                                              int               lda,
                                                              float*            B,
                                                              int               ldb,
                                                              float*            X,
                                                              int               ldx,
                                                              size_t*           lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDDgels_bufferSize(hipsolverHandle_t handle,
                                                              int               m,
                                                              int               n,
                                                              int               nrhs,
                                                              double*           A,
                                                              int               lda,
                                                              double*           B,
                                                              int               ldb,
                                                              double*           X,
                                                              int               ldx,
                                                              size_t*           lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCCgels_bufferSize(hipsolverHandle_t handle,
                                                              int               m,
                                                              int               n,
                                                              int               nrhs,
                                                              hipFloatComplex*  A,
                                                              int               lda,
                                                              hipFloatComplex*  B,
                                                              int               ldb,
                                                              hipFloatComplex*  X,
                                                              int               ldx,
                                                              size_t*           lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZZgels_bufferSize(hipsolverHandle_t handle,
                                                              int               m,
                                                              int               n,
                                                              int               nrhs,
                                                              hipDoubleComplex* A,
                                                              int               lda,
                                                              hipDoubleComplex* B,
                                                              int               ldb,
                                                              hipDoubleComplex* X,
                                                              int               ldx,
                                                              size_t*           lwork);
//! @}

/*! @{
    \brief Solves the overdetermined (or underdetermined) linear system A*X = B in the least-
    squares sense, using the QR (or LQ) factorization of the full-rank m-by-n matrix A.

    \details
    With the rocSOLVER backend, X may be the same array as B (with ldx = ldb); the solution
    then overwrites B and no internal copies are needed.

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
                    The number of right-hand sides (columns of B).
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the matrix A. With the rocSOLVER backend, on exit, its QR (or
                    LQ) factorization.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[inout]
    B               pointer to type. Array on the GPU of dimension ldb*nrhs.
                    The right-hand side matrix B. With the rocSOLVER backend, B is restored on
                    exit unless X = B.
    @param[in]
    ldb             int. ldb >= max(m,n).
                    Specifies the leading dimension of B.
    @param[out]
    X               pointer to type. Array on the GPU of dimension ldx*nrhs.
                    The n-by-nrhs solution matrix X.
    @param[in]
    ldx             int. ldx >= n.
                    Specifies the leading dimension of X.
    @param[inout]
    work            pointer to void. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead.
    @param[in]
    lwork           size_t. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In bytes.
    @param[out]
    niters          pointer to an int on the host.
                    The number of iterative refinement iterations (cuSOLVER backend). Not
                    referenced by the rocSOLVER backend, which does not implement iterative
                    refinement.
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit. If devInfo = i > 0, A is rank deficient
                    and the solution could not be computed (the i-th diagonal element of its
                    triangular factor is zero).
                    With the rocSOLVER backend, invalid arguments are reported only through
                    the returned status, never through devInfo.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSSgels(hipsolverHandle_t handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDDgels(hipsolverHandle_t handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCCgels(hipsolverHandle_t handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZZgels(hipsolverHandle_t handle,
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

// gels_batched
/*! @{
    \brief Computes the size of the workspace required by #hipsolverSgelsBatched,
    #hipsolverDgelsBatched, #hipsolverCgelsBatched, and #hipsolverZgelsBatched.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    trans           hipsolverOperation_t.
                    Specifies the form of the systems of equations: A_l (HIPSOLVER_OP_N) or
                    its transpose/conjugate transpose (HIPSOLVER_OP_T/HIPSOLVER_OP_C).
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix A.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix A.
    @param[in]
    nrhs            int. nrhs >= 0.
                    The number of right-hand sides (columns of B).
    @param[in]
    A               array of pointers to type on the GPU. Each pointer points to an array on
                    the GPU of dimension lda*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[in]
    C               array of pointers to type on the GPU. Each pointer points to an array on
                    the GPU of dimension ldc*nrhs.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    ldc             int. ldc >= max(m,n).
                    Specifies the leading dimension of C_l.
    @param[out]
    lwork           pointer to size_t on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in bytes with the rocSOLVER backend. The cuSOLVER
                    backend returns 0, as the corresponding cuBLAS function takes no
                    workspace.
    @param[in]
    batch_count     int. batch_count >= 0.
                    The number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSgelsBatched_bufferSize(hipsolverHandle_t    handle,
                                                                    hipsolverOperation_t trans,
                                                                    int                  m,
                                                                    int                  n,
                                                                    int                  nrhs,
                                                                    float*               A[],
                                                                    int                  lda,
                                                                    float*               C[],
                                                                    int                  ldc,
                                                                    size_t*              lwork,
                                                                    int batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDgelsBatched_bufferSize(hipsolverHandle_t    handle,
                                                                    hipsolverOperation_t trans,
                                                                    int                  m,
                                                                    int                  n,
                                                                    int                  nrhs,
                                                                    double*              A[],
                                                                    int                  lda,
                                                                    double*              C[],
                                                                    int                  ldc,
                                                                    size_t*              lwork,
                                                                    int batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCgelsBatched_bufferSize(hipsolverHandle_t    handle,
                                                                    hipsolverOperation_t trans,
                                                                    int                  m,
                                                                    int                  n,
                                                                    int                  nrhs,
                                                                    hipFloatComplex*     A[],
                                                                    int                  lda,
                                                                    hipFloatComplex*     C[],
                                                                    int                  ldc,
                                                                    size_t*              lwork,
                                                                    int batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZgelsBatched_bufferSize(hipsolverHandle_t    handle,
                                                                    hipsolverOperation_t trans,
                                                                    int                  m,
                                                                    int                  n,
                                                                    int                  nrhs,
                                                                    hipDoubleComplex*    A[],
                                                                    int                  lda,
                                                                    hipDoubleComplex*    C[],
                                                                    int                  ldc,
                                                                    size_t*              lwork,
                                                                    int batch_count);
//! @}

/*! @{
    \brief Solves a batch of overdetermined (or underdetermined) linear systems A_l*X_l = C_l in
    the least-squares sense, using the QR (or LQ) factorization of the full-rank m-by-n
    matrices A_l.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    trans           hipsolverOperation_t.
                    Specifies the form of the systems of equations: A_l (HIPSOLVER_OP_N) or
                    its transpose/conjugate transpose (HIPSOLVER_OP_T/HIPSOLVER_OP_C).
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix A.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix A.
    @param[in]
    nrhs            int. nrhs >= 0.
                    The number of right-hand sides (columns of B).
    @param[inout]
    A               array of pointers to type on the GPU. Each pointer points to an array on
                    the GPU of dimension lda*n.
                    On entry, the matrices A_l. On exit, their QR (or LQ) factorizations.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[inout]
    C               array of pointers to type on the GPU. Each pointer points to an array on
                    the GPU of dimension ldc*nrhs.
                    On entry, the right-hand side matrices C_l. On exit, the solution matrices
                    X_l.
    @param[in]
    ldc             int. ldc >= max(m,n).
                    Specifies the leading dimension of C_l.
    @param[inout]
    work            pointer to void. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead. Not referenced by the cuSOLVER backend.
    @param[in]
    lwork           size_t. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In bytes.
                    Not referenced by the cuSOLVER backend.
    @param[out]
    hInfo           pointer to an int on the host.
                    If hInfo = 0, the arguments are valid. If hInfo = -i, the i-th argument
                    (not counting handle) has an illegal value.
    @param[out]
    devInfo         pointer to int. Array of batch_count integers on the GPU.
                    If devInfo[l] = 0, successful exit for A_l. If devInfo[l] = i > 0, A_l is
                    rank deficient and its solution could not be computed.
    @param[in]
    batch_count     int. batch_count >= 0.
                    The number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSgelsBatched(hipsolverHandle_t    handle,
                                                         hipsolverOperation_t trans,
                                                         int                  m,
                                                         int                  n,
                                                         int                  nrhs,
                                                         float*               A[],
                                                         int                  lda,
                                                         float*               C[],
                                                         int                  ldc,
                                                         void*                work,
                                                         size_t               lwork,
                                                         int*                 hInfo,
                                                         int*                 devInfo,
                                                         int                  batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDgelsBatched(hipsolverHandle_t    handle,
                                                         hipsolverOperation_t trans,
                                                         int                  m,
                                                         int                  n,
                                                         int                  nrhs,
                                                         double*              A[],
                                                         int                  lda,
                                                         double*              C[],
                                                         int                  ldc,
                                                         void*                work,
                                                         size_t               lwork,
                                                         int*                 hInfo,
                                                         int*                 devInfo,
                                                         int                  batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCgelsBatched(hipsolverHandle_t    handle,
                                                         hipsolverOperation_t trans,
                                                         int                  m,
                                                         int                  n,
                                                         int                  nrhs,
                                                         hipFloatComplex*     A[],
                                                         int                  lda,
                                                         hipFloatComplex*     C[],
                                                         int                  ldc,
                                                         void*                work,
                                                         size_t               lwork,
                                                         int*                 hInfo,
                                                         int*                 devInfo,
                                                         int                  batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZgelsBatched(hipsolverHandle_t    handle,
                                                         hipsolverOperation_t trans,
                                                         int                  m,
                                                         int                  n,
                                                         int                  nrhs,
                                                         hipDoubleComplex*    A[],
                                                         int                  lda,
                                                         hipDoubleComplex*    C[],
                                                         int                  ldc,
                                                         void*                work,
                                                         size_t               lwork,
                                                         int*                 hInfo,
                                                         int*                 devInfo,
                                                         int                  batch_count);
//! @}

// geqrf
/*! @{
    \brief Computes the size of the workspace required by #hipsolverSgeqrf, #hipsolverDgeqrf,
    #hipsolverCgeqrf, and #hipsolverZgeqrf.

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
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[out]
    lwork           pointer to int on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in bytes with the rocSOLVER backend, and in number of
                    elements of the matrix type with the cuSOLVER backend.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSgeqrf_bufferSize(
    hipsolverHandle_t handle, int m, int n, float* A, int lda, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDgeqrf_bufferSize(
    hipsolverHandle_t handle, int m, int n, double* A, int lda, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCgeqrf_bufferSize(
    hipsolverHandle_t handle, int m, int n, hipFloatComplex* A, int lda, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZgeqrf_bufferSize(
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
                    On entry, the matrix A. On exit, the elements on and above the diagonal
                    contain the factor R; the elements below the diagonal are the Householder
                    vectors.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[out]
    tau             pointer to type. Array on the GPU of dimension min(m,n).
                    The Householder scalars.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead.
    @param[in]
    lwork           int. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In bytes
                    with the rocSOLVER backend, and in number of elements of the matrix type
                    with the cuSOLVER backend.
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    The rocSOLVER backend always sets devInfo to 0, as the rocSOLVER function
                    it calls has no info argument; invalid arguments are reported through the
                    returned status.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSgeqrf(hipsolverHandle_t handle,
                                                   int               m,
                                                   int               n,
                                                   float*            A,
                                                   int               lda,
                                                   float*            tau,
                                                   float*            work,
                                                   int               lwork,
                                                   int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDgeqrf(hipsolverHandle_t handle,
                                                   int               m,
                                                   int               n,
                                                   double*           A,
                                                   int               lda,
                                                   double*           tau,
                                                   double*           work,
                                                   int               lwork,
                                                   int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCgeqrf(hipsolverHandle_t handle,
                                                   int               m,
                                                   int               n,
                                                   hipFloatComplex*  A,
                                                   int               lda,
                                                   hipFloatComplex*  tau,
                                                   hipFloatComplex*  work,
                                                   int               lwork,
                                                   int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZgeqrf(hipsolverHandle_t handle,
                                                   int               m,
                                                   int               n,
                                                   hipDoubleComplex* A,
                                                   int               lda,
                                                   hipDoubleComplex* tau,
                                                   hipDoubleComplex* work,
                                                   int               lwork,
                                                   int*              devInfo);
//! @}

// geqrfBatched
/*! @{
    \brief Computes the size of the workspace required by #hipsolverSgeqrfBatched,
    #hipsolverDgeqrfBatched, #hipsolverCgeqrfBatched, and #hipsolverZgeqrfBatched.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix A.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix A.
    @param[in]
    A               array of pointers to type on the GPU. Each pointer points to an array on
                    the GPU of dimension lda*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[out]
    lwork           pointer to size_t on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in bytes with the rocSOLVER backend. The cuSOLVER
                    backend returns 0, as the corresponding cuBLAS function takes no
                    workspace.
    @param[in]
    batch_count     int. batch_count >= 0.
                    The number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSgeqrfBatched_bufferSize(
    hipsolverHandle_t handle, int m, int n, float* A[], int lda, size_t* lwork, int batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDgeqrfBatched_bufferSize(
    hipsolverHandle_t handle, int m, int n, double* A[], int lda, size_t* lwork, int batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCgeqrfBatched_bufferSize(hipsolverHandle_t handle,
                                                                     int               m,
                                                                     int               n,
                                                                     hipFloatComplex*  A[],
                                                                     int               lda,
                                                                     size_t*           lwork,
                                                                     int               batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZgeqrfBatched_bufferSize(hipsolverHandle_t handle,
                                                                     int               m,
                                                                     int               n,
                                                                     hipDoubleComplex* A[],
                                                                     int               lda,
                                                                     size_t*           lwork,
                                                                     int               batch_count);
//! @}

/*! @{
    \brief Computes the QR factorization of a batch of general m-by-n matrices A_l.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix A.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix A.
    @param[inout]
    A               array of pointers to type on the GPU. Each pointer points to an array on
                    the GPU of dimension lda*n.
                    On entry, the matrices A_l. On exit, the factors R_l and the Householder
                    vectors.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[out]
    tau             array of pointers to type on the GPU. Each pointer points to an array on
                    the GPU of dimension min(m,n).
                    The Householder scalars of each A_l.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead. Not referenced by the cuSOLVER backend.
    @param[in]
    lwork           size_t. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In bytes.
                    Not referenced by the cuSOLVER backend.
    @param[out]
    hInfo           pointer to an int on the host.
                    If hInfo = 0, the arguments are valid. If hInfo = -i, the i-th argument
                    (not counting handle) has an illegal value.
    @param[in]
    batch_count     int. batch_count >= 0.
                    The number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSgeqrfBatched(hipsolverHandle_t handle,
                                                          int               m,
                                                          int               n,
                                                          float*            A[],
                                                          int               lda,
                                                          float*            tau[],
                                                          float*            work,
                                                          size_t            lwork,
                                                          int*              hInfo,
                                                          int               batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDgeqrfBatched(hipsolverHandle_t handle,
                                                          int               m,
                                                          int               n,
                                                          double*           A[],
                                                          int               lda,
                                                          double*           tau[],
                                                          double*           work,
                                                          size_t            lwork,
                                                          int*              hInfo,
                                                          int               batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCgeqrfBatched(hipsolverHandle_t handle,
                                                          int               m,
                                                          int               n,
                                                          hipFloatComplex*  A[],
                                                          int               lda,
                                                          hipFloatComplex*  tau[],
                                                          hipFloatComplex*  work,
                                                          size_t            lwork,
                                                          int*              hInfo,
                                                          int               batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZgeqrfBatched(hipsolverHandle_t handle,
                                                          int               m,
                                                          int               n,
                                                          hipDoubleComplex* A[],
                                                          int               lda,
                                                          hipDoubleComplex* tau[],
                                                          hipDoubleComplex* work,
                                                          size_t            lwork,
                                                          int*              hInfo,
                                                          int               batch_count);
//! @}

// gesv
/*! @{
    \brief Computes the size of the workspace required by #hipsolverSSgesv, #hipsolverDDgesv,
    #hipsolverCCgesv, and #hipsolverZZgesv.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    nrhs            int. nrhs >= 0.
                    The number of right-hand sides (columns of B).
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    devIpiv         pointer to int. Array on the GPU of dimension n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    B               pointer to type. Array on the GPU of dimension ldb*nrhs.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[in]
    X               pointer to type. Array on the GPU of dimension ldx*nrhs.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    ldx             int. ldx >= n.
                    Specifies the leading dimension of X.
    @param[out]
    lwork           pointer to size_t on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in bytes.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSSgesv_bufferSize(hipsolverHandle_t handle,
                                                              int               n,
                                                              int               nrhs,
                                                              float*            A,
                                                              int               lda,
                                                              int*              devIpiv,
                                                              float*            B,
                                                              int               ldb,
                                                              float*            X,
                                                              int               ldx,
                                                              size_t*           lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDDgesv_bufferSize(hipsolverHandle_t handle,
                                                              int               n,
                                                              int               nrhs,
                                                              double*           A,
                                                              int               lda,
                                                              int*              devIpiv,
                                                              double*           B,
                                                              int               ldb,
                                                              double*           X,
                                                              int               ldx,
                                                              size_t*           lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCCgesv_bufferSize(hipsolverHandle_t handle,
                                                              int               n,
                                                              int               nrhs,
                                                              hipFloatComplex*  A,
                                                              int               lda,
                                                              int*              devIpiv,
                                                              hipFloatComplex*  B,
                                                              int               ldb,
                                                              hipFloatComplex*  X,
                                                              int               ldx,
                                                              size_t*           lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZZgesv_bufferSize(hipsolverHandle_t handle,
                                                              int               n,
                                                              int               nrhs,
                                                              hipDoubleComplex* A,
                                                              int               lda,
                                                              int*              devIpiv,
                                                              hipDoubleComplex* B,
                                                              int               ldb,
                                                              hipDoubleComplex* X,
                                                              int               ldx,
                                                              size_t*           lwork);
//! @}

/*! @{
    \brief Solves the linear system A*X = B with a general n-by-n matrix A, using its LU
    factorization with partial pivoting.

    \details
    With the rocSOLVER backend, X may be the same array as B (with ldx = ldb); the solution
    then overwrites B and no internal copies are needed.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    nrhs            int. nrhs >= 0.
                    The number of right-hand sides (columns of B).
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the matrix A. With the rocSOLVER backend, on exit, the factors L
                    and U of its LU factorization.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[out]
    devIpiv         pointer to int. Array on the GPU of dimension n.
                    The pivot indices (1-based) of the LU factorization.
    @param[inout]
    B               pointer to type. Array on the GPU of dimension ldb*nrhs.
                    The right-hand side matrix B. With the rocSOLVER backend, B is not
                    modified unless X = B.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[out]
    X               pointer to type. Array on the GPU of dimension ldx*nrhs.
                    The solution matrix X.
    @param[in]
    ldx             int. ldx >= n.
                    Specifies the leading dimension of X.
    @param[inout]
    work            pointer to void. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead.
    @param[in]
    lwork           size_t. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In bytes.
    @param[out]
    niters          pointer to an int on the host.
                    The number of iterative refinement iterations (cuSOLVER backend). Not
                    referenced by the rocSOLVER backend, which does not implement iterative
                    refinement.
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit. If devInfo = i > 0, U is singular and the
                    solution could not be computed; U[i,i] is the first zero pivot.
                    With the rocSOLVER backend, invalid arguments are reported only through
                    the returned status, never through devInfo.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSSgesv(hipsolverHandle_t handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDDgesv(hipsolverHandle_t handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCCgesv(hipsolverHandle_t handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZZgesv(hipsolverHandle_t handle,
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
    \brief Computes the size of the workspace required by #hipsolverSgesvd, #hipsolverDgesvd,
    #hipsolverCgesvd, and #hipsolverZgesvd.

    \details
    jobu and jobv are not used by the cuSOLVER backend.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    jobu            signed char.
                    Specifies how the left singular vectors are computed: 'A' (all m columns
                    of U), 'S' (the first min(m,n) columns of U), 'O' (the first min(m,n)
                    columns overwrite A), or 'N' (none). jobu and jobv cannot both be 'O'.
    @param[in]
    jobv            signed char.
                    Specifies how the right singular vectors are computed: 'A' (all n rows of
                    V**H), 'S' (the first min(m,n) rows of V**H), 'O' (the first min(m,n) rows
                    overwrite A), or 'N' (none).
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix A.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix A.
    @param[out]
    lwork           pointer to int on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in number of elements of the matrix type. With the
                    rocSOLVER backend, it is given in bytes instead if the environment
                    variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSgesvd_bufferSize(
    hipsolverHandle_t handle, signed char jobu, signed char jobv, int m, int n, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDgesvd_bufferSize(
    hipsolverHandle_t handle, signed char jobu, signed char jobv, int m, int n, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCgesvd_bufferSize(
    hipsolverHandle_t handle, signed char jobu, signed char jobv, int m, int n, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZgesvd_bufferSize(
    hipsolverHandle_t handle, signed char jobu, signed char jobv, int m, int n, int* lwork);
//! @}

/*! @{
    \brief Computes the singular values and, optionally, the singular vectors of a general m-by-n
    matrix A.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    jobu            signed char.
                    Specifies how the left singular vectors are computed: 'A' (all m columns
                    of U), 'S' (the first min(m,n) columns of U), 'O' (the first min(m,n)
                    columns overwrite A), or 'N' (none). jobu and jobv cannot both be 'O'.
    @param[in]
    jobv            signed char.
                    Specifies how the right singular vectors are computed: 'A' (all n rows of
                    V**H), 'S' (the first min(m,n) rows of V**H), 'O' (the first min(m,n) rows
                    overwrite A), or 'N' (none).
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix A.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the matrix A. On exit, if jobu or jobv is 'O', the first columns
                    or rows contain the singular vectors; otherwise, the contents of A are
                    destroyed.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[out]
    S               pointer to real type. Array on the GPU of dimension min(m,n).
                    The singular values of A in decreasing order.
    @param[out]
    U               pointer to type. Array on the GPU of dimension ldu*m if jobu is 'A', or
                    ldu*min(m,n) if jobu is 'S'.
                    The left singular vectors stored as columns. Not referenced if jobu is 'O'
                    or 'N'.
    @param[in]
    ldu             int. ldu >= m if jobu is 'A' or 'S'; ldu >= 1 otherwise.
                    Specifies the leading dimension of U.
    @param[out]
    V               pointer to type. Array on the GPU of dimension ldv*n.
                    The right singular vectors stored as rows (that is, V**H). Not referenced
                    if jobv is 'O' or 'N'.
    @param[in]
    ldv             int. ldv >= n if jobv is 'A'; ldv >= min(m,n) if jobv is 'S'; ldv >= 1
                    otherwise.
                    Specifies the leading dimension of V.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead.
    @param[in]
    lwork           int. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    rwork           pointer to real type. Array on the GPU of dimension min(m,n)-1.
                    On exit, if devInfo > 0, the unconverged superdiagonal elements of an
                    upper bidiagonal matrix whose diagonal is in S. With the rocSOLVER
                    backend, rwork may be null: the first min(m,n) real elements of work are
                    then used instead (the size returned by #hipsolverSgesvd_bufferSize and
                    its variants accounts for them), or internal memory if work is also null.
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit. If devInfo = i > 0, the bidiagonal QR
                    algorithm did not converge; i superdiagonal elements did not converge to
                    zero.
                    With the rocSOLVER backend, invalid arguments are reported only through
                    the returned status, never through devInfo.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSgesvd(hipsolverHandle_t handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDgesvd(hipsolverHandle_t handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCgesvd(hipsolverHandle_t handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZgesvd(hipsolverHandle_t handle,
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
    \brief Computes the size of the workspace required by #hipsolverSgesvdj, #hipsolverDgesvdj,
    #hipsolverCgesvdj, and #hipsolverZgesvdj.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the singular vectors are computed
                    (HIPSOLVER_EIG_MODE_VECTOR) or only the singular values
                    (HIPSOLVER_EIG_MODE_NOVECTOR).
    @param[in]
    econ            int.
                    If econ is nonzero, only the first min(m,n) left and right singular
                    vectors are computed (economy size); otherwise, all of them are computed.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix A.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[in]
    S               pointer to real type. Array on the GPU of dimension min(m,n).
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    U               pointer to type. Array on the GPU of dimension ldu*m, or ldu*min(m,n) if
                    econ is nonzero.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    ldu             int. ldu >= m.
                    Specifies the leading dimension of U.
    @param[in]
    V               pointer to type. Array on the GPU of dimension ldv*n, or ldv*min(m,n) if
                    econ is nonzero.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    ldv             int. ldv >= n.
                    Specifies the leading dimension of V.
    @param[out]
    lwork           pointer to int on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in number of elements of the matrix type. With the
                    rocSOLVER backend, it is given in bytes instead if the environment
                    variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    @param[in]
    params          hipsolverGesvdjInfo_t.
                    The configuration that will be passed to the routine. Its tolerance and
                    maximum number of sweeps are used to compute the size.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSgesvdj_bufferSize(hipsolverHandle_t     handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDgesvdj_bufferSize(hipsolverHandle_t     handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCgesvdj_bufferSize(hipsolverHandle_t      handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZgesvdj_bufferSize(hipsolverHandle_t       handle,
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
    \brief Computes the singular values and, optionally, the singular vectors of a general m-by-n
    matrix A, using the Jacobi method.

    \details
    Unlike gesvd, the right singular vectors are returned as the columns of V (not V**H). With
    the rocSOLVER backend, the singular values are always sorted in decreasing order; the
    sort_eig setting of params is not used.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the singular vectors are computed
                    (HIPSOLVER_EIG_MODE_VECTOR) or only the singular values
                    (HIPSOLVER_EIG_MODE_NOVECTOR).
    @param[in]
    econ            int.
                    If econ is nonzero, only the first min(m,n) left and right singular
                    vectors are computed (economy size); otherwise, all of them are computed.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix A.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the matrix A. On exit, the contents of A are destroyed.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[out]
    S               pointer to real type. Array on the GPU of dimension min(m,n).
                    The singular values of A in decreasing order.
    @param[out]
    U               pointer to type. Array on the GPU of dimension ldu*m, or ldu*min(m,n) if
                    econ is nonzero.
                    The left singular vectors stored as columns. Not referenced if jobz is
                    HIPSOLVER_EIG_MODE_NOVECTOR.
    @param[in]
    ldu             int. ldu >= m.
                    Specifies the leading dimension of U.
    @param[out]
    V               pointer to type. Array on the GPU of dimension ldv*n, or ldv*min(m,n) if
                    econ is nonzero.
                    The right singular vectors stored as columns. Not referenced if jobz is
                    HIPSOLVER_EIG_MODE_NOVECTOR.
    @param[in]
    ldv             int. ldv >= n.
                    Specifies the leading dimension of V.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead.
    @param[in]
    lwork           int. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit. With the rocSOLVER backend, devInfo = 1
                    if the algorithm did not converge.
                    With the rocSOLVER backend, invalid arguments are reported only through
                    the returned status, never through devInfo.
    @param[inout]
    params          hipsolverGesvdjInfo_t.
                    The configuration created with #hipsolverCreateGesvdjInfo (tolerance and
                    maximum number of sweeps). On exit, it holds the residual and the number
                    of executed sweeps, retrievable with the Get functions.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSgesvdj(hipsolverHandle_t     handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDgesvdj(hipsolverHandle_t     handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCgesvdj(hipsolverHandle_t     handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZgesvdj(hipsolverHandle_t     handle,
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
    \brief Computes the size of the workspace required by #hipsolverSgesvdjBatched,
    #hipsolverDgesvdjBatched, #hipsolverCgesvdjBatched, and #hipsolverZgesvdjBatched.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the singular vectors are computed
                    (HIPSOLVER_EIG_MODE_VECTOR) or only the singular values
                    (HIPSOLVER_EIG_MODE_NOVECTOR).
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix A.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n*batch_count.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[in]
    S               pointer to real type. Array on the GPU of dimension min(m,n)*batch_count.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    U               pointer to type. Array on the GPU of dimension ldu*m*batch_count.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    ldu             int. ldu >= m.
                    Specifies the leading dimension of U_l.
    @param[in]
    V               pointer to type. Array on the GPU of dimension ldv*n*batch_count.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    ldv             int. ldv >= n.
                    Specifies the leading dimension of V_l.
    @param[out]
    lwork           pointer to int on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in number of elements of the matrix type. With the
                    rocSOLVER backend, it is given in bytes instead if the environment
                    variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    @param[in]
    params          hipsolverGesvdjInfo_t.
                    The configuration that will be passed to the routine. Its tolerance and
                    maximum number of sweeps are used to compute the size.
    @param[in]
    batch_count     int. batch_count >= 0.
                    The number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSgesvdjBatched_bufferSize(hipsolverHandle_t     handle,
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
                                                                      int batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDgesvdjBatched_bufferSize(hipsolverHandle_t     handle,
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
                                                                      int batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCgesvdjBatched_bufferSize(hipsolverHandle_t      handle,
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
                                                                      int batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZgesvdjBatched_bufferSize(hipsolverHandle_t  handle,
                                                                      hipsolverEigMode_t jobz,
                                                                      int                m,
                                                                      int                n,
                                                                      const hipDoubleComplex* A,
                                                                      int                     lda,
                                                                      const double*           S,
                                                                      const hipDoubleComplex* U,
                                                                      int                     ldu,
                                                                      const hipDoubleComplex* V,
                                                                      int                     ldv,
                                                                      int*                    lwork,
                                                                      hipsolverGesvdjInfo_t params,
                                                                      int batch_count);
//! @}

/*! @{
    \brief Computes the singular values and, optionally, the singular vectors of a batch of
    general m-by-n matrices A_l, using the Jacobi method.

    \details
    The matrices are stored contiguously: A_l starts at A + l*lda*n, S_l at S + l*min(m,n),
    U_l at U + l*ldu*m, and V_l at V + l*ldv*n. The right singular vectors are returned as the
    columns of V_l (not V_l**H). With the rocSOLVER backend, the singular values are always
    sorted in decreasing order; the sort_eig setting of params is not used.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the singular vectors are computed
                    (HIPSOLVER_EIG_MODE_VECTOR) or only the singular values
                    (HIPSOLVER_EIG_MODE_NOVECTOR).
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrix A.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n*batch_count.
                    On entry, the matrices A_l. On exit, their contents are destroyed.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[out]
    S               pointer to real type. Array on the GPU of dimension min(m,n)*batch_count.
                    The singular values of each A_l in decreasing order.
    @param[out]
    U               pointer to type. Array on the GPU of dimension ldu*m*batch_count.
                    The left singular vectors of each A_l stored as columns. Not referenced if
                    jobz is HIPSOLVER_EIG_MODE_NOVECTOR.
    @param[in]
    ldu             int. ldu >= m.
                    Specifies the leading dimension of U_l.
    @param[out]
    V               pointer to type. Array on the GPU of dimension ldv*n*batch_count.
                    The right singular vectors of each A_l stored as columns. Not referenced
                    if jobz is HIPSOLVER_EIG_MODE_NOVECTOR.
    @param[in]
    ldv             int. ldv >= n.
                    Specifies the leading dimension of V_l.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead.
    @param[in]
    lwork           int. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to int. Array of batch_count integers on the GPU.
                    If devInfo[l] = 0, successful exit for A_l. With the rocSOLVER backend,
                    devInfo[l] = 1 if the algorithm did not converge for A_l.
    @param[inout]
    params          hipsolverGesvdjInfo_t.
                    The configuration created with #hipsolverCreateGesvdjInfo (tolerance and
                    maximum number of sweeps). On exit, it holds the residual and the number
                    of executed sweeps, which cannot be retrieved for batched functions: with
                    the rocSOLVER backend, the Get functions return
                    HIPSOLVER_STATUS_NOT_SUPPORTED.
    @param[in]
    batch_count     int. batch_count >= 0.
                    The number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSgesvdjBatched(hipsolverHandle_t     handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDgesvdjBatched(hipsolverHandle_t     handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCgesvdjBatched(hipsolverHandle_t     handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZgesvdjBatched(hipsolverHandle_t     handle,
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

// getrf
/*! @{
    \brief Computes the size of the workspace required by #hipsolverSgetrf, #hipsolverDgetrf,
    #hipsolverCgetrf, and #hipsolverZgetrf.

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
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[out]
    lwork           pointer to int on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in bytes with the rocSOLVER backend, and in number of
                    elements of the matrix type with the cuSOLVER backend.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSgetrf_bufferSize(
    hipsolverHandle_t handle, int m, int n, float* A, int lda, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDgetrf_bufferSize(
    hipsolverHandle_t handle, int m, int n, double* A, int lda, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCgetrf_bufferSize(
    hipsolverHandle_t handle, int m, int n, hipFloatComplex* A, int lda, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZgetrf_bufferSize(
    hipsolverHandle_t handle, int m, int n, hipDoubleComplex* A, int lda, int* lwork);
//! @}

/*! @{
    \brief Computes the LU factorization A = P*L*U of a general m-by-n matrix A, with partial
    pivoting (or without pivoting if devIpiv is null).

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
                    On entry, the matrix A. On exit, the factors L and U; the unit diagonal
                    elements of L are not stored.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead.
    @param[in]
    lwork           int. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In bytes.
                    Not referenced by the cuSOLVER backend.
    @param[out]
    devIpiv         pointer to int. Array on the GPU of dimension min(m,n).
                    The pivot indices (1-based): row i was interchanged with row devIpiv[i].
                    If devIpiv is null, the factorization is computed without pivoting.
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit. If devInfo = i > 0, U is singular; U[i,i]
                    is the first zero pivot.
                    With the rocSOLVER backend, invalid arguments are reported only through
                    the returned status, never through devInfo.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSgetrf(hipsolverHandle_t handle,
                                                   int               m,
                                                   int               n,
                                                   float*            A,
                                                   int               lda,
                                                   float*            work,
                                                   int               lwork,
                                                   int*              devIpiv,
                                                   int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDgetrf(hipsolverHandle_t handle,
                                                   int               m,
                                                   int               n,
                                                   double*           A,
                                                   int               lda,
                                                   double*           work,
                                                   int               lwork,
                                                   int*              devIpiv,
                                                   int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCgetrf(hipsolverHandle_t handle,
                                                   int               m,
                                                   int               n,
                                                   hipFloatComplex*  A,
                                                   int               lda,
                                                   hipFloatComplex*  work,
                                                   int               lwork,
                                                   int*              devIpiv,
                                                   int*              devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZgetrf(hipsolverHandle_t handle,
                                                   int               m,
                                                   int               n,
                                                   hipDoubleComplex* A,
                                                   int               lda,
                                                   hipDoubleComplex* work,
                                                   int               lwork,
                                                   int*              devIpiv,
                                                   int*              devInfo);
//! @}

// getrfBatched
/*! @{
    \brief Computes the size of the workspace required by #hipsolverSgetrfBatched,
    #hipsolverDgetrfBatched, #hipsolverCgetrfBatched, and #hipsolverZgetrfBatched.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrices A_l. The cuSOLVER backend requires m =
                    n.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrices A_l.
    @param[in]
    A               array of pointers to type on the GPU. Each pointer points to an array on
                    the GPU of dimension lda*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[in]
    strideP         int. strideP >= min(m,n).
                    Stride from the start of one pivot vector to the next. The cuSOLVER
                    backend requires strideP = n when devIpiv is not null.
    @param[out]
    lwork           pointer to size_t on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in bytes with the rocSOLVER backend. The cuSOLVER
                    backend returns 0, as the corresponding cuBLAS function takes no
                    workspace.
    @param[in]
    batch_count     int. batch_count >= 0.
                    The number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSgetrfBatched_bufferSize(hipsolverHandle_t handle,
                                                                     int               m,
                                                                     int               n,
                                                                     float*            A[],
                                                                     int               lda,
                                                                     int               strideP,
                                                                     size_t*           lwork,
                                                                     int               batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDgetrfBatched_bufferSize(hipsolverHandle_t handle,
                                                                     int               m,
                                                                     int               n,
                                                                     double*           A[],
                                                                     int               lda,
                                                                     int               strideP,
                                                                     size_t*           lwork,
                                                                     int               batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCgetrfBatched_bufferSize(hipsolverHandle_t handle,
                                                                     int               m,
                                                                     int               n,
                                                                     hipFloatComplex*  A[],
                                                                     int               lda,
                                                                     int               strideP,
                                                                     size_t*           lwork,
                                                                     int               batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZgetrfBatched_bufferSize(hipsolverHandle_t handle,
                                                                     int               m,
                                                                     int               n,
                                                                     hipDoubleComplex* A[],
                                                                     int               lda,
                                                                     int               strideP,
                                                                     size_t*           lwork,
                                                                     int               batch_count);
//! @}

/*! @{
    \brief Computes the LU factorization of a batch of general m-by-n matrices A_l, with partial
    pivoting (or without pivoting if devIpiv is null).

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    m               int. m >= 0.
                    The number of rows of the matrices A_l. The cuSOLVER backend requires m =
                    n.
    @param[in]
    n               int. n >= 0.
                    The number of columns of the matrices A_l.
    @param[inout]
    A               array of pointers to type on the GPU. Each pointer points to an array on
                    the GPU of dimension lda*n.
                    On entry, the matrices A_l. On exit, the factors L_l and U_l; the unit
                    diagonal elements of L_l are not stored.
    @param[in]
    lda             int. lda >= m.
                    Specifies the leading dimension of A.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead. Not referenced by the cuSOLVER backend.
    @param[in]
    lwork           size_t. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In bytes.
                    Not referenced by the cuSOLVER backend.
    @param[out]
    devIpiv         pointer to int. Array on the GPU of dimension strideP*batch_count.
                    The pivot indices (1-based) of each factorization, stored with stride
                    strideP. If devIpiv is null, the factorizations are computed without
                    pivoting.
    @param[in]
    strideP         int. strideP >= min(m,n).
                    Stride from the start of one pivot vector to the next. The cuSOLVER
                    backend requires strideP = n when devIpiv is not null.
    @param[out]
    devInfo         pointer to int. Array of batch_count integers on the GPU.
                    If devInfo[l] = 0, successful exit for A_l. If devInfo[l] = i > 0, U_l is
                    singular; U_l[i,i] is the first zero pivot.
    @param[in]
    batch_count     int. batch_count >= 0.
                    The number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSgetrfBatched(hipsolverHandle_t handle,
                                                          int               m,
                                                          int               n,
                                                          float*            A[],
                                                          int               lda,
                                                          float*            work,
                                                          size_t            lwork,
                                                          int*              devIpiv,
                                                          int               strideP,
                                                          int*              devInfo,
                                                          int               batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDgetrfBatched(hipsolverHandle_t handle,
                                                          int               m,
                                                          int               n,
                                                          double*           A[],
                                                          int               lda,
                                                          double*           work,
                                                          size_t            lwork,
                                                          int*              devIpiv,
                                                          int               strideP,
                                                          int*              devInfo,
                                                          int               batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCgetrfBatched(hipsolverHandle_t handle,
                                                          int               m,
                                                          int               n,
                                                          hipFloatComplex*  A[],
                                                          int               lda,
                                                          hipFloatComplex*  work,
                                                          size_t            lwork,
                                                          int*              devIpiv,
                                                          int               strideP,
                                                          int*              devInfo,
                                                          int               batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZgetrfBatched(hipsolverHandle_t handle,
                                                          int               m,
                                                          int               n,
                                                          hipDoubleComplex* A[],
                                                          int               lda,
                                                          hipDoubleComplex* work,
                                                          size_t            lwork,
                                                          int*              devIpiv,
                                                          int               strideP,
                                                          int*              devInfo,
                                                          int               batch_count);
//! @}

// getriBatched
/*! @{
    \brief Computes the size of the workspace required by #hipsolverSgetriBatched,
    #hipsolverDgetriBatched, #hipsolverCgetriBatched, and #hipsolverZgetriBatched.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrices A_l.
    @param[in]
    A               array of pointers to type on the GPU. Each pointer points to an array on
                    the GPU of dimension lda*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    devIpiv         pointer to int. Array on the GPU of dimension strideP*batch_count.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    strideP         int. strideP >= n.
                    Stride from the start of one pivot vector to the next. The cuSOLVER
                    backend requires strideP = n when devIpiv is not null.
    @param[in]
    C               array of pointers to type on the GPU. Each pointer points to an array on
                    the GPU of dimension ldc*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    ldc             int. ldc >= n.
                    Specifies the leading dimension of C_l.
    @param[out]
    lwork           pointer to size_t on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in bytes with the rocSOLVER backend. The cuSOLVER
                    backend returns 0, as the corresponding cuBLAS function takes no
                    workspace.
    @param[in]
    batch_count     int. batch_count >= 0.
                    The number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSgetriBatched_bufferSize(hipsolverHandle_t handle,
                                                                     int               n,
                                                                     float*            A[],
                                                                     int               lda,
                                                                     int*              devIpiv,
                                                                     int               strideP,
                                                                     float*            C[],
                                                                     int               ldc,
                                                                     size_t*           lwork,
                                                                     int               batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDgetriBatched_bufferSize(hipsolverHandle_t handle,
                                                                     int               n,
                                                                     double*           A[],
                                                                     int               lda,
                                                                     int*              devIpiv,
                                                                     int               strideP,
                                                                     double*           C[],
                                                                     int               ldc,
                                                                     size_t*           lwork,
                                                                     int               batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCgetriBatched_bufferSize(hipsolverHandle_t handle,
                                                                     int               n,
                                                                     hipFloatComplex*  A[],
                                                                     int               lda,
                                                                     int*              devIpiv,
                                                                     int               strideP,
                                                                     hipFloatComplex*  C[],
                                                                     int               ldc,
                                                                     size_t*           lwork,
                                                                     int               batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZgetriBatched_bufferSize(hipsolverHandle_t handle,
                                                                     int               n,
                                                                     hipDoubleComplex* A[],
                                                                     int               lda,
                                                                     int*              devIpiv,
                                                                     int               strideP,
                                                                     hipDoubleComplex* C[],
                                                                     int               ldc,
                                                                     size_t*           lwork,
                                                                     int               batch_count);
//! @}

/*! @{
    \brief Computes the inverses C_l of a batch of general n-by-n matrices A_l, using the LU
    factorizations computed by getrfBatched.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrices A_l.
    @param[in]
    A               array of pointers to type on the GPU. Each pointer points to an array on
                    the GPU of dimension lda*n.
                    The factors L_l and U_l of the factorizations returned by getrfBatched.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    devIpiv         pointer to int. Array on the GPU of dimension strideP*batch_count.
                    The pivot indices returned by getrfBatched. If devIpiv is null, the
                    factorizations are assumed to have been computed without pivoting.
    @param[in]
    strideP         int. strideP >= n.
                    Stride from the start of one pivot vector to the next. The cuSOLVER
                    backend requires strideP = n when devIpiv is not null.
    @param[out]
    C               array of pointers to type on the GPU. Each pointer points to an array on
                    the GPU of dimension ldc*n.
                    If devInfo[l] = 0, the inverse of A_l; otherwise undefined.
    @param[in]
    ldc             int. ldc >= n.
                    Specifies the leading dimension of C_l.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead. Not referenced by the cuSOLVER backend.
    @param[in]
    lwork           size_t. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In bytes.
                    Not referenced by the cuSOLVER backend.
    @param[out]
    devInfo         pointer to int. Array of batch_count integers on the GPU.
                    If devInfo[l] = 0, successful exit for A_l. If devInfo[l] = i > 0, U_l is
                    singular; U_l[i,i] is the first zero pivot.
    @param[in]
    batch_count     int. batch_count >= 0.
                    The number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSgetriBatched(hipsolverHandle_t handle,
                                                          int               n,
                                                          float*            A[],
                                                          int               lda,
                                                          int*              devIpiv,
                                                          int               strideP,
                                                          float*            C[],
                                                          int               ldc,
                                                          float*            work,
                                                          size_t            lwork,
                                                          int*              devInfo,
                                                          int               batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDgetriBatched(hipsolverHandle_t handle,
                                                          int               n,
                                                          double*           A[],
                                                          int               lda,
                                                          int*              devIpiv,
                                                          int               strideP,
                                                          double*           C[],
                                                          int               ldc,
                                                          double*           work,
                                                          size_t            lwork,
                                                          int*              devInfo,
                                                          int               batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCgetriBatched(hipsolverHandle_t handle,
                                                          int               n,
                                                          hipFloatComplex*  A[],
                                                          int               lda,
                                                          int*              devIpiv,
                                                          int               strideP,
                                                          hipFloatComplex*  C[],
                                                          int               ldc,
                                                          hipFloatComplex*  work,
                                                          size_t            lwork,
                                                          int*              devInfo,
                                                          int               batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZgetriBatched(hipsolverHandle_t handle,
                                                          int               n,
                                                          hipDoubleComplex* A[],
                                                          int               lda,
                                                          int*              devIpiv,
                                                          int               strideP,
                                                          hipDoubleComplex* C[],
                                                          int               ldc,
                                                          hipDoubleComplex* work,
                                                          size_t            lwork,
                                                          int*              devInfo,
                                                          int               batch_count);
//! @}

// getrs
/*! @{
    \brief Computes the size of the workspace required by #hipsolverSgetrs, #hipsolverDgetrs,
    #hipsolverCgetrs, and #hipsolverZgetrs.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    trans           hipsolverOperation_t.
                    Specifies whether the system is solved with A (HIPSOLVER_OP_N), its
                    transpose (HIPSOLVER_OP_T), or its conjugate transpose (HIPSOLVER_OP_C).
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    nrhs            int. nrhs >= 0.
                    The number of right-hand sides (columns of B).
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    devIpiv         pointer to int. Array on the GPU of dimension n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    B               pointer to type. Array on the GPU of dimension ldb*nrhs.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[out]
    lwork           pointer to int on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in bytes with the rocSOLVER backend. The cuSOLVER
                    backend returns 0, as the corresponding cuSOLVER function takes no
                    workspace.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSgetrs_bufferSize(hipsolverHandle_t    handle,
                                                              hipsolverOperation_t trans,
                                                              int                  n,
                                                              int                  nrhs,
                                                              float*               A,
                                                              int                  lda,
                                                              int*                 devIpiv,
                                                              float*               B,
                                                              int                  ldb,
                                                              int*                 lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDgetrs_bufferSize(hipsolverHandle_t    handle,
                                                              hipsolverOperation_t trans,
                                                              int                  n,
                                                              int                  nrhs,
                                                              double*              A,
                                                              int                  lda,
                                                              int*                 devIpiv,
                                                              double*              B,
                                                              int                  ldb,
                                                              int*                 lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCgetrs_bufferSize(hipsolverHandle_t    handle,
                                                              hipsolverOperation_t trans,
                                                              int                  n,
                                                              int                  nrhs,
                                                              hipFloatComplex*     A,
                                                              int                  lda,
                                                              int*                 devIpiv,
                                                              hipFloatComplex*     B,
                                                              int                  ldb,
                                                              int*                 lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZgetrs_bufferSize(hipsolverHandle_t    handle,
                                                              hipsolverOperation_t trans,
                                                              int                  n,
                                                              int                  nrhs,
                                                              hipDoubleComplex*    A,
                                                              int                  lda,
                                                              int*                 devIpiv,
                                                              hipDoubleComplex*    B,
                                                              int                  ldb,
                                                              int*                 lwork);
//! @}

/*! @{
    \brief Solves a linear system A*X = B, A**T*X = B, or A**H*X = B with a general n-by-n matrix
    A, using the LU factorization computed by getrf.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    trans           hipsolverOperation_t.
                    Specifies whether the system is solved with A (HIPSOLVER_OP_N), its
                    transpose (HIPSOLVER_OP_T), or its conjugate transpose (HIPSOLVER_OP_C).
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    nrhs            int. nrhs >= 0.
                    The number of right-hand sides (columns of B).
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The factors L and U of the factorization returned by getrf.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    devIpiv         pointer to int. Array on the GPU of dimension n.
                    The pivot indices returned by getrf. With the rocSOLVER backend, devIpiv
                    may be null if the factorization was computed without pivoting.
    @param[inout]
    B               pointer to type. Array on the GPU of dimension ldb*nrhs.
                    On entry, the right-hand side matrix B. On exit, the solution matrix X.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead. Not referenced by the cuSOLVER backend.
    @param[in]
    lwork           int. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In bytes.
                    Not referenced by the cuSOLVER backend.
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    The rocSOLVER backend always sets devInfo to 0, as the rocSOLVER function
                    it calls has no info argument; invalid arguments are reported through the
                    returned status.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSgetrs(hipsolverHandle_t    handle,
                                                   hipsolverOperation_t trans,
                                                   int                  n,
                                                   int                  nrhs,
                                                   float*               A,
                                                   int                  lda,
                                                   int*                 devIpiv,
                                                   float*               B,
                                                   int                  ldb,
                                                   float*               work,
                                                   int                  lwork,
                                                   int*                 devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDgetrs(hipsolverHandle_t    handle,
                                                   hipsolverOperation_t trans,
                                                   int                  n,
                                                   int                  nrhs,
                                                   double*              A,
                                                   int                  lda,
                                                   int*                 devIpiv,
                                                   double*              B,
                                                   int                  ldb,
                                                   double*              work,
                                                   int                  lwork,
                                                   int*                 devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCgetrs(hipsolverHandle_t    handle,
                                                   hipsolverOperation_t trans,
                                                   int                  n,
                                                   int                  nrhs,
                                                   hipFloatComplex*     A,
                                                   int                  lda,
                                                   int*                 devIpiv,
                                                   hipFloatComplex*     B,
                                                   int                  ldb,
                                                   hipFloatComplex*     work,
                                                   int                  lwork,
                                                   int*                 devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZgetrs(hipsolverHandle_t    handle,
                                                   hipsolverOperation_t trans,
                                                   int                  n,
                                                   int                  nrhs,
                                                   hipDoubleComplex*    A,
                                                   int                  lda,
                                                   int*                 devIpiv,
                                                   hipDoubleComplex*    B,
                                                   int                  ldb,
                                                   hipDoubleComplex*    work,
                                                   int                  lwork,
                                                   int*                 devInfo);
//! @}

// getrsBatched
/*! @{
    \brief Computes the size of the workspace required by #hipsolverSgetrsBatched,
    #hipsolverDgetrsBatched, #hipsolverCgetrsBatched, and #hipsolverZgetrsBatched.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    trans           hipsolverOperation_t.
                    Specifies whether the system is solved with A (HIPSOLVER_OP_N), its
                    transpose (HIPSOLVER_OP_T), or its conjugate transpose (HIPSOLVER_OP_C).
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    nrhs            int. nrhs >= 0.
                    The number of right-hand sides (columns of B).
    @param[in]
    A               array of pointers to type on the GPU. Each pointer points to an array on
                    the GPU of dimension lda*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    devIpiv         pointer to int. Array on the GPU of dimension strideP*batch_count.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    strideP         int. strideP >= n.
                    Stride from the start of one pivot vector to the next. The cuSOLVER
                    backend requires strideP = n when devIpiv is not null.
    @param[in]
    B               array of pointers to type on the GPU. Each pointer points to an array on
                    the GPU of dimension ldb*nrhs.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[out]
    lwork           pointer to size_t on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in bytes with the rocSOLVER backend. The cuSOLVER
                    backend returns 0, as the corresponding cuBLAS function takes no
                    workspace.
    @param[in]
    batch_count     int. batch_count >= 0.
                    The number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSgetrsBatched_bufferSize(hipsolverHandle_t    handle,
                                                                     hipsolverOperation_t trans,
                                                                     int                  n,
                                                                     int                  nrhs,
                                                                     float*               A[],
                                                                     int                  lda,
                                                                     int*                 devIpiv,
                                                                     int                  strideP,
                                                                     float*               B[],
                                                                     int                  ldb,
                                                                     size_t*              lwork,
                                                                     int batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDgetrsBatched_bufferSize(hipsolverHandle_t    handle,
                                                                     hipsolverOperation_t trans,
                                                                     int                  n,
                                                                     int                  nrhs,
                                                                     double*              A[],
                                                                     int                  lda,
                                                                     int*                 devIpiv,
                                                                     int                  strideP,
                                                                     double*              B[],
                                                                     int                  ldb,
                                                                     size_t*              lwork,
                                                                     int batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCgetrsBatched_bufferSize(hipsolverHandle_t    handle,
                                                                     hipsolverOperation_t trans,
                                                                     int                  n,
                                                                     int                  nrhs,
                                                                     hipFloatComplex*     A[],
                                                                     int                  lda,
                                                                     int*                 devIpiv,
                                                                     int                  strideP,
                                                                     hipFloatComplex*     B[],
                                                                     int                  ldb,
                                                                     size_t*              lwork,
                                                                     int batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZgetrsBatched_bufferSize(hipsolverHandle_t    handle,
                                                                     hipsolverOperation_t trans,
                                                                     int                  n,
                                                                     int                  nrhs,
                                                                     hipDoubleComplex*    A[],
                                                                     int                  lda,
                                                                     int*                 devIpiv,
                                                                     int                  strideP,
                                                                     hipDoubleComplex*    B[],
                                                                     int                  ldb,
                                                                     size_t*              lwork,
                                                                     int batch_count);
//! @}

/*! @{
    \brief Solves a batch of linear systems A_l*X_l = B_l, A_l**T*X_l = B_l, or A_l**H*X_l = B_l
    with general n-by-n matrices A_l, using the LU factorizations computed by
    getrfBatched.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    trans           hipsolverOperation_t.
                    Specifies whether the system is solved with A (HIPSOLVER_OP_N), its
                    transpose (HIPSOLVER_OP_T), or its conjugate transpose (HIPSOLVER_OP_C).
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    nrhs            int. nrhs >= 0.
                    The number of right-hand sides (columns of B).
    @param[in]
    A               array of pointers to type on the GPU. Each pointer points to an array on
                    the GPU of dimension lda*n.
                    The factors L_l and U_l of the factorizations returned by getrfBatched.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    devIpiv         pointer to int. Array on the GPU of dimension strideP*batch_count.
                    The pivot indices returned by getrfBatched. With the rocSOLVER backend,
                    devIpiv may be null if the factorizations were computed without pivoting.
    @param[in]
    strideP         int. strideP >= n.
                    Stride from the start of one pivot vector to the next. The cuSOLVER
                    backend requires strideP = n when devIpiv is not null.
    @param[inout]
    B               array of pointers to type on the GPU. Each pointer points to an array on
                    the GPU of dimension ldb*nrhs.
                    On entry, the right-hand side matrices B_l. On exit, the solution matrices
                    X_l.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead. Not referenced by the cuSOLVER backend.
    @param[in]
    lwork           size_t. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In bytes.
                    Not referenced by the cuSOLVER backend.
    @param[out]
    hInfo           pointer to an int on the host.
                    If hInfo = 0, the arguments are valid. If hInfo = -i, the i-th argument
                    (not counting handle) has an illegal value.
    @param[in]
    batch_count     int. batch_count >= 0.
                    The number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSgetrsBatched(hipsolverHandle_t    handle,
                                                          hipsolverOperation_t trans,
                                                          int                  n,
                                                          int                  nrhs,
                                                          float*               A[],
                                                          int                  lda,
                                                          int*                 devIpiv,
                                                          int                  strideP,
                                                          float*               B[],
                                                          int                  ldb,
                                                          float*               work,
                                                          size_t               lwork,
                                                          int*                 hInfo,
                                                          int                  batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDgetrsBatched(hipsolverHandle_t    handle,
                                                          hipsolverOperation_t trans,
                                                          int                  n,
                                                          int                  nrhs,
                                                          double*              A[],
                                                          int                  lda,
                                                          int*                 devIpiv,
                                                          int                  strideP,
                                                          double*              B[],
                                                          int                  ldb,
                                                          double*              work,
                                                          size_t               lwork,
                                                          int*                 hInfo,
                                                          int                  batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCgetrsBatched(hipsolverHandle_t    handle,
                                                          hipsolverOperation_t trans,
                                                          int                  n,
                                                          int                  nrhs,
                                                          hipFloatComplex*     A[],
                                                          int                  lda,
                                                          int*                 devIpiv,
                                                          int                  strideP,
                                                          hipFloatComplex*     B[],
                                                          int                  ldb,
                                                          hipFloatComplex*     work,
                                                          size_t               lwork,
                                                          int*                 hInfo,
                                                          int                  batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZgetrsBatched(hipsolverHandle_t    handle,
                                                          hipsolverOperation_t trans,
                                                          int                  n,
                                                          int                  nrhs,
                                                          hipDoubleComplex*    A[],
                                                          int                  lda,
                                                          int*                 devIpiv,
                                                          int                  strideP,
                                                          hipDoubleComplex*    B[],
                                                          int                  ldb,
                                                          hipDoubleComplex*    work,
                                                          size_t               lwork,
                                                          int*                 hInfo,
                                                          int                  batch_count);
//! @}

// potrf
/*! @{
    \brief Computes the size of the workspace required by #hipsolverSpotrf, #hipsolverDpotrf,
    #hipsolverCpotrf, and #hipsolverZpotrf.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipsolverFillMode_t.
                    Specifies whether the upper or lower part of the matrix A is stored. If
                    uplo indicates lower (or upper), then the upper (or lower) part of A is
                    not used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[out]
    lwork           pointer to int on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in bytes with the rocSOLVER backend, and in number of
                    elements of the matrix type with the cuSOLVER backend.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSpotrf_bufferSize(
    hipsolverHandle_t handle, hipsolverFillMode_t uplo, int n, float* A, int lda, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDpotrf_bufferSize(
    hipsolverHandle_t handle, hipsolverFillMode_t uplo, int n, double* A, int lda, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCpotrf_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverFillMode_t uplo,
                                                              int                 n,
                                                              hipFloatComplex*    A,
                                                              int                 lda,
                                                              int*                lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZpotrf_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverFillMode_t uplo,
                                                              int                 n,
                                                              hipDoubleComplex*   A,
                                                              int                 lda,
                                                              int*                lwork);
//! @}

/*! @{
    \brief Computes the Cholesky factorization of a symmetric/Hermitian positive definite matrix
    A.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipsolverFillMode_t.
                    Specifies whether the upper or lower part of the matrix A is stored. If
                    uplo indicates lower (or upper), then the upper (or lower) part of A is
                    not used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the matrix A. On exit, the lower or upper triangular factor.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead.
    @param[in]
    lwork           int. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In bytes
                    with the rocSOLVER backend, and in number of elements of the matrix type
                    with the cuSOLVER backend.
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit. If devInfo = i > 0, the leading minor of
                    order i of A is not positive definite; the factorization stopped at this
                    point.
                    With the rocSOLVER backend, invalid arguments are reported only through
                    the returned status, never through devInfo.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSpotrf(hipsolverHandle_t   handle,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   float*              A,
                                                   int                 lda,
                                                   float*              work,
                                                   int                 lwork,
                                                   int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDpotrf(hipsolverHandle_t   handle,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   double*             A,
                                                   int                 lda,
                                                   double*             work,
                                                   int                 lwork,
                                                   int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCpotrf(hipsolverHandle_t   handle,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   hipFloatComplex*    A,
                                                   int                 lda,
                                                   hipFloatComplex*    work,
                                                   int                 lwork,
                                                   int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZpotrf(hipsolverHandle_t   handle,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   hipDoubleComplex*   A,
                                                   int                 lda,
                                                   hipDoubleComplex*   work,
                                                   int                 lwork,
                                                   int*                devInfo);
//! @}

// potrf_batched
/*! @{
    \brief Computes the size of the workspace required by #hipsolverSpotrfBatched,
    #hipsolverDpotrfBatched, #hipsolverCpotrfBatched, and #hipsolverZpotrfBatched.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipsolverFillMode_t.
                    Specifies whether the upper or lower part of the matrix A is stored. If
                    uplo indicates lower (or upper), then the upper (or lower) part of A is
                    not used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               array of pointers to type on the GPU. Each pointer points to an array on
                    the GPU of dimension lda*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[out]
    lwork           pointer to int on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in bytes with the rocSOLVER backend. The cuSOLVER
                    backend returns 0, as the corresponding cuSOLVER function takes no
                    workspace.
    @param[in]
    batch_count     int. batch_count >= 0.
                    The number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSpotrfBatched_bufferSize(hipsolverHandle_t   handle,
                                                                     hipsolverFillMode_t uplo,
                                                                     int                 n,
                                                                     float*              A[],
                                                                     int                 lda,
                                                                     int*                lwork,
                                                                     int batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDpotrfBatched_bufferSize(hipsolverHandle_t   handle,
                                                                     hipsolverFillMode_t uplo,
                                                                     int                 n,
                                                                     double*             A[],
                                                                     int                 lda,
                                                                     int*                lwork,
                                                                     int batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCpotrfBatched_bufferSize(hipsolverHandle_t   handle,
                                                                     hipsolverFillMode_t uplo,
                                                                     int                 n,
                                                                     hipFloatComplex*    A[],
                                                                     int                 lda,
                                                                     int*                lwork,
                                                                     int batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZpotrfBatched_bufferSize(hipsolverHandle_t   handle,
                                                                     hipsolverFillMode_t uplo,
                                                                     int                 n,
                                                                     hipDoubleComplex*   A[],
                                                                     int                 lda,
                                                                     int*                lwork,
                                                                     int batch_count);
//! @}

/*! @{
    \brief Computes the Cholesky factorization of a batch of symmetric/Hermitian positive
    definite matrices A_l.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipsolverFillMode_t.
                    Specifies whether the upper or lower part of the matrix A is stored. If
                    uplo indicates lower (or upper), then the upper (or lower) part of A is
                    not used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               array of pointers to type on the GPU. Each pointer points to an array on
                    the GPU of dimension lda*n.
                    On entry, the matrices A_l. On exit, the lower or upper triangular
                    factors.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead. Not referenced by the cuSOLVER backend.
    @param[in]
    lwork           int. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In bytes.
                    Not referenced by the cuSOLVER backend.
    @param[out]
    devInfo         pointer to int. Array of batch_count integers on the GPU.
                    If devInfo[l] = 0, successful exit for A_l. If devInfo[l] = i > 0, the
                    leading minor of order i of A_l is not positive definite.
    @param[in]
    batch_count     int. batch_count >= 0.
                    The number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSpotrfBatched(hipsolverHandle_t   handle,
                                                          hipsolverFillMode_t uplo,
                                                          int                 n,
                                                          float*              A[],
                                                          int                 lda,
                                                          float*              work,
                                                          int                 lwork,
                                                          int*                devInfo,
                                                          int                 batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDpotrfBatched(hipsolverHandle_t   handle,
                                                          hipsolverFillMode_t uplo,
                                                          int                 n,
                                                          double*             A[],
                                                          int                 lda,
                                                          double*             work,
                                                          int                 lwork,
                                                          int*                devInfo,
                                                          int                 batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCpotrfBatched(hipsolverHandle_t   handle,
                                                          hipsolverFillMode_t uplo,
                                                          int                 n,
                                                          hipFloatComplex*    A[],
                                                          int                 lda,
                                                          hipFloatComplex*    work,
                                                          int                 lwork,
                                                          int*                devInfo,
                                                          int                 batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZpotrfBatched(hipsolverHandle_t   handle,
                                                          hipsolverFillMode_t uplo,
                                                          int                 n,
                                                          hipDoubleComplex*   A[],
                                                          int                 lda,
                                                          hipDoubleComplex*   work,
                                                          int                 lwork,
                                                          int*                devInfo,
                                                          int                 batch_count);
//! @}

// potri
/*! @{
    \brief Computes the size of the workspace required by #hipsolverSpotri, #hipsolverDpotri,
    #hipsolverCpotri, and #hipsolverZpotri.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipsolverFillMode_t.
                    Specifies whether the upper or lower part of the matrix A is stored. If
                    uplo indicates lower (or upper), then the upper (or lower) part of A is
                    not used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[out]
    lwork           pointer to int on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in bytes with the rocSOLVER backend, and in number of
                    elements of the matrix type with the cuSOLVER backend.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSpotri_bufferSize(
    hipsolverHandle_t handle, hipsolverFillMode_t uplo, int n, float* A, int lda, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDpotri_bufferSize(
    hipsolverHandle_t handle, hipsolverFillMode_t uplo, int n, double* A, int lda, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCpotri_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverFillMode_t uplo,
                                                              int                 n,
                                                              hipFloatComplex*    A,
                                                              int                 lda,
                                                              int*                lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZpotri_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverFillMode_t uplo,
                                                              int                 n,
                                                              hipDoubleComplex*   A,
                                                              int                 lda,
                                                              int*                lwork);
//! @}

/*! @{
    \brief Computes the inverse of a symmetric/Hermitian positive definite matrix A, using its
    Cholesky factorization computed by potrf.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipsolverFillMode_t.
                    Specifies whether the upper or lower part of the matrix A is stored. If
                    uplo indicates lower (or upper), then the upper (or lower) part of A is
                    not used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the triangular factor returned by potrf. On exit, if devInfo = 0,
                    the upper or lower triangular part (as selected by uplo) of the inverse of
                    A; the other triangle is not referenced.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead.
    @param[in]
    lwork           int. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In bytes
                    with the rocSOLVER backend, and in number of elements of the matrix type
                    with the cuSOLVER backend.
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit. If devInfo = i > 0, A is singular; the
                    i-th diagonal element of its triangular factor is zero.
                    With the rocSOLVER backend, invalid arguments are reported only through
                    the returned status, never through devInfo.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSpotri(hipsolverHandle_t   handle,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   float*              A,
                                                   int                 lda,
                                                   float*              work,
                                                   int                 lwork,
                                                   int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDpotri(hipsolverHandle_t   handle,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   double*             A,
                                                   int                 lda,
                                                   double*             work,
                                                   int                 lwork,
                                                   int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCpotri(hipsolverHandle_t   handle,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   hipFloatComplex*    A,
                                                   int                 lda,
                                                   hipFloatComplex*    work,
                                                   int                 lwork,
                                                   int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZpotri(hipsolverHandle_t   handle,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   hipDoubleComplex*   A,
                                                   int                 lda,
                                                   hipDoubleComplex*   work,
                                                   int                 lwork,
                                                   int*                devInfo);
//! @}

// potrs
/*! @{
    \brief Computes the size of the workspace required by #hipsolverSpotrs, #hipsolverDpotrs,
    #hipsolverCpotrs, and #hipsolverZpotrs.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipsolverFillMode_t.
                    Specifies whether the upper or lower part of the matrix A is stored. If
                    uplo indicates lower (or upper), then the upper (or lower) part of A is
                    not used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    nrhs            int. nrhs >= 0.
                    The number of right-hand sides (columns of B).
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    B               pointer to type. Array on the GPU of dimension ldb*nrhs.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[out]
    lwork           pointer to int on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in bytes with the rocSOLVER backend. The cuSOLVER
                    backend returns 0, as the corresponding cuSOLVER function takes no
                    workspace.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSpotrs_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverFillMode_t uplo,
                                                              int                 n,
                                                              int                 nrhs,
                                                              float*              A,
                                                              int                 lda,
                                                              float*              B,
                                                              int                 ldb,
                                                              int*                lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDpotrs_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverFillMode_t uplo,
                                                              int                 n,
                                                              int                 nrhs,
                                                              double*             A,
                                                              int                 lda,
                                                              double*             B,
                                                              int                 ldb,
                                                              int*                lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCpotrs_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverFillMode_t uplo,
                                                              int                 n,
                                                              int                 nrhs,
                                                              hipFloatComplex*    A,
                                                              int                 lda,
                                                              hipFloatComplex*    B,
                                                              int                 ldb,
                                                              int*                lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZpotrs_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverFillMode_t uplo,
                                                              int                 n,
                                                              int                 nrhs,
                                                              hipDoubleComplex*   A,
                                                              int                 lda,
                                                              hipDoubleComplex*   B,
                                                              int                 ldb,
                                                              int*                lwork);
//! @}

/*! @{
    \brief Solves a linear system A*X = B with a symmetric/Hermitian positive definite matrix A,
    using its Cholesky factorization computed by potrf.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipsolverFillMode_t.
                    Specifies whether the upper or lower part of the matrix A is stored. If
                    uplo indicates lower (or upper), then the upper (or lower) part of A is
                    not used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    nrhs            int. nrhs >= 0.
                    The number of right-hand sides (columns of B).
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The triangular factor returned by potrf.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[inout]
    B               pointer to type. Array on the GPU of dimension ldb*nrhs.
                    On entry, the right-hand side matrix B. On exit, the solution matrix X.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead. Not referenced by the cuSOLVER backend.
    @param[in]
    lwork           int. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In bytes.
                    Not referenced by the cuSOLVER backend.
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    The rocSOLVER backend always sets devInfo to 0, as the rocSOLVER function
                    it calls has no info argument; invalid arguments are reported through the
                    returned status.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSpotrs(hipsolverHandle_t   handle,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   int                 nrhs,
                                                   float*              A,
                                                   int                 lda,
                                                   float*              B,
                                                   int                 ldb,
                                                   float*              work,
                                                   int                 lwork,
                                                   int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDpotrs(hipsolverHandle_t   handle,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   int                 nrhs,
                                                   double*             A,
                                                   int                 lda,
                                                   double*             B,
                                                   int                 ldb,
                                                   double*             work,
                                                   int                 lwork,
                                                   int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCpotrs(hipsolverHandle_t   handle,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   int                 nrhs,
                                                   hipFloatComplex*    A,
                                                   int                 lda,
                                                   hipFloatComplex*    B,
                                                   int                 ldb,
                                                   hipFloatComplex*    work,
                                                   int                 lwork,
                                                   int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZpotrs(hipsolverHandle_t   handle,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   int                 nrhs,
                                                   hipDoubleComplex*   A,
                                                   int                 lda,
                                                   hipDoubleComplex*   B,
                                                   int                 ldb,
                                                   hipDoubleComplex*   work,
                                                   int                 lwork,
                                                   int*                devInfo);
//! @}

// potrs_batched
/*! @{
    \brief Computes the size of the workspace required by #hipsolverSpotrsBatched,
    #hipsolverDpotrsBatched, #hipsolverCpotrsBatched, and #hipsolverZpotrsBatched.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipsolverFillMode_t.
                    Specifies whether the upper or lower part of the matrix A is stored. If
                    uplo indicates lower (or upper), then the upper (or lower) part of A is
                    not used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    nrhs            int. nrhs >= 0.
                    The number of right-hand sides (columns of B).
    @param[in]
    A               array of pointers to type on the GPU. Each pointer points to an array on
                    the GPU of dimension lda*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    B               array of pointers to type on the GPU. Each pointer points to an array on
                    the GPU of dimension ldb*nrhs.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[out]
    lwork           pointer to int on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in bytes with the rocSOLVER backend. The cuSOLVER
                    backend returns 0, as the corresponding cuSOLVER function takes no
                    workspace.
    @param[in]
    batch_count     int. batch_count >= 0.
                    The number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSpotrsBatched_bufferSize(hipsolverHandle_t   handle,
                                                                     hipsolverFillMode_t uplo,
                                                                     int                 n,
                                                                     int                 nrhs,
                                                                     float*              A[],
                                                                     int                 lda,
                                                                     float*              B[],
                                                                     int                 ldb,
                                                                     int*                lwork,
                                                                     int batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDpotrsBatched_bufferSize(hipsolverHandle_t   handle,
                                                                     hipsolverFillMode_t uplo,
                                                                     int                 n,
                                                                     int                 nrhs,
                                                                     double*             A[],
                                                                     int                 lda,
                                                                     double*             B[],
                                                                     int                 ldb,
                                                                     int*                lwork,
                                                                     int batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCpotrsBatched_bufferSize(hipsolverHandle_t   handle,
                                                                     hipsolverFillMode_t uplo,
                                                                     int                 n,
                                                                     int                 nrhs,
                                                                     hipFloatComplex*    A[],
                                                                     int                 lda,
                                                                     hipFloatComplex*    B[],
                                                                     int                 ldb,
                                                                     int*                lwork,
                                                                     int batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZpotrsBatched_bufferSize(hipsolverHandle_t   handle,
                                                                     hipsolverFillMode_t uplo,
                                                                     int                 n,
                                                                     int                 nrhs,
                                                                     hipDoubleComplex*   A[],
                                                                     int                 lda,
                                                                     hipDoubleComplex*   B[],
                                                                     int                 ldb,
                                                                     int*                lwork,
                                                                     int batch_count);
//! @}

/*! @{
    \brief Solves a batch of linear systems A_l*X_l = B_l with symmetric/Hermitian positive
    definite matrices A_l, using their Cholesky factorizations computed by potrfBatched.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipsolverFillMode_t.
                    Specifies whether the upper or lower part of the matrix A is stored. If
                    uplo indicates lower (or upper), then the upper (or lower) part of A is
                    not used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    nrhs            int. nrhs >= 0.
                    The number of right-hand sides (columns of B).
    @param[in]
    A               array of pointers to type on the GPU. Each pointer points to an array on
                    the GPU of dimension lda*n.
                    The triangular factors returned by potrfBatched.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[inout]
    B               array of pointers to type on the GPU. Each pointer points to an array on
                    the GPU of dimension ldb*nrhs.
                    On entry, the right-hand side matrices B_l. On exit, the solution matrices
                    X_l.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead. Not referenced by the cuSOLVER backend.
    @param[in]
    lwork           int. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In bytes.
                    Not referenced by the cuSOLVER backend.
    @param[out]
    devInfo         pointer to int on the GPU.
                    The rocSOLVER backend treats devInfo as an array of batch_count integers
                    and sets all of them to 0; invalid arguments are reported through the
                    returned status. With the cuSOLVER backend, devInfo is passed to the
                    cuSOLVER potrsBatched function.
    @param[in]
    batch_count     int. batch_count >= 0.
                    The number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSpotrsBatched(hipsolverHandle_t   handle,
                                                          hipsolverFillMode_t uplo,
                                                          int                 n,
                                                          int                 nrhs,
                                                          float*              A[],
                                                          int                 lda,
                                                          float*              B[],
                                                          int                 ldb,
                                                          float*              work,
                                                          int                 lwork,
                                                          int*                devInfo,
                                                          int                 batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDpotrsBatched(hipsolverHandle_t   handle,
                                                          hipsolverFillMode_t uplo,
                                                          int                 n,
                                                          int                 nrhs,
                                                          double*             A[],
                                                          int                 lda,
                                                          double*             B[],
                                                          int                 ldb,
                                                          double*             work,
                                                          int                 lwork,
                                                          int*                devInfo,
                                                          int                 batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCpotrsBatched(hipsolverHandle_t   handle,
                                                          hipsolverFillMode_t uplo,
                                                          int                 n,
                                                          int                 nrhs,
                                                          hipFloatComplex*    A[],
                                                          int                 lda,
                                                          hipFloatComplex*    B[],
                                                          int                 ldb,
                                                          hipFloatComplex*    work,
                                                          int                 lwork,
                                                          int*                devInfo,
                                                          int                 batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZpotrsBatched(hipsolverHandle_t   handle,
                                                          hipsolverFillMode_t uplo,
                                                          int                 n,
                                                          int                 nrhs,
                                                          hipDoubleComplex*   A[],
                                                          int                 lda,
                                                          hipDoubleComplex*   B[],
                                                          int                 ldb,
                                                          hipDoubleComplex*   work,
                                                          int                 lwork,
                                                          int*                devInfo,
                                                          int                 batch_count);
//! @}

// syevd/heevd
/*! @{
    \brief Computes the size of the workspace required by #hipsolverSsyevd, #hipsolverDsyevd,
    #hipsolverCheevd, and #hipsolverZheevd.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed
                    (HIPSOLVER_EIG_MODE_VECTOR) or only the eigenvalues
                    (HIPSOLVER_EIG_MODE_NOVECTOR).
    @param[in]
    uplo            hipsolverFillMode_t.
                    Specifies whether the upper or lower part of the matrix A is stored. If
                    uplo indicates lower (or upper), then the upper (or lower) part of A is
                    not used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    D               pointer to real type. Array on the GPU of dimension n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[out]
    lwork           pointer to int on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in number of elements of the matrix type. With the
                    rocSOLVER backend, it is given in bytes instead if the environment
                    variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSsyevd_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverEigMode_t  jobz,
                                                              hipsolverFillMode_t uplo,
                                                              int                 n,
                                                              float*              A,
                                                              int                 lda,
                                                              float*              D,
                                                              int*                lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDsyevd_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverEigMode_t  jobz,
                                                              hipsolverFillMode_t uplo,
                                                              int                 n,
                                                              double*             A,
                                                              int                 lda,
                                                              double*             D,
                                                              int*                lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCheevd_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverEigMode_t  jobz,
                                                              hipsolverFillMode_t uplo,
                                                              int                 n,
                                                              hipFloatComplex*    A,
                                                              int                 lda,
                                                              float*              D,
                                                              int*                lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZheevd_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverEigMode_t  jobz,
                                                              hipsolverFillMode_t uplo,
                                                              int                 n,
                                                              hipDoubleComplex*   A,
                                                              int                 lda,
                                                              double*             D,
                                                              int*                lwork);
//! @}

/*! @{
    \brief Computes the eigenvalues and, optionally, the eigenvectors of a symmetric/Hermitian
    matrix A, using the divide and conquer method.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed
                    (HIPSOLVER_EIG_MODE_VECTOR) or only the eigenvalues
                    (HIPSOLVER_EIG_MODE_NOVECTOR).
    @param[in]
    uplo            hipsolverFillMode_t.
                    Specifies whether the upper or lower part of the matrix A is stored. If
                    uplo indicates lower (or upper), then the upper (or lower) part of A is
                    not used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the matrix A. On exit, the orthonormal eigenvectors of A if jobz
                    is HIPSOLVER_EIG_MODE_VECTOR and the algorithm converged; otherwise, the
                    contents of A are destroyed.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[out]
    D               pointer to real type. Array on the GPU of dimension n.
                    The eigenvalues of A in ascending order.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead.
    @param[in]
    lwork           int. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit. If devInfo = i > 0, the algorithm did not
                    converge.
                    With the rocSOLVER backend, invalid arguments are reported only through
                    the returned status, never through devInfo.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSsyevd(hipsolverHandle_t   handle,
                                                   hipsolverEigMode_t  jobz,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   float*              A,
                                                   int                 lda,
                                                   float*              D,
                                                   float*              work,
                                                   int                 lwork,
                                                   int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDsyevd(hipsolverHandle_t   handle,
                                                   hipsolverEigMode_t  jobz,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   double*             A,
                                                   int                 lda,
                                                   double*             D,
                                                   double*             work,
                                                   int                 lwork,
                                                   int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCheevd(hipsolverHandle_t   handle,
                                                   hipsolverEigMode_t  jobz,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   hipFloatComplex*    A,
                                                   int                 lda,
                                                   float*              D,
                                                   hipFloatComplex*    work,
                                                   int                 lwork,
                                                   int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZheevd(hipsolverHandle_t   handle,
                                                   hipsolverEigMode_t  jobz,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   hipDoubleComplex*   A,
                                                   int                 lda,
                                                   double*             D,
                                                   hipDoubleComplex*   work,
                                                   int                 lwork,
                                                   int*                devInfo);
//! @}

// syevdx/heevdx
/*! @{
    \brief Computes the size of the workspace required by #hipsolverSsyevdx, #hipsolverDsyevdx,
    #hipsolverCheevdx, and #hipsolverZheevdx.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed
                    (HIPSOLVER_EIG_MODE_VECTOR) or only the eigenvalues
                    (HIPSOLVER_EIG_MODE_NOVECTOR).
    @param[in]
    range           hipsolverEigRange_t.
                    Specifies which eigenvalues are computed: all of them
                    (HIPSOLVER_EIG_RANGE_ALL), those in the half-open interval (vl,vu]
                    (HIPSOLVER_EIG_RANGE_V), or the il-th through iu-th
                    (HIPSOLVER_EIG_RANGE_I).
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower part of the matrix A is stored. If
                    uplo indicates lower (or upper), then the upper (or lower) part of A is
                    not used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    vl              real type. vl < vu.
                    The lower bound of the interval to be searched for eigenvalues. Ignored if
                    range is not HIPSOLVER_EIG_RANGE_V.
    @param[in]
    vu              real type. vl < vu.
                    The upper bound of the interval to be searched for eigenvalues. Ignored if
                    range is not HIPSOLVER_EIG_RANGE_V.
    @param[in]
    il              int. il = 1 if n = 0; 1 <= il <= iu otherwise.
                    The index of the smallest eigenvalue to be computed. Ignored if range is
                    not HIPSOLVER_EIG_RANGE_I.
    @param[in]
    iu              int. iu = 0 if n = 0; 1 <= il <= iu <= n otherwise.
                    The index of the largest eigenvalue to be computed. Ignored if range is
                    not HIPSOLVER_EIG_RANGE_I.
    @param[in]
    nev             pointer to an int on the host.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    W               pointer to real type. Array on the GPU of dimension n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[out]
    lwork           pointer to int on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in number of elements of the matrix type. With the
                    rocSOLVER backend, it is given in bytes instead if the environment
                    variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSsyevdx_bufferSize(hipsolverHandle_t   handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDsyevdx_bufferSize(hipsolverHandle_t   handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCheevdx_bufferSize(hipsolverHandle_t      handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZheevdx_bufferSize(hipsolverHandle_t       handle,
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
    \brief Computes a set of the eigenvalues and, optionally, the corresponding eigenvectors of a
    symmetric/Hermitian matrix A.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed
                    (HIPSOLVER_EIG_MODE_VECTOR) or only the eigenvalues
                    (HIPSOLVER_EIG_MODE_NOVECTOR).
    @param[in]
    range           hipsolverEigRange_t.
                    Specifies which eigenvalues are computed: all of them
                    (HIPSOLVER_EIG_RANGE_ALL), those in the half-open interval (vl,vu]
                    (HIPSOLVER_EIG_RANGE_V), or the il-th through iu-th
                    (HIPSOLVER_EIG_RANGE_I).
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower part of the matrix A is stored. If
                    uplo indicates lower (or upper), then the upper (or lower) part of A is
                    not used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the matrix A. On exit, if jobz is HIPSOLVER_EIG_MODE_VECTOR and
                    devInfo = 0, the first nev columns contain the orthonormal eigenvectors
                    corresponding to the computed eigenvalues; otherwise, the contents of A
                    are destroyed.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    vl              real type. vl < vu.
                    The lower bound of the interval to be searched for eigenvalues. Ignored if
                    range is not HIPSOLVER_EIG_RANGE_V.
    @param[in]
    vu              real type. vl < vu.
                    The upper bound of the interval to be searched for eigenvalues. Ignored if
                    range is not HIPSOLVER_EIG_RANGE_V.
    @param[in]
    il              int. il = 1 if n = 0; 1 <= il <= iu otherwise.
                    The index of the smallest eigenvalue to be computed. Ignored if range is
                    not HIPSOLVER_EIG_RANGE_I.
    @param[in]
    iu              int. iu = 0 if n = 0; 1 <= il <= iu <= n otherwise.
                    The index of the largest eigenvalue to be computed. Ignored if range is
                    not HIPSOLVER_EIG_RANGE_I.
    @param[out]
    nev             pointer to an int on the host.
                    The total number of eigenvalues found: n if range is
                    HIPSOLVER_EIG_RANGE_ALL, iu - il + 1 if range is HIPSOLVER_EIG_RANGE_I,
                    and 0 <= nev <= n otherwise.
    @param[out]
    W               pointer to real type. Array on the GPU of dimension n.
                    The first nev elements contain the computed eigenvalues in ascending
                    order. The remaining elements may be used as workspace.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead.
    @param[in]
    lwork           int. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit. If devInfo = i > 0, the algorithm did not
                    converge; i eigenvectors did not converge.
                    With the rocSOLVER backend, invalid arguments are reported only through
                    the returned status, never through devInfo.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSsyevdx(hipsolverHandle_t   handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDsyevdx(hipsolverHandle_t   handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCheevdx(hipsolverHandle_t   handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZheevdx(hipsolverHandle_t   handle,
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
    \brief Computes the size of the workspace required by #hipsolverSsyevj, #hipsolverDsyevj,
    #hipsolverCheevj, and #hipsolverZheevj.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed
                    (HIPSOLVER_EIG_MODE_VECTOR) or only the eigenvalues
                    (HIPSOLVER_EIG_MODE_NOVECTOR).
    @param[in]
    uplo            hipsolverFillMode_t.
                    Specifies whether the upper or lower part of the matrix A is stored. If
                    uplo indicates lower (or upper), then the upper (or lower) part of A is
                    not used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    W               pointer to real type. Array on the GPU of dimension n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[out]
    lwork           pointer to int on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in number of elements of the matrix type. With the
                    rocSOLVER backend, it is given in bytes instead if the environment
                    variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    @param[in]
    params          hipsolverSyevjInfo_t.
                    The configuration that will be passed to the routine. Its tolerance and
                    maximum number of sweeps are used to compute the size.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSsyevj_bufferSize(hipsolverHandle_t    handle,
                                                              hipsolverEigMode_t   jobz,
                                                              hipsolverFillMode_t  uplo,
                                                              int                  n,
                                                              float*               A,
                                                              int                  lda,
                                                              float*               W,
                                                              int*                 lwork,
                                                              hipsolverSyevjInfo_t params);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDsyevj_bufferSize(hipsolverHandle_t    handle,
                                                              hipsolverEigMode_t   jobz,
                                                              hipsolverFillMode_t  uplo,
                                                              int                  n,
                                                              double*              A,
                                                              int                  lda,
                                                              double*              W,
                                                              int*                 lwork,
                                                              hipsolverSyevjInfo_t params);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCheevj_bufferSize(hipsolverHandle_t    handle,
                                                              hipsolverEigMode_t   jobz,
                                                              hipsolverFillMode_t  uplo,
                                                              int                  n,
                                                              hipFloatComplex*     A,
                                                              int                  lda,
                                                              float*               W,
                                                              int*                 lwork,
                                                              hipsolverSyevjInfo_t params);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZheevj_bufferSize(hipsolverHandle_t    handle,
                                                              hipsolverEigMode_t   jobz,
                                                              hipsolverFillMode_t  uplo,
                                                              int                  n,
                                                              hipDoubleComplex*    A,
                                                              int                  lda,
                                                              double*              W,
                                                              int*                 lwork,
                                                              hipsolverSyevjInfo_t params);
//! @}

/*! @{
    \brief Computes the eigenvalues and, optionally, the eigenvectors of a symmetric/Hermitian
    matrix A, using the Jacobi method.

    \details
    The eigenvalues are always sorted in ascending order; the sort_eig setting of params is
    not used.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed
                    (HIPSOLVER_EIG_MODE_VECTOR) or only the eigenvalues
                    (HIPSOLVER_EIG_MODE_NOVECTOR).
    @param[in]
    uplo            hipsolverFillMode_t.
                    Specifies whether the upper or lower part of the matrix A is stored. If
                    uplo indicates lower (or upper), then the upper (or lower) part of A is
                    not used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the matrix A. On exit, the orthonormal eigenvectors of A if jobz
                    is HIPSOLVER_EIG_MODE_VECTOR and the algorithm converged.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[out]
    W               pointer to real type. Array on the GPU of dimension n.
                    The eigenvalues in ascending order.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead.
    @param[in]
    lwork           int. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit. With the rocSOLVER backend, devInfo = 1
                    if the algorithm did not converge.
                    With the rocSOLVER backend, invalid arguments are reported only through
                    the returned status, never through devInfo.
    @param[inout]
    params          hipsolverSyevjInfo_t.
                    The configuration created with #hipsolverCreateSyevjInfo (tolerance and
                    maximum number of sweeps). On exit, it holds the residual and the number
                    of executed sweeps, retrievable with the Get functions.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSsyevj(hipsolverHandle_t    handle,
                                                   hipsolverEigMode_t   jobz,
                                                   hipsolverFillMode_t  uplo,
                                                   int                  n,
                                                   float*               A,
                                                   int                  lda,
                                                   float*               W,
                                                   float*               work,
                                                   int                  lwork,
                                                   int*                 devInfo,
                                                   hipsolverSyevjInfo_t params);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDsyevj(hipsolverHandle_t    handle,
                                                   hipsolverEigMode_t   jobz,
                                                   hipsolverFillMode_t  uplo,
                                                   int                  n,
                                                   double*              A,
                                                   int                  lda,
                                                   double*              W,
                                                   double*              work,
                                                   int                  lwork,
                                                   int*                 devInfo,
                                                   hipsolverSyevjInfo_t params);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCheevj(hipsolverHandle_t    handle,
                                                   hipsolverEigMode_t   jobz,
                                                   hipsolverFillMode_t  uplo,
                                                   int                  n,
                                                   hipFloatComplex*     A,
                                                   int                  lda,
                                                   float*               W,
                                                   hipFloatComplex*     work,
                                                   int                  lwork,
                                                   int*                 devInfo,
                                                   hipsolverSyevjInfo_t params);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZheevj(hipsolverHandle_t    handle,
                                                   hipsolverEigMode_t   jobz,
                                                   hipsolverFillMode_t  uplo,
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
    \brief Computes the size of the workspace required by #hipsolverSsyevjBatched,
    #hipsolverDsyevjBatched, #hipsolverCheevjBatched, and #hipsolverZheevjBatched.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed
                    (HIPSOLVER_EIG_MODE_VECTOR) or only the eigenvalues
                    (HIPSOLVER_EIG_MODE_NOVECTOR).
    @param[in]
    uplo            hipsolverFillMode_t.
                    Specifies whether the upper or lower part of the matrix A is stored. If
                    uplo indicates lower (or upper), then the upper (or lower) part of A is
                    not used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n*batch_count.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    W               pointer to real type. Array on the GPU of dimension n*batch_count.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[out]
    lwork           pointer to int on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in number of elements of the matrix type. With the
                    rocSOLVER backend, it is given in bytes instead if the environment
                    variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    @param[in]
    params          hipsolverSyevjInfo_t.
                    The configuration that will be passed to the routine. Its tolerance and
                    maximum number of sweeps are used to compute the size.
    @param[in]
    batch_count     int. batch_count >= 0.
                    The number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSsyevjBatched_bufferSize(hipsolverHandle_t    handle,
                                                                     hipsolverEigMode_t   jobz,
                                                                     hipsolverFillMode_t  uplo,
                                                                     int                  n,
                                                                     float*               A,
                                                                     int                  lda,
                                                                     float*               W,
                                                                     int*                 lwork,
                                                                     hipsolverSyevjInfo_t params,
                                                                     int batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDsyevjBatched_bufferSize(hipsolverHandle_t    handle,
                                                                     hipsolverEigMode_t   jobz,
                                                                     hipsolverFillMode_t  uplo,
                                                                     int                  n,
                                                                     double*              A,
                                                                     int                  lda,
                                                                     double*              W,
                                                                     int*                 lwork,
                                                                     hipsolverSyevjInfo_t params,
                                                                     int batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCheevjBatched_bufferSize(hipsolverHandle_t    handle,
                                                                     hipsolverEigMode_t   jobz,
                                                                     hipsolverFillMode_t  uplo,
                                                                     int                  n,
                                                                     hipFloatComplex*     A,
                                                                     int                  lda,
                                                                     float*               W,
                                                                     int*                 lwork,
                                                                     hipsolverSyevjInfo_t params,
                                                                     int batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZheevjBatched_bufferSize(hipsolverHandle_t    handle,
                                                                     hipsolverEigMode_t   jobz,
                                                                     hipsolverFillMode_t  uplo,
                                                                     int                  n,
                                                                     hipDoubleComplex*    A,
                                                                     int                  lda,
                                                                     double*              W,
                                                                     int*                 lwork,
                                                                     hipsolverSyevjInfo_t params,
                                                                     int batch_count);
//! @}

/*! @{
    \brief Computes the eigenvalues and, optionally, the eigenvectors of a batch of
    symmetric/Hermitian matrices A_l, using the Jacobi method.

    \details
    The matrices are stored contiguously: A_l starts at A + l*lda*n and W_l at W + l*n. The
    eigenvalues are sorted in ascending order unless sorting was disabled with
    #hipsolverXsyevjSetSortEig.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed
                    (HIPSOLVER_EIG_MODE_VECTOR) or only the eigenvalues
                    (HIPSOLVER_EIG_MODE_NOVECTOR).
    @param[in]
    uplo            hipsolverFillMode_t.
                    Specifies whether the upper or lower part of the matrix A is stored. If
                    uplo indicates lower (or upper), then the upper (or lower) part of A is
                    not used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n*batch_count.
                    On entry, the matrices A_l. On exit, the orthonormal eigenvectors of A_l
                    if jobz is HIPSOLVER_EIG_MODE_VECTOR and the algorithm converged.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[out]
    W               pointer to real type. Array on the GPU of dimension n*batch_count.
                    The eigenvalues of each A_l.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead.
    @param[in]
    lwork           int. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to int. Array of batch_count integers on the GPU.
                    If devInfo[l] = 0, successful exit for A_l. With the rocSOLVER backend,
                    devInfo[l] = 1 if the algorithm did not converge for A_l.
    @param[inout]
    params          hipsolverSyevjInfo_t.
                    The configuration created with #hipsolverCreateSyevjInfo (tolerance and
                    maximum number of sweeps). On exit, it holds the residual and the number
                    of executed sweeps, which cannot be retrieved for batched functions: with
                    the rocSOLVER backend, the Get functions return
                    HIPSOLVER_STATUS_NOT_SUPPORTED.
    @param[in]
    batch_count     int. batch_count >= 0.
                    The number of matrices in the batch.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSsyevjBatched(hipsolverHandle_t    handle,
                                                          hipsolverEigMode_t   jobz,
                                                          hipsolverFillMode_t  uplo,
                                                          int                  n,
                                                          float*               A,
                                                          int                  lda,
                                                          float*               W,
                                                          float*               work,
                                                          int                  lwork,
                                                          int*                 devInfo,
                                                          hipsolverSyevjInfo_t params,
                                                          int                  batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDsyevjBatched(hipsolverHandle_t    handle,
                                                          hipsolverEigMode_t   jobz,
                                                          hipsolverFillMode_t  uplo,
                                                          int                  n,
                                                          double*              A,
                                                          int                  lda,
                                                          double*              W,
                                                          double*              work,
                                                          int                  lwork,
                                                          int*                 devInfo,
                                                          hipsolverSyevjInfo_t params,
                                                          int                  batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCheevjBatched(hipsolverHandle_t    handle,
                                                          hipsolverEigMode_t   jobz,
                                                          hipsolverFillMode_t  uplo,
                                                          int                  n,
                                                          hipFloatComplex*     A,
                                                          int                  lda,
                                                          float*               W,
                                                          hipFloatComplex*     work,
                                                          int                  lwork,
                                                          int*                 devInfo,
                                                          hipsolverSyevjInfo_t params,
                                                          int                  batch_count);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZheevjBatched(hipsolverHandle_t    handle,
                                                          hipsolverEigMode_t   jobz,
                                                          hipsolverFillMode_t  uplo,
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
    \brief Computes the size of the workspace required by #hipsolverSsygvd, #hipsolverDsygvd,
    #hipsolverChegvd, and #hipsolverZhegvd.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    itype           hipsolverEigType_t.
                    Specifies the problem type: HIPSOLVER_EIG_TYPE_1 (A*x = lambda*B*x),
                    HIPSOLVER_EIG_TYPE_2 (A*B*x = lambda*x), or HIPSOLVER_EIG_TYPE_3 (B*A*x =
                    lambda*x).
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed
                    (HIPSOLVER_EIG_MODE_VECTOR) or only the eigenvalues
                    (HIPSOLVER_EIG_MODE_NOVECTOR).
    @param[in]
    uplo            hipsolverFillMode_t.
                    Specifies whether the upper or lower part of the matrix A is stored. If
                    uplo indicates lower (or upper), then the upper (or lower) part of A is
                    not used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    B               pointer to type. Array on the GPU of dimension ldb*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[in]
    W               pointer to real type. Array on the GPU of dimension n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[out]
    lwork           pointer to int on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in number of elements of the matrix type. With the
                    rocSOLVER backend, it is given in bytes instead if the environment
                    variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSsygvd_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverEigType_t  itype,
                                                              hipsolverEigMode_t  jobz,
                                                              hipsolverFillMode_t uplo,
                                                              int                 n,
                                                              float*              A,
                                                              int                 lda,
                                                              float*              B,
                                                              int                 ldb,
                                                              float*              W,
                                                              int*                lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDsygvd_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverEigType_t  itype,
                                                              hipsolverEigMode_t  jobz,
                                                              hipsolverFillMode_t uplo,
                                                              int                 n,
                                                              double*             A,
                                                              int                 lda,
                                                              double*             B,
                                                              int                 ldb,
                                                              double*             W,
                                                              int*                lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverChegvd_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverEigType_t  itype,
                                                              hipsolverEigMode_t  jobz,
                                                              hipsolverFillMode_t uplo,
                                                              int                 n,
                                                              hipFloatComplex*    A,
                                                              int                 lda,
                                                              hipFloatComplex*    B,
                                                              int                 ldb,
                                                              float*              W,
                                                              int*                lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZhegvd_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverEigType_t  itype,
                                                              hipsolverEigMode_t  jobz,
                                                              hipsolverFillMode_t uplo,
                                                              int                 n,
                                                              hipDoubleComplex*   A,
                                                              int                 lda,
                                                              hipDoubleComplex*   B,
                                                              int                 ldb,
                                                              double*             W,
                                                              int*                lwork);
//! @}

/*! @{
    \brief Computes the eigenvalues and, optionally, the eigenvectors of a generalized symmetric-
    definite/Hermitian-definite eigenproblem, using the divide and conquer method.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    itype           hipsolverEigType_t.
                    Specifies the problem type: HIPSOLVER_EIG_TYPE_1 (A*x = lambda*B*x),
                    HIPSOLVER_EIG_TYPE_2 (A*B*x = lambda*x), or HIPSOLVER_EIG_TYPE_3 (B*A*x =
                    lambda*x).
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed
                    (HIPSOLVER_EIG_MODE_VECTOR) or only the eigenvalues
                    (HIPSOLVER_EIG_MODE_NOVECTOR).
    @param[in]
    uplo            hipsolverFillMode_t.
                    Specifies whether the upper or lower part of the matrix A is stored. If
                    uplo indicates lower (or upper), then the upper (or lower) part of A is
                    not used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the symmetric/Hermitian matrix A. On exit, if jobz is
                    HIPSOLVER_EIG_MODE_VECTOR, the normalized matrix Z of eigenvectors;
                    otherwise, the uplo part of A (including the diagonal) is destroyed.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[inout]
    B               pointer to type. Array on the GPU of dimension ldb*n.
                    On entry, the symmetric/Hermitian positive definite matrix B. On exit, the
                    triangular factor of B from its Cholesky factorization.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[out]
    W               pointer to real type. Array on the GPU of dimension n.
                    The eigenvalues in ascending order.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead.
    @param[in]
    lwork           int. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit. If devInfo = i <= n, the algorithm did
                    not converge. If devInfo = n + i, the leading minor of order i of B is not
                    positive definite.
                    With the rocSOLVER backend, invalid arguments are reported only through
                    the returned status, never through devInfo.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSsygvd(hipsolverHandle_t   handle,
                                                   hipsolverEigType_t  itype,
                                                   hipsolverEigMode_t  jobz,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   float*              A,
                                                   int                 lda,
                                                   float*              B,
                                                   int                 ldb,
                                                   float*              W,
                                                   float*              work,
                                                   int                 lwork,
                                                   int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDsygvd(hipsolverHandle_t   handle,
                                                   hipsolverEigType_t  itype,
                                                   hipsolverEigMode_t  jobz,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   double*             A,
                                                   int                 lda,
                                                   double*             B,
                                                   int                 ldb,
                                                   double*             W,
                                                   double*             work,
                                                   int                 lwork,
                                                   int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverChegvd(hipsolverHandle_t   handle,
                                                   hipsolverEigType_t  itype,
                                                   hipsolverEigMode_t  jobz,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   hipFloatComplex*    A,
                                                   int                 lda,
                                                   hipFloatComplex*    B,
                                                   int                 ldb,
                                                   float*              W,
                                                   hipFloatComplex*    work,
                                                   int                 lwork,
                                                   int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZhegvd(hipsolverHandle_t   handle,
                                                   hipsolverEigType_t  itype,
                                                   hipsolverEigMode_t  jobz,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   hipDoubleComplex*   A,
                                                   int                 lda,
                                                   hipDoubleComplex*   B,
                                                   int                 ldb,
                                                   double*             W,
                                                   hipDoubleComplex*   work,
                                                   int                 lwork,
                                                   int*                devInfo);
//! @}

// sygvdx/hegvdx
/*! @{
    \brief Computes the size of the workspace required by #hipsolverSsygvdx, #hipsolverDsygvdx,
    #hipsolverChegvdx, and #hipsolverZhegvdx.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    itype           hipsolverEigType_t.
                    Specifies the problem type: HIPSOLVER_EIG_TYPE_1 (A*x = lambda*B*x),
                    HIPSOLVER_EIG_TYPE_2 (A*B*x = lambda*x), or HIPSOLVER_EIG_TYPE_3 (B*A*x =
                    lambda*x).
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed
                    (HIPSOLVER_EIG_MODE_VECTOR) or only the eigenvalues
                    (HIPSOLVER_EIG_MODE_NOVECTOR).
    @param[in]
    range           hipsolverEigRange_t.
                    Specifies which eigenvalues are computed: all of them
                    (HIPSOLVER_EIG_RANGE_ALL), those in the half-open interval (vl,vu]
                    (HIPSOLVER_EIG_RANGE_V), or the il-th through iu-th
                    (HIPSOLVER_EIG_RANGE_I).
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower part of the matrix A is stored. If
                    uplo indicates lower (or upper), then the upper (or lower) part of A is
                    not used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    B               pointer to type. Array on the GPU of dimension ldb*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[in]
    vl              real type. vl < vu.
                    The lower bound of the interval to be searched for eigenvalues. Ignored if
                    range is not HIPSOLVER_EIG_RANGE_V.
    @param[in]
    vu              real type. vl < vu.
                    The upper bound of the interval to be searched for eigenvalues. Ignored if
                    range is not HIPSOLVER_EIG_RANGE_V.
    @param[in]
    il              int. il = 1 if n = 0; 1 <= il <= iu otherwise.
                    The index of the smallest eigenvalue to be computed. Ignored if range is
                    not HIPSOLVER_EIG_RANGE_I.
    @param[in]
    iu              int. iu = 0 if n = 0; 1 <= il <= iu <= n otherwise.
                    The index of the largest eigenvalue to be computed. Ignored if range is
                    not HIPSOLVER_EIG_RANGE_I.
    @param[in]
    nev             pointer to an int on the host.
                    Not referenced by the rocSOLVER backend.
    @param[in]
    W               pointer to real type. Array on the GPU of dimension n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[out]
    lwork           pointer to int on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in number of elements of the matrix type. With the
                    rocSOLVER backend, it is given in bytes instead if the environment
                    variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSsygvdx_bufferSize(hipsolverHandle_t   handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDsygvdx_bufferSize(hipsolverHandle_t   handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverChegvdx_bufferSize(hipsolverHandle_t      handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZhegvdx_bufferSize(hipsolverHandle_t       handle,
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
    \brief Computes a set of the eigenvalues and, optionally, the corresponding eigenvectors of a
    generalized symmetric-definite/Hermitian-definite eigenproblem.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    itype           hipsolverEigType_t.
                    Specifies the problem type: HIPSOLVER_EIG_TYPE_1 (A*x = lambda*B*x),
                    HIPSOLVER_EIG_TYPE_2 (A*B*x = lambda*x), or HIPSOLVER_EIG_TYPE_3 (B*A*x =
                    lambda*x).
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed
                    (HIPSOLVER_EIG_MODE_VECTOR) or only the eigenvalues
                    (HIPSOLVER_EIG_MODE_NOVECTOR).
    @param[in]
    range           hipsolverEigRange_t.
                    Specifies which eigenvalues are computed: all of them
                    (HIPSOLVER_EIG_RANGE_ALL), those in the half-open interval (vl,vu]
                    (HIPSOLVER_EIG_RANGE_V), or the il-th through iu-th
                    (HIPSOLVER_EIG_RANGE_I).
    @param[in]
    uplo            hipblasFillMode_t.
                    Specifies whether the upper or lower part of the matrix A is stored. If
                    uplo indicates lower (or upper), then the upper (or lower) part of A is
                    not used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the symmetric/Hermitian matrix A. On exit, if jobz is
                    HIPSOLVER_EIG_MODE_VECTOR and devInfo = 0, the first nev columns contain
                    the eigenvectors corresponding to the computed eigenvalues; otherwise, the
                    contents of A are destroyed.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[inout]
    B               pointer to type. Array on the GPU of dimension ldb*n.
                    On entry, the symmetric/Hermitian positive definite matrix B. On exit, the
                    triangular factor of B from its Cholesky factorization.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[in]
    vl              real type. vl < vu.
                    The lower bound of the interval to be searched for eigenvalues. Ignored if
                    range is not HIPSOLVER_EIG_RANGE_V.
    @param[in]
    vu              real type. vl < vu.
                    The upper bound of the interval to be searched for eigenvalues. Ignored if
                    range is not HIPSOLVER_EIG_RANGE_V.
    @param[in]
    il              int. il = 1 if n = 0; 1 <= il <= iu otherwise.
                    The index of the smallest eigenvalue to be computed. Ignored if range is
                    not HIPSOLVER_EIG_RANGE_I.
    @param[in]
    iu              int. iu = 0 if n = 0; 1 <= il <= iu <= n otherwise.
                    The index of the largest eigenvalue to be computed. Ignored if range is
                    not HIPSOLVER_EIG_RANGE_I.
    @param[out]
    nev             pointer to an int on the host.
                    The total number of eigenvalues found: n if range is
                    HIPSOLVER_EIG_RANGE_ALL, iu - il + 1 if range is HIPSOLVER_EIG_RANGE_I,
                    and 0 <= nev <= n otherwise.
    @param[out]
    W               pointer to real type. Array on the GPU of dimension n.
                    The first nev elements contain the computed eigenvalues in ascending
                    order. The remaining elements may be used as workspace.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead.
    @param[in]
    lwork           int. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit. If devInfo = i <= n, i eigenvectors did
                    not converge. If devInfo = n + i, the leading minor of order i of B is not
                    positive definite.
                    With the rocSOLVER backend, invalid arguments are reported only through
                    the returned status, never through devInfo.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSsygvdx(hipsolverHandle_t   handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDsygvdx(hipsolverHandle_t   handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverChegvdx(hipsolverHandle_t   handle,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZhegvdx(hipsolverHandle_t   handle,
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
    \brief Computes the size of the workspace required by #hipsolverSsygvj, #hipsolverDsygvj,
    #hipsolverChegvj, and #hipsolverZhegvj.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    itype           hipsolverEigType_t.
                    Specifies the problem type: HIPSOLVER_EIG_TYPE_1 (A*x = lambda*B*x),
                    HIPSOLVER_EIG_TYPE_2 (A*B*x = lambda*x), or HIPSOLVER_EIG_TYPE_3 (B*A*x =
                    lambda*x).
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed
                    (HIPSOLVER_EIG_MODE_VECTOR) or only the eigenvalues
                    (HIPSOLVER_EIG_MODE_NOVECTOR).
    @param[in]
    uplo            hipsolverFillMode_t.
                    Specifies whether the upper or lower part of the matrix A is stored. If
                    uplo indicates lower (or upper), then the upper (or lower) part of A is
                    not used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    B               pointer to type. Array on the GPU of dimension ldb*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[in]
    W               pointer to real type. Array on the GPU of dimension n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[out]
    lwork           pointer to int on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in number of elements of the matrix type. With the
                    rocSOLVER backend, it is given in bytes instead if the environment
                    variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    @param[in]
    params          hipsolverSyevjInfo_t.
                    The configuration that will be passed to the routine. Its tolerance and
                    maximum number of sweeps are used to compute the size.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSsygvj_bufferSize(hipsolverHandle_t    handle,
                                                              hipsolverEigType_t   itype,
                                                              hipsolverEigMode_t   jobz,
                                                              hipsolverFillMode_t  uplo,
                                                              int                  n,
                                                              float*               A,
                                                              int                  lda,
                                                              float*               B,
                                                              int                  ldb,
                                                              float*               W,
                                                              int*                 lwork,
                                                              hipsolverSyevjInfo_t params);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDsygvj_bufferSize(hipsolverHandle_t    handle,
                                                              hipsolverEigType_t   itype,
                                                              hipsolverEigMode_t   jobz,
                                                              hipsolverFillMode_t  uplo,
                                                              int                  n,
                                                              double*              A,
                                                              int                  lda,
                                                              double*              B,
                                                              int                  ldb,
                                                              double*              W,
                                                              int*                 lwork,
                                                              hipsolverSyevjInfo_t params);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverChegvj_bufferSize(hipsolverHandle_t    handle,
                                                              hipsolverEigType_t   itype,
                                                              hipsolverEigMode_t   jobz,
                                                              hipsolverFillMode_t  uplo,
                                                              int                  n,
                                                              hipFloatComplex*     A,
                                                              int                  lda,
                                                              hipFloatComplex*     B,
                                                              int                  ldb,
                                                              float*               W,
                                                              int*                 lwork,
                                                              hipsolverSyevjInfo_t params);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZhegvj_bufferSize(hipsolverHandle_t    handle,
                                                              hipsolverEigType_t   itype,
                                                              hipsolverEigMode_t   jobz,
                                                              hipsolverFillMode_t  uplo,
                                                              int                  n,
                                                              hipDoubleComplex*    A,
                                                              int                  lda,
                                                              hipDoubleComplex*    B,
                                                              int                  ldb,
                                                              double*              W,
                                                              int*                 lwork,
                                                              hipsolverSyevjInfo_t params);
//! @}

/*! @{
    \brief Computes the eigenvalues and, optionally, the eigenvectors of a generalized symmetric-
    definite/Hermitian-definite eigenproblem, using the Jacobi method.

    \details
    The eigenvalues are always sorted in ascending order; the sort_eig setting of params is
    not used.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    itype           hipsolverEigType_t.
                    Specifies the problem type: HIPSOLVER_EIG_TYPE_1 (A*x = lambda*B*x),
                    HIPSOLVER_EIG_TYPE_2 (A*B*x = lambda*x), or HIPSOLVER_EIG_TYPE_3 (B*A*x =
                    lambda*x).
    @param[in]
    jobz            hipsolverEigMode_t.
                    Specifies whether the eigenvectors are computed
                    (HIPSOLVER_EIG_MODE_VECTOR) or only the eigenvalues
                    (HIPSOLVER_EIG_MODE_NOVECTOR).
    @param[in]
    uplo            hipsolverFillMode_t.
                    Specifies whether the upper or lower part of the matrix A is stored. If
                    uplo indicates lower (or upper), then the upper (or lower) part of A is
                    not used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the symmetric/Hermitian matrix A. On exit, if jobz is
                    HIPSOLVER_EIG_MODE_VECTOR, the normalized matrix Z of eigenvectors;
                    otherwise, the uplo part of A (including the diagonal) is destroyed.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[inout]
    B               pointer to type. Array on the GPU of dimension ldb*n.
                    On entry, the symmetric/Hermitian positive definite matrix B. On exit, the
                    triangular factor of B from its Cholesky factorization.
    @param[in]
    ldb             int. ldb >= n.
                    Specifies the leading dimension of B.
    @param[out]
    W               pointer to real type. Array on the GPU of dimension n.
                    The eigenvalues in ascending order.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead.
    @param[in]
    lwork           int. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit. With the rocSOLVER backend, devInfo = 1
                    if the algorithm did not converge, and devInfo = n + i if the leading
                    minor of order i of B is not positive definite.
                    With the rocSOLVER backend, invalid arguments are reported only through
                    the returned status, never through devInfo.
    @param[inout]
    params          hipsolverSyevjInfo_t.
                    The configuration created with #hipsolverCreateSyevjInfo (tolerance and
                    maximum number of sweeps). On exit, it holds the residual and the number
                    of executed sweeps, retrievable with the Get functions.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSsygvj(hipsolverHandle_t    handle,
                                                   hipsolverEigType_t   itype,
                                                   hipsolverEigMode_t   jobz,
                                                   hipsolverFillMode_t  uplo,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDsygvj(hipsolverHandle_t    handle,
                                                   hipsolverEigType_t   itype,
                                                   hipsolverEigMode_t   jobz,
                                                   hipsolverFillMode_t  uplo,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverChegvj(hipsolverHandle_t    handle,
                                                   hipsolverEigType_t   itype,
                                                   hipsolverEigMode_t   jobz,
                                                   hipsolverFillMode_t  uplo,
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

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZhegvj(hipsolverHandle_t    handle,
                                                   hipsolverEigType_t   itype,
                                                   hipsolverEigMode_t   jobz,
                                                   hipsolverFillMode_t  uplo,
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
    \brief Computes the size of the workspace required by #hipsolverSsytrd, #hipsolverDsytrd,
    #hipsolverChetrd, and #hipsolverZhetrd.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipsolverFillMode_t.
                    Specifies whether the upper or lower part of the matrix A is stored. If
                    uplo indicates lower (or upper), then the upper (or lower) part of A is
                    not used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[in]
    D               pointer to real type. Array on the GPU of dimension n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    E               pointer to real type. Array on the GPU of dimension n-1.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    tau             pointer to type. Array on the GPU of dimension n-1.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[out]
    lwork           pointer to int on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in number of elements of the matrix type. With the
                    rocSOLVER backend, it is given in bytes instead if the environment
                    variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSsytrd_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverFillMode_t uplo,
                                                              int                 n,
                                                              float*              A,
                                                              int                 lda,
                                                              float*              D,
                                                              float*              E,
                                                              float*              tau,
                                                              int*                lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDsytrd_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverFillMode_t uplo,
                                                              int                 n,
                                                              double*             A,
                                                              int                 lda,
                                                              double*             D,
                                                              double*             E,
                                                              double*             tau,
                                                              int*                lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverChetrd_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverFillMode_t uplo,
                                                              int                 n,
                                                              hipFloatComplex*    A,
                                                              int                 lda,
                                                              float*              D,
                                                              float*              E,
                                                              hipFloatComplex*    tau,
                                                              int*                lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZhetrd_bufferSize(hipsolverHandle_t   handle,
                                                              hipsolverFillMode_t uplo,
                                                              int                 n,
                                                              hipDoubleComplex*   A,
                                                              int                 lda,
                                                              double*             D,
                                                              double*             E,
                                                              hipDoubleComplex*   tau,
                                                              int*                lwork);
//! @}

/*! @{
    \brief Reduces a symmetric/Hermitian matrix A to real symmetric tridiagonal form T = Q**H * A
    * Q by an orthogonal/unitary transformation.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipsolverFillMode_t.
                    Specifies whether the upper or lower part of the matrix A is stored. If
                    uplo indicates lower (or upper), then the upper (or lower) part of A is
                    not used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the matrix A. On exit, the diagonal and the superdiagonal (if
                    upper) or subdiagonal (if lower) contain the tridiagonal form T; the
                    remaining elements of the uplo part contain the Householder vectors that
                    define Q.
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
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead.
    @param[in]
    lwork           int. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit.
                    The rocSOLVER backend always sets devInfo to 0, as the rocSOLVER function
                    it calls has no info argument; invalid arguments are reported through the
                    returned status.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSsytrd(hipsolverHandle_t   handle,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   float*              A,
                                                   int                 lda,
                                                   float*              D,
                                                   float*              E,
                                                   float*              tau,
                                                   float*              work,
                                                   int                 lwork,
                                                   int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDsytrd(hipsolverHandle_t   handle,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   double*             A,
                                                   int                 lda,
                                                   double*             D,
                                                   double*             E,
                                                   double*             tau,
                                                   double*             work,
                                                   int                 lwork,
                                                   int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverChetrd(hipsolverHandle_t   handle,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   hipFloatComplex*    A,
                                                   int                 lda,
                                                   float*              D,
                                                   float*              E,
                                                   hipFloatComplex*    tau,
                                                   hipFloatComplex*    work,
                                                   int                 lwork,
                                                   int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZhetrd(hipsolverHandle_t   handle,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   hipDoubleComplex*   A,
                                                   int                 lda,
                                                   double*             D,
                                                   double*             E,
                                                   hipDoubleComplex*   tau,
                                                   hipDoubleComplex*   work,
                                                   int                 lwork,
                                                   int*                devInfo);
//! @}

// sytrf
/*! @{
    \brief Computes the size of the workspace required by #hipsolverSsytrf, #hipsolverDsytrf,
    #hipsolverCsytrf, and #hipsolverZsytrf.

    \details
    With the rocSOLVER backend, the size is computed for an upper triangular factorization.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    The array that will be passed to the routine. Not referenced by the
                    rocSOLVER backend.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[out]
    lwork           pointer to int on the host.
                    Returns the size of the workspace work required by the matching routine.
                    The size is given in number of elements of the matrix type. With the
                    rocSOLVER backend, it is given in bytes instead if the environment
                    variable HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t
    hipsolverSsytrf_bufferSize(hipsolverHandle_t handle, int n, float* A, int lda, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t
    hipsolverDsytrf_bufferSize(hipsolverHandle_t handle, int n, double* A, int lda, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCsytrf_bufferSize(
    hipsolverHandle_t handle, int n, hipFloatComplex* A, int lda, int* lwork);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZsytrf_bufferSize(
    hipsolverHandle_t handle, int n, hipDoubleComplex* A, int lda, int* lwork);
//! @}

/*! @{
    \brief Computes the factorization of a symmetric matrix A using the Bunch-Kaufman diagonal
    pivoting method.

    @param[in]
    handle          hipsolverHandle_t.
    @param[in]
    uplo            hipsolverFillMode_t.
                    Specifies whether the upper or lower part of the matrix A is stored. If
                    uplo indicates lower (or upper), then the upper (or lower) part of A is
                    not used.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[inout]
    A               pointer to type. Array on the GPU of dimension lda*n.
                    On entry, the symmetric matrix A. On exit, the block diagonal matrix D and
                    the multipliers needed to compute U or L.
    @param[in]
    lda             int. lda >= n.
                    Specifies the leading dimension of A.
    @param[out]
    ipiv            pointer to int. Array on the GPU of dimension n.
                    The pivot indices (1-based) describing the interchanges and the block
                    structure of D.
    @param[inout]
    work            pointer to type. Workspace array on the GPU of the size returned by the
                    matching _bufferSize function (see lwork for the units).
                    If work is null or lwork is 0, the rocSOLVER backend uses a workspace
                    managed by the handle instead.
    @param[in]
    lwork           int. lwork >= 0.
                    Size of work, as returned by the matching _bufferSize function. In number
                    of elements of the matrix type (in bytes if the environment variable
                    HIPSOLVER_BUFFERSIZE_RETURN_BYTES is set, with the rocSOLVER backend).
    @param[out]
    devInfo         pointer to an int on the GPU.
                    If devInfo = 0, successful exit. If devInfo = i > 0, D is singular; D[i,i]
                    is the first diagonal zero.
                    With the rocSOLVER backend, invalid arguments are reported only through
                    the returned status, never through devInfo.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSsytrf(hipsolverHandle_t   handle,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   float*              A,
                                                   int                 lda,
                                                   int*                ipiv,
                                                   float*              work,
                                                   int                 lwork,
                                                   int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverDsytrf(hipsolverHandle_t   handle,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   double*             A,
                                                   int                 lda,
                                                   int*                ipiv,
                                                   double*             work,
                                                   int                 lwork,
                                                   int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverCsytrf(hipsolverHandle_t   handle,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   hipFloatComplex*    A,
                                                   int                 lda,
                                                   int*                ipiv,
                                                   hipFloatComplex*    work,
                                                   int                 lwork,
                                                   int*                devInfo);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverZsytrf(hipsolverHandle_t   handle,
                                                   hipsolverFillMode_t uplo,
                                                   int                 n,
                                                   hipDoubleComplex*   A,
                                                   int                 lda,
                                                   int*                ipiv,
                                                   hipDoubleComplex*   work,
                                                   int                 lwork,
                                                   int*                devInfo);
//! @}

#ifdef __cplusplus
}
#endif

#endif // HIPSOLVER_FUNCTIONS_H

/* ************************************************************************
 * Copyright (C) 2023-2025 Advanced Micro Devices, Inc.
 * ************************************************************************ */

#ifndef HIPSOLVER_SPARSE_H
#define HIPSOLVER_SPARSE_H

#include "hipsolver-types.h"

typedef void* hipsolverSpHandle_t;

typedef void* hipsparseMatDescr_t;

#ifdef __cplusplus
extern "C" {
#endif

/*! \brief Creates a hipsolverSpHandle_t for the sparse API.

    \details
    If hipSOLVER was built without rocSPARSE and it, or CHOLMOD, cannot be loaded at
    runtime, the rocSOLVER backend returns HIPSOLVER_STATUS_NOT_SUPPORTED.

    @param[out]
    handle          pointer to hipsolverSpHandle_t on the host.
                    Returns the created handle. It must be released with #hipsolverSpDestroy.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSpCreate(hipsolverSpHandle_t* handle);

/*! \brief Destroys a hipsolverSpHandle_t created with #hipsolverSpCreate and releases
    the resources it holds.

    @param[in]
    handle          hipsolverSpHandle_t.
                    The handle to destroy.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSpDestroy(hipsolverSpHandle_t handle);

/*! \brief Sets the stream used by the sparse API handle.

    \details
    With the rocSOLVER backend, the stream is set on both the internal rocBLAS and
    rocSPARSE handles. If setting the rocSPARSE stream fails, the previous rocBLAS
    stream is restored and HIPSOLVER_STATUS_INTERNAL_ERROR is returned.

    @param[in]
    handle          hipsolverSpHandle_t.
    @param[in]
    streamId        hipStream_t.
                    The stream to use for subsequent calls with handle.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSpSetStream(hipsolverSpHandle_t handle,
                                                        hipStream_t         streamId);

// linear solver based on Cholesky
/*! @{
    \brief Solves the linear system A*x = b, where A is a sparse symmetric positive
    definite matrix in CSR format, using a sparse Cholesky factorization. All arrays
    reside on the GPU.

    \details
    With the rocSOLVER backend, the reordering and symbolic analysis are computed on the
    host with CHOLMOD (the sparsity pattern of A is copied to the host), and the numerical
    factorization and solve are computed on the GPU with rocsolver_<t>csrrf_analysis,
    rocsolver_<t>csrrf_refactchol, and rocsolver_<t>csrrf_solve. The strictly upper
    triangular entries of A are not referenced by the numerical factorization. If
    reorder is not 0, A must be given with its full symmetric sparsity pattern.

    @param[in]
    handle          hipsolverSpHandle_t.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    nnzA            int. nnzA >= 0.
                    The number of non-zero elements of A.
    @param[in]
    descrA          hipsparseMatDescr_t.
                    The descriptor of A. The matrix type must be general (otherwise
                    HIPSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED is returned), and the index base
                    must be zero or one.
    @param[in]
    csrVal          pointer to type. Array on the GPU of dimension nnzA.
                    The values of the non-zero elements of A.
    @param[in]
    csrRowPtr       pointer to int. Array on the GPU of dimension n+1.
                    The positions of the beginning of each row in csrColInd and csrVal.
                    The last element is nnzA plus the index base.
    @param[in]
    csrColInd       pointer to int. Array on the GPU of dimension nnzA.
                    The column indices of the non-zero elements of A, sorted by row and by
                    column within each row.
    @param[in]
    b               pointer to type. Array on the GPU of dimension n.
                    The right-hand side vector.
    @param[in]
    tolerance       real type.
                    In cuSOLVER, the tolerance used to decide singularity. The rocSOLVER
                    backend does not use it to decide singularity; if tolerance > 0, it is passed
                    to CHOLMOD's cholmod_drop during the host-side symbolic analysis.
    @param[in]
    reorder         int. 0 <= reorder <= 3.
                    The fill-reducing reordering. 0: no reordering. With the rocSOLVER backend,
                    1 and 2 use CHOLMOD's AMD ordering and 3 uses METIS (cuSOLVER uses symrcm,
                    symamd, and csrmetisnd, respectively).
    @param[out]
    x               pointer to type. Array on the GPU of dimension n.
                    The solution vector. b is copied into x before the solve.
    @param[out]
    singularity     pointer to int on the host.
                    -1 if A is symmetric positive definite. The rocSOLVER backend always
                    returns -1, as it does not detect a matrix that is not positive definite.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSpScsrlsvchol(hipsolverSpHandle_t       handle,
                                                          int                       n,
                                                          int                       nnzA,
                                                          const hipsparseMatDescr_t descrA,
                                                          const float*              csrVal,
                                                          const int*                csrRowPtr,
                                                          const int*                csrColInd,
                                                          const float*              b,
                                                          float                     tolerance,
                                                          int                       reorder,
                                                          float*                    x,
                                                          int*                      singularity);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSpDcsrlsvchol(hipsolverSpHandle_t       handle,
                                                          int                       n,
                                                          int                       nnzA,
                                                          const hipsparseMatDescr_t descrA,
                                                          const double*             csrVal,
                                                          const int*                csrRowPtr,
                                                          const int*                csrColInd,
                                                          const double*             b,
                                                          double                    tolerance,
                                                          int                       reorder,
                                                          double*                   x,
                                                          int*                      singularity);
//! @}

/*! @{
    \brief Solves the linear system A*x = b, where A is a sparse symmetric positive
    definite matrix in CSR format, using a sparse Cholesky factorization. All arrays
    reside on the host.

    \details
    With the rocSOLVER backend, the factorization and solve are computed on the host with
    CHOLMOD, in double precision for both variants. Only the lower triangular part of A
    is referenced.

    @param[in]
    handle          hipsolverSpHandle_t.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    nnzA            int. nnzA >= 0.
                    The number of non-zero elements of A.
    @param[in]
    descrA          hipsparseMatDescr_t.
                    The descriptor of A. The matrix type must be general (otherwise
                    HIPSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED is returned), and the index base
                    must be zero or one.
    @param[in]
    csrVal          pointer to type. Array on the host of dimension nnzA.
                    The values of the non-zero elements of A.
    @param[in]
    csrRowPtr       pointer to int. Array on the host of dimension n+1.
                    The positions of the beginning of each row in csrColInd and csrVal.
                    The last element is nnzA plus the index base.
    @param[in]
    csrColInd       pointer to int. Array on the host of dimension nnzA.
                    The column indices of the non-zero elements of A, sorted by row and by
                    column within each row.
    @param[in]
    b               pointer to type. Array on the host of dimension n.
                    The right-hand side vector.
    @param[in]
    tolerance       real type.
                    In cuSOLVER, the tolerance used to decide singularity. With the rocSOLVER
                    backend, if tolerance > 0, the entries of A with magnitude <= tolerance are
                    dropped (CHOLMOD's cholmod_drop) before the factorization; it is not used to
                    decide singularity.
    @param[in]
    reorder         int. 0 <= reorder <= 3.
                    The fill-reducing reordering. 0: no reordering. With the rocSOLVER backend,
                    1 and 2 use CHOLMOD's AMD ordering and 3 uses METIS (cuSOLVER uses symrcm,
                    symamd, and csrmetisnd, respectively).
    @param[out]
    x               pointer to type. Array on the host of dimension n.
                    The solution vector. Not written if A is not positive definite.
    @param[out]
    singularity     pointer to int on the host.
                    If singularity = -1, A is symmetric positive definite.
                    If singularity = k >= 0, A is not positive definite and the Cholesky
                    factorization failed at column k (0-based) of the reordered matrix.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSpScsrlsvcholHost(hipsolverSpHandle_t       handle,
                                                              int                       n,
                                                              int                       nnzA,
                                                              const hipsparseMatDescr_t descrA,
                                                              const float*              csrVal,
                                                              const int*                csrRowPtr,
                                                              const int*                csrColInd,
                                                              const float*              b,
                                                              float                     tolerance,
                                                              int                       reorder,
                                                              float*                    x,
                                                              int* singularity);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSpDcsrlsvcholHost(hipsolverSpHandle_t       handle,
                                                              int                       n,
                                                              int                       nnzA,
                                                              const hipsparseMatDescr_t descrA,
                                                              const double*             csrVal,
                                                              const int*                csrRowPtr,
                                                              const int*                csrColInd,
                                                              const double*             b,
                                                              double                    tolerance,
                                                              int                       reorder,
                                                              double*                   x,
                                                              int* singularity);
//! @}

// linear solver based on QR
/*! @{
    \brief Solves the linear system A*x = b, where A is a sparse square matrix in CSR
    format, using a QR factorization. All arrays reside on the GPU.

    \details
    The rocSOLVER backend converts A into a dense n-by-n matrix in temporary GPU memory
    and solves the system with the dense least-squares solver rocsolver_<t>gels, so
    tolerance and reorder are not used.

    @param[in]
    handle          hipsolverSpHandle_t.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of the matrix A.
    @param[in]
    nnz             int. nnz >= 0.
                    The number of non-zero elements of A.
    @param[in]
    descrA          hipsparseMatDescr_t.
                    The descriptor of A. The matrix type must be general (otherwise
                    HIPSOLVER_STATUS_MATRIX_TYPE_NOT_SUPPORTED is returned), and the index base
                    must be zero or one.
    @param[in]
    csrVal          pointer to type. Array on the GPU of dimension nnz.
                    The values of the non-zero elements of A.
    @param[in]
    csrRowPts       pointer to int. Array on the GPU of dimension n+1.
                    The positions of the beginning of each row in csrColInd and csrVal.
                    The last element is nnz plus the index base.
    @param[in]
    csrColInd       pointer to int. Array on the GPU of dimension nnz.
                    The column indices of the non-zero elements of A, sorted by row and by
                    column within each row.
    @param[in]
    b               pointer to type. Array on the GPU of dimension n.
                    The right-hand side vector.
    @param[in]
    tolerance       double.
                    In cuSOLVER, the tolerance used to decide singularity. Not used by the
                    rocSOLVER backend.
    @param[in]
    reorder         int. 0 <= reorder <= 3.
                    In cuSOLVER, the fill-reducing reordering (0: none). Not used by the
                    rocSOLVER backend; its complex variants return HIPSOLVER_STATUS_INVALID_VALUE
                    if reorder is outside [0, 3].
    @param[out]
    x               pointer to type. Array on the GPU of dimension n.
                    The solution vector. b is copied into x before the solve; if A is singular
                    the solution is not computed.
    @param[out]
    singularity     pointer to int on the host.
                    If singularity = -1, A is nonsingular.
                    If singularity = j >= 0, A is singular and R(j,j) (0-based) is the first
                    zero diagonal element of the triangular factor R. The rocSOLVER backend
                    checks for exact zeros, not against tolerance.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSpScsrlsvqr(hipsolverSpHandle_t       handle,
                                                        int                       n,
                                                        int                       nnz,
                                                        const hipsparseMatDescr_t descrA,
                                                        const float*              csrVal,
                                                        const int*                csrRowPts,
                                                        const int*                csrColInd,
                                                        const float*              b,
                                                        double                    tolerance,
                                                        int                       reorder,
                                                        float*                    x,
                                                        int*                      singularity);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSpDcsrlsvqr(hipsolverSpHandle_t       handle,
                                                        int                       n,
                                                        int                       nnz,
                                                        const hipsparseMatDescr_t descrA,
                                                        const double*             csrVal,
                                                        const int*                csrRowPts,
                                                        const int*                csrColInd,
                                                        const double*             b,
                                                        double                    tolerance,
                                                        int                       reorder,
                                                        double*                   x,
                                                        int*                      singularity);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSpCcsrlsvqr(hipsolverSpHandle_t       handle,
                                                        int                       n,
                                                        int                       nnz,
                                                        const hipsparseMatDescr_t descrA,
                                                        const hipFloatComplex*    csrVal,
                                                        const int*                csrRowPts,
                                                        const int*                csrColInd,
                                                        const hipFloatComplex*    b,
                                                        double                    tolerance,
                                                        int                       reorder,
                                                        hipFloatComplex*          x,
                                                        int*                      singularity);

HIPSOLVER_EXPORT hipsolverStatus_t hipsolverSpZcsrlsvqr(hipsolverSpHandle_t       handle,
                                                        int                       n,
                                                        int                       nnz,
                                                        const hipsparseMatDescr_t descrA,
                                                        const hipDoubleComplex*   csrVal,
                                                        const int*                csrRowPts,
                                                        const int*                csrColInd,
                                                        const hipDoubleComplex*   b,
                                                        double                    tolerance,
                                                        int                       reorder,
                                                        hipDoubleComplex*         x,
                                                        int*                      singularity);
//! @}

#ifdef __cplusplus
}
#endif

#endif // HIPSOLVER_SPARSE_H

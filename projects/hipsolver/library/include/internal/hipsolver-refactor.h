/* ************************************************************************
 * Copyright (C) 2023-2024 Advanced Micro Devices, Inc.
 * ************************************************************************ */

#ifndef HIPSOLVER_REFACTOR_H
#define HIPSOLVER_REFACTOR_H

#include "hipsolver-types.h"

typedef void* hipsolverRfHandle_t;

typedef enum
{
    HIPSOLVERRF_FACTORIZATION_ALG0 = 0,
    HIPSOLVERRF_FACTORIZATION_ALG1 = 1,
    HIPSOLVERRF_FACTORIZATION_ALG2 = 2,
} hipsolverRfFactorization_t;

typedef enum
{
    HIPSOLVERRF_MATRIX_FORMAT_CSR = 0,
    HIPSOLVERRF_MATRIX_FORMAT_CSC = 1,
} hipsolverRfMatrixFormat_t;

typedef enum
{
    HIPSOLVERRF_NUMERIC_BOOST_NOT_USED = 0,
    HIPSOLVERRF_NUMERIC_BOOST_USED     = 1,
} hipsolverRfNumericBoostReport_t;

typedef enum
{
    HIPSOLVERRF_RESET_VALUES_FAST_MODE_OFF = 0,
    HIPSOLVERRF_RESET_VALUES_FAST_MODE_ON  = 1,
} hipsolverRfResetValuesFastMode_t;

typedef enum
{
    HIPSOLVERRF_TRIANGULAR_SOLVE_ALG1 = 1,
    HIPSOLVERRF_TRIANGULAR_SOLVE_ALG2 = 2,
    HIPSOLVERRF_TRIANGULAR_SOLVE_ALG3 = 3,
} hipsolverRfTriangularSolve_t;

typedef enum
{
    HIPSOLVERRF_UNIT_DIAGONAL_STORED_L  = 0,
    HIPSOLVERRF_UNIT_DIAGONAL_STORED_U  = 1,
    HIPSOLVERRF_UNIT_DIAGONAL_ASSUMED_L = 2,
    HIPSOLVERRF_UNIT_DIAGONAL_ASSUMED_U = 3,
} hipsolverRfUnitDiagonal_t;

#ifdef __cplusplus
extern "C" {
#endif

/*! \brief Creates a hipsolverRfHandle_t for the refactorization API.

    @param[out]
    handle          pointer to hipsolverRfHandle_t on the host.
                    Returns the created handle. It must be released with #hipsolverRfDestroy.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverRfCreate(hipsolverRfHandle_t* handle);

/*! \brief Destroys a hipsolverRfHandle_t created with #hipsolverRfCreate and releases
    the resources it holds. With the rocSOLVER backend, this includes the arrays returned
    by #hipsolverRfAccessBundledFactorsDevice, #hipsolverRfExtractBundledFactorsHost, and
    #hipsolverRfExtractSplitFactorsHost.

    @param[in]
    handle          hipsolverRfHandle_t.
                    The handle to destroy.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverRfDestroy(hipsolverRfHandle_t handle);

// non-batched routines
/*! \brief Initializes the refactorization handle with the matrix A of the first linear
    system, its LU factors, and the permutations P and Q, all given in GPU memory.

    \details
    The factorization P*A*Q = L*U is computed beforehand by the user. All matrices are in
    CSR format with zero-based indices, and L must store its unit diagonal explicitly.
    With the rocSOLVER backend, A, P, and Q are copied into GPU memory owned by the
    handle, and L and U are combined (rocsolver_dcsrrf_sumlu) into the bundled matrix
    M = (L - I) + U, also owned by the handle.

    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of A.
    @param[in]
    nnzA            int. nnzA >= 0.
                    The number of non-zero elements of A.
    @param[in]
    csrRowPtrA      pointer to int. Array on the GPU of dimension n+1.
                    The positions of the beginning of each row of A in csrColIndA and
                    csrValA. The last element is nnzA.
    @param[in]
    csrColIndA      pointer to int. Array on the GPU of dimension nnzA.
                    The column indices of the non-zero elements of A, sorted by row and by
                    column within each row.
    @param[in]
    csrValA         pointer to double. Array on the GPU of dimension nnzA.
                    The values of the non-zero elements of A.
    @param[in]
    nnzL            int. nnzL >= n.
                    The number of non-zero elements of L, including its unit diagonal.
    @param[in]
    csrRowPtrL      pointer to int. Array on the GPU of dimension n+1.
                    The positions of the beginning of each row of L in csrColIndL and
                    csrValL. The last element is nnzL.
    @param[in]
    csrColIndL      pointer to int. Array on the GPU of dimension nnzL.
                    The column indices of the non-zero elements of L, sorted by row and by
                    column within each row.
    @param[in]
    csrValL         pointer to double. Array on the GPU of dimension nnzL.
                    The values of the non-zero elements of the unit lower triangular factor L.
    @param[in]
    nnzU            int. nnzU >= 0.
                    The number of non-zero elements of U.
    @param[in]
    csrRowPtrU      pointer to int. Array on the GPU of dimension n+1.
                    The positions of the beginning of each row of U in csrColIndU and
                    csrValU. The last element is nnzU.
    @param[in]
    csrColIndU      pointer to int. Array on the GPU of dimension nnzU.
                    The column indices of the non-zero elements of U, sorted by row and by
                    column within each row.
    @param[in]
    csrValU         pointer to double. Array on the GPU of dimension nnzU.
                    The values of the non-zero elements of the upper triangular factor U.
    @param[in]
    P               pointer to int. Array on the GPU of dimension n.
                    The left (row) permutation, often associated with pivoting.
    @param[in]
    Q               pointer to int. Array on the GPU of dimension n.
                    The right (column) permutation, often associated with reordering to
                    minimize fill-in.
    @param[inout]
    handle          hipsolverRfHandle_t.
                    The handle to initialize.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverRfSetupDevice(int                 n,
                                                          int                 nnzA,
                                                          int*                csrRowPtrA,
                                                          int*                csrColIndA,
                                                          double*             csrValA,
                                                          int                 nnzL,
                                                          int*                csrRowPtrL,
                                                          int*                csrColIndL,
                                                          double*             csrValL,
                                                          int                 nnzU,
                                                          int*                csrRowPtrU,
                                                          int*                csrColIndU,
                                                          double*             csrValU,
                                                          int*                P,
                                                          int*                Q,
                                                          hipsolverRfHandle_t handle);

/*! \brief Initializes the refactorization handle with the matrix A of the first linear
    system, its LU factors, and the permutations P and Q, all given in host memory.

    \details
    The factorization P*A*Q = L*U is computed beforehand by the user. All matrices are in
    CSR format with zero-based indices, and L must store its unit diagonal explicitly.
    With the rocSOLVER backend, all input arrays are copied into GPU memory owned by the
    handle, and L and U are combined (rocsolver_dcsrrf_sumlu) into the bundled matrix
    M = (L - I) + U. The input arrays are not referenced after the call returns.

    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of A.
    @param[in]
    nnzA            int. nnzA >= 0.
                    The number of non-zero elements of A.
    @param[in]
    h_csrRowPtrA    pointer to int. Array on the host of dimension n+1.
                    The positions of the beginning of each row of A in h_csrColIndA and
                    h_csrValA. The last element is nnzA.
    @param[in]
    h_csrColIndA    pointer to int. Array on the host of dimension nnzA.
                    The column indices of the non-zero elements of A, sorted by row and by
                    column within each row.
    @param[in]
    h_csrValA       pointer to double. Array on the host of dimension nnzA.
                    The values of the non-zero elements of A.
    @param[in]
    nnzL            int. nnzL >= n.
                    The number of non-zero elements of L, including its unit diagonal.
    @param[in]
    h_csrRowPtrL    pointer to int. Array on the host of dimension n+1.
                    The positions of the beginning of each row of L in h_csrColIndL and
                    h_csrValL. The last element is nnzL.
    @param[in]
    h_csrColIndL    pointer to int. Array on the host of dimension nnzL.
                    The column indices of the non-zero elements of L, sorted by row and by
                    column within each row.
    @param[in]
    h_csrValL       pointer to double. Array on the host of dimension nnzL.
                    The values of the non-zero elements of the unit lower triangular factor L.
    @param[in]
    nnzU            int. nnzU >= 0.
                    The number of non-zero elements of U.
    @param[in]
    h_csrRowPtrU    pointer to int. Array on the host of dimension n+1.
                    The positions of the beginning of each row of U in h_csrColIndU and
                    h_csrValU. The last element is nnzU.
    @param[in]
    h_csrColIndU    pointer to int. Array on the host of dimension nnzU.
                    The column indices of the non-zero elements of U, sorted by row and by
                    column within each row.
    @param[in]
    h_csrValU       pointer to double. Array on the host of dimension nnzU.
                    The values of the non-zero elements of the upper triangular factor U.
    @param[in]
    h_P             pointer to int. Array on the host of dimension n.
                    The left (row) permutation, often associated with pivoting.
    @param[in]
    h_Q             pointer to int. Array on the host of dimension n.
                    The right (column) permutation, often associated with reordering to
                    minimize fill-in.
    @param[inout]
    handle          hipsolverRfHandle_t.
                    The handle to initialize.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverRfSetupHost(int                 n,
                                                        int                 nnzA,
                                                        int*                h_csrRowPtrA,
                                                        int*                h_csrColIndA,
                                                        double*             h_csrValA,
                                                        int                 nnzL,
                                                        int*                h_csrRowPtrL,
                                                        int*                h_csrColIndL,
                                                        double*             h_csrValL,
                                                        int                 nnzU,
                                                        int*                h_csrRowPtrU,
                                                        int*                h_csrColIndU,
                                                        double*             h_csrValU,
                                                        int*                h_P,
                                                        int*                h_Q,
                                                        hipsolverRfHandle_t handle);

/*! \brief Gives direct access to the bundled LU factors M = (L - I) + U stored in the
    handle, in GPU memory.

    \details
    The returned arrays are owned by the handle and must not be freed. With the rocSOLVER
    backend, they remain valid until #hipsolverRfDestroy, or until #hipsolverRfSetupDevice
    or #hipsolverRfSetupHost is called with different sizes, and
    HIPSOLVER_STATUS_INTERNAL_ERROR is returned if no setup function has been called.

    @param[in]
    handle          hipsolverRfHandle_t.
    @param[out]
    nnzM            pointer to int on the host.
                    Returns the number of non-zero elements of M, nnzM = nnzL - n + nnzU.
    @param[out]
    Mp              pointer to int* on the host.
                    On exit, *Mp points to an array on the GPU of dimension n+1 holding the
                    positions of the beginning of each row of M in *Mi and *Mx.
    @param[out]
    Mi              pointer to int* on the host.
                    On exit, *Mi points to an array on the GPU of dimension nnzM holding the
                    column indices of the non-zero elements of M.
    @param[out]
    Mx              pointer to double* on the host.
                    On exit, *Mx points to an array on the GPU of dimension nnzM holding the
                    values of the non-zero elements of M.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverRfAccessBundledFactorsDevice(
    hipsolverRfHandle_t handle, int* nnzM, int** Mp, int** Mi, double** Mx);

/*! \brief Performs the analysis phase of the LU refactorization of the matrix given to
    #hipsolverRfSetupDevice or #hipsolverRfSetupHost.

    \details
    With the rocSOLVER backend, this calls rocsolver_dcsrrf_analysis, and
    HIPSOLVER_STATUS_INTERNAL_ERROR is returned if no setup function has been called.

    @param[inout]
    handle          hipsolverRfHandle_t.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverRfAnalyze(hipsolverRfHandle_t handle);

/*! \brief Copies the bundled LU factors M = (L - I) + U stored in the handle to host
    memory.

    \details
    The returned arrays are owned by the handle and must not be freed; they are
    overwritten by the next call. With the rocSOLVER backend, they remain valid until
    #hipsolverRfDestroy, or until #hipsolverRfSetupDevice or #hipsolverRfSetupHost is
    called with different sizes, and HIPSOLVER_STATUS_INTERNAL_ERROR is returned if no
    setup function has been called.

    @param[in]
    handle          hipsolverRfHandle_t.
    @param[out]
    h_nnzM          pointer to int on the host.
                    Returns the number of non-zero elements of M, nnzL - n + nnzU.
    @param[out]
    h_Mp            pointer to int* on the host.
                    On exit, *h_Mp points to an array on the host of dimension n+1 holding
                    the positions of the beginning of each row of M in *h_Mi and *h_Mx.
    @param[out]
    h_Mi            pointer to int* on the host.
                    On exit, *h_Mi points to an array on the host of dimension h_nnzM
                    holding the column indices of the non-zero elements of M.
    @param[out]
    h_Mx            pointer to double* on the host.
                    On exit, *h_Mx points to an array on the host of dimension h_nnzM
                    holding the values of the non-zero elements of M.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverRfExtractBundledFactorsHost(
    hipsolverRfHandle_t handle, int* h_nnzM, int** h_Mp, int** h_Mi, double** h_Mx);

/*! \brief Copies the LU factors L and U stored in the handle, as separate matrices, to
    host memory.

    \details
    L is returned with its unit diagonal stored explicitly. The returned arrays are owned
    by the handle and must not be freed; they are overwritten by the next call. With the
    rocSOLVER backend, the factors are split on the GPU (rocsolver_dcsrrf_splitlu) and
    then copied; the arrays remain valid until #hipsolverRfDestroy, or until
    #hipsolverRfSetupDevice or #hipsolverRfSetupHost is called with different sizes, and
    HIPSOLVER_STATUS_INTERNAL_ERROR is returned if no setup function has been called.

    @param[in]
    handle          hipsolverRfHandle_t.
    @param[out]
    h_nnzL          pointer to int on the host.
                    Returns the number of non-zero elements of L, including its unit diagonal.
    @param[out]
    h_Lp            pointer to int* on the host.
                    On exit, *h_Lp points to an array on the host of dimension n+1 holding
                    the positions of the beginning of each row of L in *h_Li and *h_Lx.
    @param[out]
    h_Li            pointer to int* on the host.
                    On exit, *h_Li points to an array on the host of dimension h_nnzL
                    holding the column indices of the non-zero elements of L.
    @param[out]
    h_Lx            pointer to double* on the host.
                    On exit, *h_Lx points to an array on the host of dimension h_nnzL
                    holding the values of the non-zero elements of L.
    @param[out]
    h_nnzU          pointer to int on the host.
                    Returns the number of non-zero elements of U.
    @param[out]
    h_Up            pointer to int* on the host.
                    On exit, *h_Up points to an array on the host of dimension n+1 holding
                    the positions of the beginning of each row of U in *h_Ui and *h_Ux.
    @param[out]
    h_Ui            pointer to int* on the host.
                    On exit, *h_Ui points to an array on the host of dimension h_nnzU
                    holding the column indices of the non-zero elements of U.
    @param[out]
    h_Ux            pointer to double* on the host.
                    On exit, *h_Ux points to an array on the host of dimension h_nnzU
                    holding the values of the non-zero elements of U.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverRfExtractSplitFactorsHost(hipsolverRfHandle_t handle,
                                                                      int*                h_nnzL,
                                                                      int**               h_Lp,
                                                                      int**               h_Li,
                                                                      double**            h_Lx,
                                                                      int*                h_nnzU,
                                                                      int**               h_Up,
                                                                      int**               h_Ui,
                                                                      double**            h_Ux);

/*! \brief Gets the algorithms used by #hipsolverRfRefactor and #hipsolverRfSolve.

    \details
    The rocSOLVER backend always returns HIPSOLVERRF_FACTORIZATION_ALG0 and
    HIPSOLVERRF_TRIANGULAR_SOLVE_ALG1, as #hipsolverRfSetAlgs is not supported.

    @param[in]
    handle          hipsolverRfHandle_t.
    @param[out]
    fact_alg        pointer to hipsolverRfFactorization_t on the host.
                    Returns the refactorization algorithm.
    @param[out]
    solve_alg       pointer to hipsolverRfTriangularSolve_t on the host.
                    Returns the triangular solve algorithm.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverRfGet_Algs(hipsolverRfHandle_t           handle,
                                                       hipsolverRfFactorization_t*   fact_alg,
                                                       hipsolverRfTriangularSolve_t* solve_alg);

/*! \brief Gets the matrix format used by the setup, reset, and extract functions.

    \details
    The rocSOLVER backend always returns HIPSOLVERRF_MATRIX_FORMAT_CSR and
    HIPSOLVERRF_UNIT_DIAGONAL_STORED_L, as #hipsolverRfSetMatrixFormat is not supported.

    @param[in]
    handle          hipsolverRfHandle_t.
    @param[out]
    format          pointer to hipsolverRfMatrixFormat_t on the host.
                    Returns the matrix format.
    @param[out]
    diag            pointer to hipsolverRfUnitDiagonal_t on the host.
                    Returns how the unit diagonal is stored.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverRfGetMatrixFormat(hipsolverRfHandle_t        handle,
                                                              hipsolverRfMatrixFormat_t* format,
                                                              hipsolverRfUnitDiagonal_t* diag);

/*! \brief Reports whether numeric boosting of pivots was used.

    \details
    The rocSOLVER backend always returns HIPSOLVERRF_NUMERIC_BOOST_NOT_USED.

    @param[in]
    handle          hipsolverRfHandle_t.
    @param[out]
    report          pointer to hipsolverRfNumericBoostReport_t on the host.
                    Returns the boosting report.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverRfGetNumericBoostReport(
    hipsolverRfHandle_t handle, hipsolverRfNumericBoostReport_t* report);

/*! \brief Gets the values used to detect a zero pivot and to boost it.

    \details
    The rocSOLVER backend always returns 0.0 for both values, as
    #hipsolverRfSetNumericProperties is not supported.

    @param[in]
    handle          hipsolverRfHandle_t.
    @param[out]
    zero            pointer to double on the host.
                    Returns the value below which a pivot is flagged as zero.
    @param[out]
    boost           pointer to double on the host.
                    Returns the value substituted for a flagged zero pivot.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverRfGetNumericProperties(hipsolverRfHandle_t handle,
                                                                   double*             zero,
                                                                   double*             boost);

/*! \brief Gets the mode used by #hipsolverRfResetValues.

    \details
    The rocSOLVER backend always returns HIPSOLVERRF_RESET_VALUES_FAST_MODE_OFF, as
    #hipsolverRfSetResetValuesFastMode is not supported.

    @param[in]
    handle          hipsolverRfHandle_t.
    @param[out]
    fastMode        pointer to hipsolverRfResetValuesFastMode_t on the host.
                    Returns the mode.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverRfGetResetValuesFastMode(
    hipsolverRfHandle_t handle, hipsolverRfResetValuesFastMode_t* fastMode);

/*! \brief Computes the LU refactorization of the current matrix A, reusing the analysis
    from #hipsolverRfAnalyze.

    \details
    A is the matrix given to the setup function or, if called since, to
    #hipsolverRfResetValues. With the rocSOLVER backend, this calls
    rocsolver_dcsrrf_refactlu, and HIPSOLVER_STATUS_INTERNAL_ERROR is returned if no setup
    function has been called.

    @param[inout]
    handle          hipsolverRfHandle_t.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverRfRefactor(hipsolverRfHandle_t handle);

/*! \brief Replaces the values of the matrix A stored in the handle with those of a new
    matrix with the same sparsity pattern.

    \details
    The sparsity pattern of A and the permutations P and Q must be the same as those
    given to the setup function. With the rocSOLVER backend, n and nnzA must match the
    setup values (otherwise HIPSOLVER_STATUS_INVALID_VALUE is returned), only csrValA is
    copied, and csrRowPtrA, csrColIndA, P, and Q must be non-null but are not referenced.

    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of A.
    @param[in]
    nnzA            int. nnzA >= 0.
                    The number of non-zero elements of A.
    @param[in]
    csrRowPtrA      pointer to int. Array on the GPU of dimension n+1.
                    The positions of the beginning of each row of A in csrColIndA and
                    csrValA. The last element is nnzA.
    @param[in]
    csrColIndA      pointer to int. Array on the GPU of dimension nnzA.
                    The column indices of the non-zero elements of A, sorted by row and by
                    column within each row.
    @param[in]
    csrValA         pointer to double. Array on the GPU of dimension nnzA.
                    The new values of the non-zero elements of A.
    @param[in]
    P               pointer to int. Array on the GPU of dimension n.
                    The left (row) permutation.
    @param[in]
    Q               pointer to int. Array on the GPU of dimension n.
                    The right (column) permutation.
    @param[inout]
    handle          hipsolverRfHandle_t.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverRfResetValues(int                 n,
                                                          int                 nnzA,
                                                          int*                csrRowPtrA,
                                                          int*                csrColIndA,
                                                          double*             csrValA,
                                                          int*                P,
                                                          int*                Q,
                                                          hipsolverRfHandle_t handle);

/*! \brief Sets the algorithms used by #hipsolverRfRefactor and #hipsolverRfSolve.

    \details
    Not supported by the rocSOLVER backend, which returns HIPSOLVER_STATUS_NOT_SUPPORTED.

    @param[in]
    handle          hipsolverRfHandle_t.
    @param[in]
    fact_alg        hipsolverRfFactorization_t.
                    The refactorization algorithm.
    @param[in]
    solve_alg       hipsolverRfTriangularSolve_t.
                    The triangular solve algorithm.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverRfSetAlgs(hipsolverRfHandle_t          handle,
                                                      hipsolverRfFactorization_t   fact_alg,
                                                      hipsolverRfTriangularSolve_t solve_alg);

/*! \brief Sets the matrix format used by the setup, reset, and extract functions.

    \details
    Not supported by the rocSOLVER backend, which returns HIPSOLVER_STATUS_NOT_SUPPORTED.

    @param[in]
    handle          hipsolverRfHandle_t.
    @param[in]
    format          hipsolverRfMatrixFormat_t.
                    The matrix format.
    @param[in]
    diag            hipsolverRfUnitDiagonal_t.
                    Specifies how the unit diagonal is stored.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverRfSetMatrixFormat(hipsolverRfHandle_t       handle,
                                                              hipsolverRfMatrixFormat_t format,
                                                              hipsolverRfUnitDiagonal_t diag);

/*! \brief Sets the values used to detect a zero pivot and to boost it.

    \details
    Not supported by the rocSOLVER backend, which returns HIPSOLVER_STATUS_NOT_SUPPORTED.

    @param[in]
    handle          hipsolverRfHandle_t.
    @param[in]
    effective_zero  double.
                    The value below which a pivot is flagged as zero.
    @param[in]
    boost_val       double.
                    The value substituted for a flagged zero pivot. Boosting is used only if
                    boost_val > 0.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverRfSetNumericProperties(hipsolverRfHandle_t handle,
                                                                   double effective_zero,
                                                                   double boost_val);

/*! \brief Sets the mode used by #hipsolverRfResetValues.

    \details
    Not supported by the rocSOLVER backend, which returns HIPSOLVER_STATUS_NOT_SUPPORTED.

    @param[in]
    handle          hipsolverRfHandle_t.
    @param[in]
    fastMode        hipsolverRfResetValuesFastMode_t.
                    The mode.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverRfSetResetValuesFastMode(
    hipsolverRfHandle_t handle, hipsolverRfResetValuesFastMode_t fastMode);

/*! \brief Solves the linear system A*X = F using the LU factors computed by
    #hipsolverRfRefactor.

    \details
    With the rocSOLVER backend, the system is solved with rocsolver_dcsrrf_solve using the
    permutations given to the setup function; P, Q, Temp, and ldt are not referenced, and
    nrhs > 1 is supported (cuSOLVER supports only nrhs = 1).
    HIPSOLVER_STATUS_INTERNAL_ERROR is returned if no setup function has been called.

    @param[in]
    handle          hipsolverRfHandle_t.
    @param[in]
    P               pointer to int. Array on the GPU of dimension n.
                    The left (row) permutation.
    @param[in]
    Q               pointer to int. Array on the GPU of dimension n.
                    The right (column) permutation.
    @param[in]
    nrhs            int. nrhs >= 0.
                    The number of right-hand sides, i.e. the number of columns of XF.
    @param[in]
    Temp            pointer to double. Array on the GPU of dimension ldt*nrhs.
                    Workspace.
    @param[in]
    ldt             int. ldt >= n.
                    Specifies the leading dimension of Temp.
    @param[inout]
    XF              pointer to double. Array on the GPU of dimension ldxf*nrhs.
                    On entry, the right-hand sides F. On exit, the solutions X.
    @param[in]
    ldxf            int. ldxf >= n.
                    Specifies the leading dimension of XF.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverRfSolve(hipsolverRfHandle_t handle,
                                                    int*                P,
                                                    int*                Q,
                                                    int                 nrhs,
                                                    double*             Temp,
                                                    int                 ldt,
                                                    double*             XF,
                                                    int                 ldxf);

// batched routines
/*! \brief Initializes the refactorization handle for batched operation with the
    sparsity pattern and batched values of A, the LU factors of the first matrix, and the
    permutations P and Q, all given in host memory.

    \details
    All matrices of the batch share the sparsity pattern of A and the permutations P and
    Q. All matrices are in CSR format with zero-based indices.
    Not supported by the rocSOLVER backend, which returns HIPSOLVER_STATUS_NOT_SUPPORTED.

    @param[in]
    batchSize       int. batchSize >= 0.
                    The number of matrices in the batch.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of each matrix A_j.
    @param[in]
    nnzA            int. nnzA >= 0.
                    The number of non-zero elements of each matrix A_j.
    @param[in]
    h_csrRowPtrA    pointer to int. Array on the host of dimension n+1.
                    The positions of the beginning of each row of A_j in h_csrColIndA and
                    h_csrValA_array[j]. The last element is nnzA.
    @param[in]
    h_csrColIndA    pointer to int. Array on the host of dimension nnzA.
                    The column indices of the non-zero elements of A_j, sorted by row and by
                    column within each row.
    @param[in]
    h_csrValA_array array of pointers on the host, of dimension batchSize.
                    Each pointer points to an array on the host of dimension nnzA holding the
                    values of the non-zero elements of A_j.
    @param[in]
    nnzL            int. nnzL >= n.
                    The number of non-zero elements of L, including its unit diagonal.
    @param[in]
    h_csrRowPtrL    pointer to int. Array on the host of dimension n+1.
                    The positions of the beginning of each row of L in h_csrColIndL and
                    h_csrValL. The last element is nnzL.
    @param[in]
    h_csrColIndL    pointer to int. Array on the host of dimension nnzL.
                    The column indices of the non-zero elements of L, sorted by row and by
                    column within each row.
    @param[in]
    h_csrValL       pointer to double. Array on the host of dimension nnzL.
                    The values of the non-zero elements of the unit lower triangular factor L.
    @param[in]
    nnzU            int. nnzU >= 0.
                    The number of non-zero elements of U.
    @param[in]
    h_csrRowPtrU    pointer to int. Array on the host of dimension n+1.
                    The positions of the beginning of each row of U in h_csrColIndU and
                    h_csrValU. The last element is nnzU.
    @param[in]
    h_csrColIndU    pointer to int. Array on the host of dimension nnzU.
                    The column indices of the non-zero elements of U, sorted by row and by
                    column within each row.
    @param[in]
    h_csrValU       pointer to double. Array on the host of dimension nnzU.
                    The values of the non-zero elements of the upper triangular factor U.
    @param[in]
    h_P             pointer to int. Array on the host of dimension n.
                    The left (row) permutation, often associated with pivoting.
    @param[in]
    h_Q             pointer to int. Array on the host of dimension n.
                    The right (column) permutation, often associated with reordering to
                    minimize fill-in.
    @param[inout]
    handle          hipsolverRfHandle_t.
                    The handle to initialize.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverRfBatchSetupHost(int                 batchSize,
                                                             int                 n,
                                                             int                 nnzA,
                                                             int*                h_csrRowPtrA,
                                                             int*                h_csrColIndA,
                                                             double*             h_csrValA_array[],
                                                             int                 nnzL,
                                                             int*                h_csrRowPtrL,
                                                             int*                h_csrColIndL,
                                                             double*             h_csrValL,
                                                             int                 nnzU,
                                                             int*                h_csrRowPtrU,
                                                             int*                h_csrColIndU,
                                                             double*             h_csrValU,
                                                             int*                h_P,
                                                             int*                h_Q,
                                                             hipsolverRfHandle_t handle);

/*! \brief Performs the analysis phase of the batched LU refactorization of the matrices
    given to #hipsolverRfBatchSetupHost.

    \details
    Not supported by the rocSOLVER backend, which returns HIPSOLVER_STATUS_NOT_SUPPORTED.

    @param[inout]
    handle          hipsolverRfHandle_t.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverRfBatchAnalyze(hipsolverRfHandle_t handle);

/*! \brief Computes the LU refactorization of each matrix of the batch, reusing the
    analysis from #hipsolverRfBatchAnalyze.

    \details
    Failures are not reported by this function; use #hipsolverRfBatchZeroPivot.
    Not supported by the rocSOLVER backend, which returns HIPSOLVER_STATUS_NOT_SUPPORTED.

    @param[inout]
    handle          hipsolverRfHandle_t.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverRfBatchRefactor(hipsolverRfHandle_t handle);

/*! \brief Replaces the values of the batched matrices A_j stored in the handle with those
    of new matrices with the same sparsity pattern.

    \details
    The sparsity pattern of A and the permutations P and Q must be the same as those
    given to #hipsolverRfBatchSetupHost.
    Not supported by the rocSOLVER backend, which returns HIPSOLVER_STATUS_NOT_SUPPORTED.

    @param[in]
    batchSize       int. batchSize >= 0.
                    The number of matrices in the batch.
    @param[in]
    n               int. n >= 0.
                    The number of rows and columns of each matrix A_j.
    @param[in]
    nnzA            int. nnzA >= 0.
                    The number of non-zero elements of each matrix A_j.
    @param[in]
    csrRowPtrA      pointer to int. Array on the GPU of dimension n+1.
                    The positions of the beginning of each row of A_j in csrColIndA and
                    csrValA_array[j]. The last element is nnzA.
    @param[in]
    csrColIndA      pointer to int. Array on the GPU of dimension nnzA.
                    The column indices of the non-zero elements of A_j, sorted by row and by
                    column within each row.
    @param[in]
    csrValA_array   array of pointers on the GPU, of dimension batchSize.
                    Each pointer points to an array on the GPU of dimension nnzA holding the
                    new values of the non-zero elements of A_j.
    @param[in]
    P               pointer to int. Array on the GPU of dimension n.
                    The left (row) permutation.
    @param[in]
    Q               pointer to int. Array on the GPU of dimension n.
                    The right (column) permutation.
    @param[inout]
    handle          hipsolverRfHandle_t.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverRfBatchResetValues(int                 batchSize,
                                                               int                 n,
                                                               int                 nnzA,
                                                               int*                csrRowPtrA,
                                                               int*                csrColIndA,
                                                               double*             csrValA_array[],
                                                               int*                P,
                                                               int*                Q,
                                                               hipsolverRfHandle_t handle);

/*! \brief Solves the batched linear systems A_j*X_j = F_j using the LU factors computed
    by #hipsolverRfBatchRefactor.

    \details
    Not supported by the rocSOLVER backend, which returns HIPSOLVER_STATUS_NOT_SUPPORTED.

    @param[in]
    handle          hipsolverRfHandle_t.
    @param[in]
    P               pointer to int. Array on the GPU of dimension n.
                    The left (row) permutation.
    @param[in]
    Q               pointer to int. Array on the GPU of dimension n.
                    The right (column) permutation.
    @param[in]
    nrhs            int. nrhs = 1.
                    The number of right-hand sides. cuSOLVER supports only one.
    @param[in]
    Temp            pointer to double. Array on the GPU of dimension ldt*nrhs.
                    Workspace.
    @param[in]
    ldt             int. ldt >= n.
                    Specifies the leading dimension of Temp.
    @param[inout]
    XF_array        array of pointers on the GPU, of dimension batchSize.
                    Each pointer points to an array on the GPU of dimension ldxf*nrhs. On
                    entry, the right-hand sides F_j. On exit, the solutions X_j.
    @param[in]
    ldxf            int. ldxf >= n.
                    Specifies the leading dimension of each XF_array[j].
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverRfBatchSolve(hipsolverRfHandle_t handle,
                                                         int*                P,
                                                         int*                Q,
                                                         int                 nrhs,
                                                         double*             Temp,
                                                         int                 ldt,
                                                         double*             XF_array[],
                                                         int                 ldxf);

/*! \brief Reports which matrices of the batch failed the LU refactorization.

    \details
    Returns HIPSOLVER_STATUS_ZERO_PIVOT if at least one matrix failed.
    Not supported by the rocSOLVER backend, which returns HIPSOLVER_STATUS_NOT_SUPPORTED.

    @param[in]
    handle          hipsolverRfHandle_t.
    @param[out]
    position        pointer to int. Array on the host of dimension batchSize.
                    If position[j] = -1, the refactorization of A_j succeeded.
                    If position[j] = k >= 0, U_j(k,k) is a structural or numerical zero.
    ********************************************************************/
HIPSOLVER_EXPORT hipsolverStatus_t hipsolverRfBatchZeroPivot(hipsolverRfHandle_t handle,
                                                             int*                position);

#ifdef __cplusplus
}
#endif

#endif // HIPSOLVER_REFACTOR_H

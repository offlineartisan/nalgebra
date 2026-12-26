#ifndef NALGEBRA_RATTLE_H
#define NALGEBRA_RATTLE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Verified x86-64 Linux Rattle C ABI for `nalgebra-sparse` CSR SpMV/SpMM kernels.
 *
 * Preconditions shared by every entry point (discharged by `dsp_core::valid_csr`):
 *   - `nrows <= 65536`, `ncols <= 65536`, `nnz <= 16777216` (and `nrhs <= 1024` for SpMM).
 *   - All pointers are non-NULL and output buffers do not alias any input buffer.
 *   - `row_offsets_len == nrows + 1`, `col_indices_len == nnz`, `values_len >= nnz`.
 *   - For every `0 <= r < nrows`: `row_offsets[r] <= row_offsets[r + 1] <= nnz`.
 *   - For every `0 <= p < nnz`: `col_indices[p] < ncols`.
 */

/*
 * Scalar baseline CSR SpMV: `y <- beta * y + alpha * A * x`.
 * Requires: `valid_csr(row_offsets, col_indices, nnz, ncols, nrows)`,
 *           `values_len >= nnz`, `x_len >= ncols`, `y_len >= nrows`.
 */
void nalgebra_rattle_spmv_csr_f64_base(
    size_t nrows,
    size_t ncols,
    size_t nnz,
    double beta,
    double alpha,
    const uint32_t *row_offsets_ptr,
    size_t row_offsets_len,
    const uint32_t *col_indices_ptr,
    size_t col_indices_len,
    const double *values_ptr,
    size_t values_len,
    const double *x_ptr,
    size_t x_len,
    double *y_ptr,
    size_t y_len);

/*
 * 4-way striped `f64x4` FMA CSR SpMV: `y <- beta * y + alpha * A * x`.
 * Requires: same preconditions as `nalgebra_rattle_spmv_csr_f64_base`.
 */
void nalgebra_rattle_spmv_csr_f64_opt(
    size_t nrows,
    size_t ncols,
    size_t nnz,
    double beta,
    double alpha,
    const uint32_t *row_offsets_ptr,
    size_t row_offsets_len,
    const uint32_t *col_indices_ptr,
    size_t col_indices_len,
    const double *values_ptr,
    size_t values_len,
    const double *x_ptr,
    size_t x_len,
    double *y_ptr,
    size_t y_len);

/*
 * Scalar baseline CSR SpMM (column-major `B` and `C`): `C <- beta * C + alpha * A * B`.
 * Requires: `valid_csr(row_offsets, col_indices, nnz, ncols, nrows)`, `nrhs <= 1024`,
 *           `values_len >= nnz`, `b_len >= ncols * nrhs`, `c_len >= nrows * nrhs`.
 */
void nalgebra_rattle_spmm_csr_f64_base(
    size_t nrows,
    size_t ncols,
    size_t nrhs,
    size_t nnz,
    double beta,
    double alpha,
    const uint32_t *row_offsets_ptr,
    size_t row_offsets_len,
    const uint32_t *col_indices_ptr,
    size_t col_indices_len,
    const double *values_ptr,
    size_t values_len,
    const double *b_ptr,
    size_t b_len,
    double *c_ptr,
    size_t c_len);

/*
 * 4-column register-blocked `f64x4` FMA CSR SpMM (column-major `B` and `C`):
 * `C <- beta * C + alpha * A * B`.
 * Requires: same preconditions as `nalgebra_rattle_spmm_csr_f64_base`.
 */
void nalgebra_rattle_spmm_csr_f64_opt(
    size_t nrows,
    size_t ncols,
    size_t nrhs,
    size_t nnz,
    double beta,
    double alpha,
    const uint32_t *row_offsets_ptr,
    size_t row_offsets_len,
    const uint32_t *col_indices_ptr,
    size_t col_indices_len,
    const double *values_ptr,
    size_t values_len,
    const double *b_ptr,
    size_t b_len,
    double *c_ptr,
    size_t c_len);

/*
 * Scalar baseline CSR SpMM with transposed dense RHS (`B_t` is `nrhs x ncols` column-major):
 * `C <- beta * C + alpha * A * B_t^T`.
 * Requires: `valid_csr(row_offsets, col_indices, nnz, ncols, nrows)`, `nrhs <= 1024`,
 *           `values_len >= nnz`, `b_t_len >= ncols * nrhs`, `c_len >= nrows * nrhs`.
 */
void nalgebra_rattle_spmm_csr_bt_f64_base(
    size_t nrows,
    size_t ncols,
    size_t nrhs,
    size_t nnz,
    double beta,
    double alpha,
    const uint32_t *row_offsets_ptr,
    size_t row_offsets_len,
    const uint32_t *col_indices_ptr,
    size_t col_indices_len,
    const double *values_ptr,
    size_t values_len,
    const double *b_t_ptr,
    size_t b_t_len,
    double *c_ptr,
    size_t c_len);

/*
 * 4-column contiguous-load `f64x4` FMA CSR SpMM with transposed dense RHS
 * (`B_t` is `nrhs x ncols` column-major): `C <- beta * C + alpha * A * B_t^T`.
 * Requires: same preconditions as `nalgebra_rattle_spmm_csr_bt_f64_base`.
 */
void nalgebra_rattle_spmm_csr_bt_f64_opt(
    size_t nrows,
    size_t ncols,
    size_t nrhs,
    size_t nnz,
    double beta,
    double alpha,
    const uint32_t *row_offsets_ptr,
    size_t row_offsets_len,
    const uint32_t *col_indices_ptr,
    size_t col_indices_len,
    const double *values_ptr,
    size_t values_len,
    const double *b_t_ptr,
    size_t b_t_len,
    double *c_ptr,
    size_t c_len);

#ifdef __cplusplus
}
#endif

#endif /* NALGEBRA_RATTLE_H */

use nalgebra::{ClosedAddAssign, ClosedMulAssign, DMatrix, DMatrixView, DMatrixViewMut, DVector, Scalar};
use nalgebra_sparse::csc::CscMatrix;
use nalgebra_sparse::csr::CsrMatrix;
use nalgebra_sparse::ops::Op;
use nalgebra_sparse::ops::serial::{spmm_csc_dense, spmm_csr_dense};
use nalgebra_sparse::pattern::SparsityPattern;
use num_traits::{One, Zero};
use std::env;
use std::fs::File;
use std::hint::black_box;
use std::io::{BufWriter, Write};
use std::time::Instant;

/// Verbatim unmodified upstream/main (3142794) `spmm_cs_dense` reference for interleaved
/// same-process pinned CPU-0 benchmarking (avoids cross-process turbo/P-state drift).
#[inline(never)]
fn upstream_spmm_csr_dense<T>(
    beta: T,
    mut c: DMatrixViewMut<'_, T>,
    alpha: T,
    a: Op<&CsrMatrix<T>>,
    b: Op<DMatrixView<'_, T>>,
) where
    T: Scalar + ClosedAddAssign + ClosedMulAssign + Zero + One,
{
    match a {
        Op::NoOp(a) => {
            for j in 0..c.ncols() {
                let mut c_col_j = c.column_mut(j);
                for (c_ij, a_row_i) in c_col_j.iter_mut().zip(a.row_iter()) {
                    let mut dot_ij = T::zero();
                    for (&k, a_ik) in a_row_i.col_indices().iter().zip(a_row_i.values()) {
                        let b_contrib = match b {
                            Op::NoOp(ref b) => b.index((k, j)),
                            Op::Transpose(ref b) => b.index((j, k)),
                        };
                        dot_ij += a_ik.clone() * b_contrib.clone();
                    }
                    *c_ij = beta.clone() * c_ij.clone() + alpha.clone() * dot_ij;
                }
            }
        }
        Op::Transpose(a) => {
            c *= beta;
            for k in 0..a.nrows() {
                let a_row_k = a.get_row(k).unwrap();
                for (&i, a_ki) in a_row_k.col_indices().iter().zip(a_row_k.values()) {
                    let gamma_ki = alpha.clone() * a_ki.clone();
                    let mut c_row_i = c.row_mut(i);
                    match b {
                        Op::NoOp(ref b) => {
                            let b_row_k = b.row(k);
                            for (c_ij, b_kj) in c_row_i.iter_mut().zip(b_row_k.iter()) {
                                *c_ij += gamma_ki.clone() * b_kj.clone();
                            }
                        }
                        Op::Transpose(ref b) => {
                            let b_col_k = b.column(k);
                            for (c_ij, b_jk) in c_row_i.iter_mut().zip(b_col_k.iter()) {
                                *c_ij += gamma_ki.clone() * b_jk.clone();
                            }
                        }
                    }
                }
            }
        }
    }
}

#[inline(never)]
fn upstream_spmm_csc_dense<T>(
    beta: T,
    mut c: DMatrixViewMut<'_, T>,
    alpha: T,
    a: Op<&CscMatrix<T>>,
    b: Op<DMatrixView<'_, T>>,
) where
    T: Scalar + ClosedAddAssign + ClosedMulAssign + Zero + One,
{
    match a {
        Op::NoOp(a) => {
            c *= beta;
            for k in 0..a.ncols() {
                let a_col_k = a.get_col(k).unwrap();
                for (&i, a_ik) in a_col_k.row_indices().iter().zip(a_col_k.values()) {
                    let gamma_ik = alpha.clone() * a_ik.clone();
                    let mut c_row_i = c.row_mut(i);
                    match b {
                        Op::NoOp(ref b) => {
                            let b_row_k = b.row(k);
                            for (c_ij, b_kj) in c_row_i.iter_mut().zip(b_row_k.iter()) {
                                *c_ij += gamma_ik.clone() * b_kj.clone();
                            }
                        }
                        Op::Transpose(ref b) => {
                            let b_col_k = b.column(k);
                            for (c_ij, b_jk) in c_row_i.iter_mut().zip(b_col_k.iter()) {
                                *c_ij += gamma_ik.clone() * b_jk.clone();
                            }
                        }
                    }
                }
            }
        }
        Op::Transpose(a) => {
            for j in 0..c.ncols() {
                let mut c_col_j = c.column_mut(j);
                for (c_ij, a_col_i) in c_col_j.iter_mut().zip(a.col_iter()) {
                    let mut dot_ij = T::zero();
                    for (&k, a_ki) in a_col_i.row_indices().iter().zip(a_col_i.values()) {
                        let b_contrib = match b {
                            Op::NoOp(ref b) => b.index((k, j)),
                            Op::Transpose(ref b) => b.index((j, k)),
                        };
                        dot_ij += a_ki.clone() * b_contrib.clone();
                    }
                    *c_ij = beta.clone() * c_ij.clone() + alpha.clone() * dot_ij;
                }
            }
        }
    }
}

unsafe extern "C" {
    fn nalgebra_rattle_spmv_csr_f64_base(
        nrows: usize,
        ncols: usize,
        nnz: usize,
        beta: f64,
        alpha: f64,
        row_offsets_ptr: *const u32,
        row_offsets_len: usize,
        col_indices_ptr: *const u32,
        col_indices_len: usize,
        values_ptr: *const f64,
        values_len: usize,
        x_ptr: *const f64,
        x_len: usize,
        y_ptr: *mut f64,
        y_len: usize,
    );

    fn nalgebra_rattle_spmv_csr_f64_opt(
        nrows: usize,
        ncols: usize,
        nnz: usize,
        beta: f64,
        alpha: f64,
        row_offsets_ptr: *const u32,
        row_offsets_len: usize,
        col_indices_ptr: *const u32,
        col_indices_len: usize,
        values_ptr: *const f64,
        values_len: usize,
        x_ptr: *const f64,
        x_len: usize,
        y_ptr: *mut f64,
        y_len: usize,
    );

    fn nalgebra_rattle_spmm_csr_f64_base(
        nrows: usize,
        ncols: usize,
        nrhs: usize,
        nnz: usize,
        beta: f64,
        alpha: f64,
        row_offsets_ptr: *const u32,
        row_offsets_len: usize,
        col_indices_ptr: *const u32,
        col_indices_len: usize,
        values_ptr: *const f64,
        values_len: usize,
        b_ptr: *const f64,
        b_len: usize,
        c_ptr: *mut f64,
        c_len: usize,
    );

    fn nalgebra_rattle_spmm_csr_f64_opt(
        nrows: usize,
        ncols: usize,
        nrhs: usize,
        nnz: usize,
        beta: f64,
        alpha: f64,
        row_offsets_ptr: *const u32,
        row_offsets_len: usize,
        col_indices_ptr: *const u32,
        col_indices_len: usize,
        values_ptr: *const f64,
        values_len: usize,
        b_ptr: *const f64,
        b_len: usize,
        c_ptr: *mut f64,
        c_len: usize,
    );

    fn nalgebra_rattle_spmm_csr_bt_f64_base(
        nrows: usize,
        ncols: usize,
        nrhs: usize,
        nnz: usize,
        beta: f64,
        alpha: f64,
        row_offsets_ptr: *const u32,
        row_offsets_len: usize,
        col_indices_ptr: *const u32,
        col_indices_len: usize,
        values_ptr: *const f64,
        values_len: usize,
        b_t_ptr: *const f64,
        b_t_len: usize,
        c_ptr: *mut f64,
        c_len: usize,
    );

    fn nalgebra_rattle_spmm_csr_bt_f64_opt(
        nrows: usize,
        ncols: usize,
        nrhs: usize,
        nnz: usize,
        beta: f64,
        alpha: f64,
        row_offsets_ptr: *const u32,
        row_offsets_len: usize,
        col_indices_ptr: *const u32,
        col_indices_len: usize,
        values_ptr: *const f64,
        values_len: usize,
        b_t_ptr: *const f64,
        b_t_len: usize,
        c_ptr: *mut f64,
        c_len: usize,
    );
}

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f64(&mut self) -> f64 {
        // Uniform in [-1.0, 1.0] with 53-bit precision
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        2.0 * u - 1.0
    }
}

/// Deterministic CSR matrix with ~`avg_nnz` entries per row (including occasional empty/short rows).
fn make_csr_f64(nrows: usize, ncols: usize, avg_nnz: usize, seed: u64) -> (CsrMatrix<f64>, Vec<u32>, Vec<u32>) {
    let mut rng = XorShift64(seed);
    let mut offsets = Vec::with_capacity(nrows + 1);
    let mut col_indices = Vec::new();
    let mut values = Vec::new();
    offsets.push(0usize);

    let mut row_cols = Vec::with_capacity(avg_nnz + 8);
    for i in 0..nrows {
        row_cols.clear();
        let target_k = if i % 29 == 0 {
            0
        } else {
            let jitter = (rng.next_u64() % 5) as usize;
            (avg_nnz.saturating_sub(2) + jitter).min(ncols)
        };
        for _ in 0..target_k {
            row_cols.push((rng.next_u64() as usize) % ncols);
        }
        row_cols.sort_unstable();
        row_cols.dedup();
        for &c in &row_cols {
            col_indices.push(c);
            values.push(rng.next_f64());
        }
        offsets.push(col_indices.len());
    }

    let row_u32: Vec<u32> = offsets.iter().map(|&v| v as u32).collect();
    let col_u32: Vec<u32> = col_indices.iter().map(|&v| v as u32).collect();
    let pattern = SparsityPattern::try_from_offsets_and_indices(nrows, ncols, offsets, col_indices)
        .expect("valid pattern");
    let csr = CsrMatrix::try_from_pattern_and_values(pattern, values).expect("valid csr");
    (csr, row_u32, col_u32)
}

fn make_csr_f32(nrows: usize, ncols: usize, avg_nnz: usize, seed: u64) -> CsrMatrix<f32> {
    let (csr64, _, _) = make_csr_f64(nrows, ncols, avg_nnz, seed);
    let vals32: Vec<f32> = csr64.values().iter().map(|&v| v as f32).collect();
    CsrMatrix::try_from_pattern_and_values(csr64.pattern().clone(), vals32).unwrap()
}

fn make_dmatrix_f64(nrows: usize, ncols: usize, seed: u64) -> DMatrix<f64> {
    let mut rng = XorShift64(seed);
    DMatrix::from_fn(nrows, ncols, |_, _| rng.next_f64())
}

fn make_dmatrix_f32(nrows: usize, ncols: usize, seed: u64) -> DMatrix<f32> {
    let mut rng = XorShift64(seed);
    DMatrix::from_fn(nrows, ncols, |_, _| rng.next_f64() as f32)
}

fn max_ulp_and_abs(a: &[f64], b: &[f64]) -> (usize, u64, f64) {
    assert_eq!(a.len(), b.len());
    let mut diffs = 0usize;
    let mut max_ulp = 0u64;
    let mut max_abs = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x.to_bits() != y.to_bits() {
            diffs += 1;
            let abs = (x - y).abs();
            if abs > max_abs {
                max_abs = abs;
            }
            let ux = x.to_bits() as i64;
            let uy = y.to_bits() as i64;
            let ux = if ux < 0 { i64::MIN - ux } else { ux };
            let uy = if uy < 0 { i64::MIN - uy } else { uy };
            let ulp = ux.abs_diff(uy);
            if ulp > max_ulp {
                max_ulp = ulp;
            }
        }
    }
    (diffs, max_ulp, max_abs)
}

fn fnv1a_f64(slice: &[f64]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &x in slice {
        for b in x.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

fn run_parity() {
    println!("=== FFI Parity: nalgebra-sparse vs libnalgebra_rattle.so (base & opt) ===");
    let configs = [
        (37, 41, 1, 9, 0.0_f64, 1.0_f64),
        (37, 41, 1, 13, -0.75_f64, 2.25_f64),
        (64, 53, 3, 11, 1.0_f64, -1.5_f64),
        (64, 53, 4, 11, 0.5_f64, 1.25_f64),
        (64, 53, 5, 11, -0.25_f64, 0.75_f64),
        (96, 80, 8, 17, 0.0_f64, 1.0_f64),
        (96, 80, 11, 17, 0.3_f64, -0.8_f64),
    ];

    for (idx, &(nrows, ncols, nrhs, avg_nnz, beta, alpha)) in configs.iter().enumerate() {
        let (csr, row_u32, col_u32) = make_csr_f64(nrows, ncols, avg_nnz, 1001 + idx as u64);
        let nnz = csr.nnz();
        let b = make_dmatrix_f64(ncols, nrhs, 2001 + idx as u64);
        let c0 = make_dmatrix_f64(nrows, nrhs, 3001 + idx as u64);

        // 1. Op::NoOp(A), Op::NoOp(B)
        let mut c_na = c0.clone();
        spmm_csr_dense(beta, &mut c_na, alpha, Op::NoOp(&csr), Op::NoOp(&b));

        let mut c_base = c0.as_slice().to_vec();
        let mut c_opt = c0.as_slice().to_vec();
        unsafe {
            if nrhs == 1 {
                nalgebra_rattle_spmv_csr_f64_base(
                    nrows, ncols, nnz, beta, alpha,
                    row_u32.as_ptr(), row_u32.len(),
                    col_u32.as_ptr(), col_u32.len(),
                    csr.values().as_ptr(), csr.values().len(),
                    b.as_slice().as_ptr(), b.as_slice().len(),
                    c_base.as_mut_ptr(), c_base.len(),
                );
                nalgebra_rattle_spmv_csr_f64_opt(
                    nrows, ncols, nnz, beta, alpha,
                    row_u32.as_ptr(), row_u32.len(),
                    col_u32.as_ptr(), col_u32.len(),
                    csr.values().as_ptr(), csr.values().len(),
                    b.as_slice().as_ptr(), b.as_slice().len(),
                    c_opt.as_mut_ptr(), c_opt.len(),
                );
            } else {
                nalgebra_rattle_spmm_csr_f64_base(
                    nrows, ncols, nrhs, nnz, beta, alpha,
                    row_u32.as_ptr(), row_u32.len(),
                    col_u32.as_ptr(), col_u32.len(),
                    csr.values().as_ptr(), csr.values().len(),
                    b.as_slice().as_ptr(), b.as_slice().len(),
                    c_base.as_mut_ptr(), c_base.len(),
                );
                nalgebra_rattle_spmm_csr_f64_opt(
                    nrows, ncols, nrhs, nnz, beta, alpha,
                    row_u32.as_ptr(), row_u32.len(),
                    col_u32.as_ptr(), col_u32.len(),
                    csr.values().as_ptr(), csr.values().len(),
                    b.as_slice().as_ptr(), b.as_slice().len(),
                    c_opt.as_mut_ptr(), c_opt.len(),
                );
            }
        }
        let (d_b, u_b, a_b) = max_ulp_and_abs(c_na.as_slice(), &c_base);
        let (d_o, u_o, a_o) = max_ulp_and_abs(c_na.as_slice(), &c_opt);
        println!(
            "  NN {:3}x{:3}x{:2} (nnz={:4}): vs rattle-base diffs={:3} max_ulp={:2} max_abs={:.3e} | vs rattle-opt diffs={:3} max_ulp={:2} max_abs={:.3e}",
            nrows, ncols, nrhs, nnz, d_b, u_b, a_b, d_o, u_o, a_o
        );
        assert!(a_b <= 1e-13, "nalgebra vs rattle-base exceeded tol: {a_b}");
        assert!(a_o <= 1e-13, "nalgebra vs rattle-opt exceeded tol: {a_o}");

        // 2. Op::NoOp(A), Op::Transpose(B_t)
        let b_t = b.transpose();
        let mut c_na_t = c0.clone();
        spmm_csr_dense(beta, &mut c_na_t, alpha, Op::NoOp(&csr), Op::Transpose(&b_t));

        let mut c_base_t = c0.as_slice().to_vec();
        let mut c_opt_t = c0.as_slice().to_vec();
        unsafe {
            nalgebra_rattle_spmm_csr_bt_f64_base(
                nrows, ncols, nrhs, nnz, beta, alpha,
                row_u32.as_ptr(), row_u32.len(),
                col_u32.as_ptr(), col_u32.len(),
                csr.values().as_ptr(), csr.values().len(),
                b_t.as_slice().as_ptr(), b_t.as_slice().len(),
                c_base_t.as_mut_ptr(), c_base_t.len(),
            );
            nalgebra_rattle_spmm_csr_bt_f64_opt(
                nrows, ncols, nrhs, nnz, beta, alpha,
                row_u32.as_ptr(), row_u32.len(),
                col_u32.as_ptr(), col_u32.len(),
                csr.values().as_ptr(), csr.values().len(),
                b_t.as_slice().as_ptr(), b_t.as_slice().len(),
                c_opt_t.as_mut_ptr(), c_opt_t.len(),
            );
        }
        let (d_bt, u_bt, a_bt) = max_ulp_and_abs(c_na_t.as_slice(), &c_base_t);
        let (d_ot, u_ot, a_ot) = max_ulp_and_abs(c_na_t.as_slice(), &c_opt_t);
        println!(
            "  NT {:3}x{:3}x{:2} (nnz={:4}): vs rattle-base diffs={:3} max_ulp={:2} max_abs={:.3e} | vs rattle-opt diffs={:3} max_ulp={:2} max_abs={:.3e}",
            nrows, ncols, nrhs, nnz, d_bt, u_bt, a_bt, d_ot, u_ot, a_ot
        );
        assert!(a_bt <= 1e-13, "nalgebra NT vs rattle-base exceeded tol: {a_bt}");
        assert!(a_ot <= 1e-13, "nalgebra NT vs rattle-opt exceeded tol: {a_ot}");
    }
    println!("PARITY PASS");
}

fn dump_two_ref_json(out_path: &str) {
    // Export exact inputs + nalgebra outputs + rattle-base + rattle-opt outputs for exact-Q verification
    let nrows = 48;
    let ncols = 40;
    let nrhs = 5;
    let beta = -0.375_f64;
    let alpha = 1.625_f64;
    let (csr, row_u32, col_u32) = make_csr_f64(nrows, ncols, 13, 99991);
    let nnz = csr.nnz();
    let b = make_dmatrix_f64(ncols, nrhs, 99992);
    let b_t = b.transpose();
    let c0 = make_dmatrix_f64(nrows, nrhs, 99993);

    // SpMV (col 0)
    let x = DVector::from_column_slice(b.column(0).as_slice());
    let y0 = DVector::from_column_slice(c0.column(0).as_slice());
    let mut y_na = y0.clone();
    spmm_csr_dense(beta, &mut y_na, alpha, Op::NoOp(&csr), Op::NoOp(&x));
    let mut y_rbase = y0.as_slice().to_vec();
    let mut y_ropt = y0.as_slice().to_vec();
    unsafe {
        nalgebra_rattle_spmv_csr_f64_base(
            nrows, ncols, nnz, beta, alpha,
            row_u32.as_ptr(), row_u32.len(),
            col_u32.as_ptr(), col_u32.len(),
            csr.values().as_ptr(), csr.values().len(),
            x.as_slice().as_ptr(), x.as_slice().len(),
            y_rbase.as_mut_ptr(), y_rbase.len(),
        );
        nalgebra_rattle_spmv_csr_f64_opt(
            nrows, ncols, nnz, beta, alpha,
            row_u32.as_ptr(), row_u32.len(),
            col_u32.as_ptr(), col_u32.len(),
            csr.values().as_ptr(), csr.values().len(),
            x.as_slice().as_ptr(), x.as_slice().len(),
            y_ropt.as_mut_ptr(), y_ropt.len(),
        );
    }

    // SpMM NN
    let mut c_na_nn = c0.clone();
    spmm_csr_dense(beta, &mut c_na_nn, alpha, Op::NoOp(&csr), Op::NoOp(&b));
    let mut c_rbase_nn = c0.as_slice().to_vec();
    let mut c_ropt_nn = c0.as_slice().to_vec();
    unsafe {
        nalgebra_rattle_spmm_csr_f64_base(
            nrows, ncols, nrhs, nnz, beta, alpha,
            row_u32.as_ptr(), row_u32.len(),
            col_u32.as_ptr(), col_u32.len(),
            csr.values().as_ptr(), csr.values().len(),
            b.as_slice().as_ptr(), b.as_slice().len(),
            c_rbase_nn.as_mut_ptr(), c_rbase_nn.len(),
        );
        nalgebra_rattle_spmm_csr_f64_opt(
            nrows, ncols, nrhs, nnz, beta, alpha,
            row_u32.as_ptr(), row_u32.len(),
            col_u32.as_ptr(), col_u32.len(),
            csr.values().as_ptr(), csr.values().len(),
            b.as_slice().as_ptr(), b.as_slice().len(),
            c_ropt_nn.as_mut_ptr(), c_ropt_nn.len(),
        );
    }

    // SpMM NT
    let mut c_na_nt = c0.clone();
    spmm_csr_dense(beta, &mut c_na_nt, alpha, Op::NoOp(&csr), Op::Transpose(&b_t));
    // CSC SpMM NN (exercises Op::Transpose(a) in spmm_cs_dense)
    let csc = CscMatrix::from(&csr);
    let mut c_na_csc = c0.clone();
    spmm_csc_dense(beta, &mut c_na_csc, alpha, Op::NoOp(&csc), Op::NoOp(&b));

    let f = File::create(out_path).expect("create json");
    let mut w = BufWriter::new(f);
    let write_bits = |w: &mut BufWriter<File>, xs: &[f64]| {
        write!(w, "[").unwrap();
        for (i, &x) in xs.iter().enumerate() {
            if i > 0 { write!(w, ",").unwrap(); }
            write!(w, "{}", x.to_bits()).unwrap();
        }
        write!(w, "]").unwrap();
    };
    let write_u32 = |w: &mut BufWriter<File>, xs: &[u32]| {
        write!(w, "[").unwrap();
        for (i, &x) in xs.iter().enumerate() {
            if i > 0 { write!(w, ",").unwrap(); }
            write!(w, "{x}").unwrap();
        }
        write!(w, "]").unwrap();
    };

    write!(
        w,
        "{{\"nrows\":{nrows},\"ncols\":{ncols},\"nrhs\":{nrhs},\"beta_bits\":{},\"alpha_bits\":{},\"row_offsets\":",
        beta.to_bits(),
        alpha.to_bits()
    ).unwrap();
    write_u32(&mut w, &row_u32);
    write!(w, ",\"col_indices\":").unwrap();
    write_u32(&mut w, &col_u32);
    write!(w, ",\"values_bits\":").unwrap();
    write_bits(&mut w, csr.values());
    write!(w, ",\"b_bits\":").unwrap();
    write_bits(&mut w, b.as_slice());
    write!(w, ",\"c0_bits\":").unwrap();
    write_bits(&mut w, c0.as_slice());
    write!(w, ",\"y_na_bits\":").unwrap();
    write_bits(&mut w, y_na.as_slice());
    write!(w, ",\"y_rbase_bits\":").unwrap();
    write_bits(&mut w, &y_rbase);
    write!(w, ",\"y_ropt_bits\":").unwrap();
    write_bits(&mut w, &y_ropt);
    write!(w, ",\"c_na_nn_bits\":").unwrap();
    write_bits(&mut w, c_na_nn.as_slice());
    write!(w, ",\"c_rbase_nn_bits\":").unwrap();
    write_bits(&mut w, &c_rbase_nn);
    write!(w, ",\"c_ropt_nn_bits\":").unwrap();
    write_bits(&mut w, &c_ropt_nn);
    write!(w, ",\"c_na_nt_bits\":").unwrap();
    write_bits(&mut w, c_na_nt.as_slice());
    write!(w, ",\"c_na_csc_bits\":").unwrap();
    write_bits(&mut w, c_na_csc.as_slice());
    writeln!(w, "}}").unwrap();
    println!("Wrote two-reference fixture to {out_path} (spmv_hash={:016x}, spmm_nn_hash={:016x}, spmm_nt_hash={:016x}, csc_hash={:016x})",
        fnv1a_f64(y_na.as_slice()), fnv1a_f64(c_na_nn.as_slice()), fnv1a_f64(c_na_nt.as_slice()), fnv1a_f64(c_na_csc.as_slice()));
}

fn measure_median_us<F: FnMut()>(rounds: usize, reps: usize, mut f: F) -> f64 {
    // Warmup
    for _ in 0..3 {
        for _ in 0..reps {
            f();
        }
    }
    let mut times = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        for _ in 0..reps {
            f();
        }
        let dt = t0.elapsed().as_secs_f64() * 1e6 / (reps as f64);
        times.push(dt);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mid = times.len() / 2;
    if times.len() % 2 == 0 {
        0.5 * (times[mid - 1] + times[mid])
    } else {
        times[mid]
    }
}

fn run_bench(_label: &str) {
    let rounds = 25;
    // Spin briefly to stabilize CPU boost clock on pinned core 0
    let warm_t0 = Instant::now();
    let mut spin_acc = 1.0_f64;
    while warm_t0.elapsed().as_millis() < 150 {
        spin_acc = black_box(spin_acc * 1.0000001 + 0.0000001);
    }
    black_box(spin_acc);

    println!("=== Interleaved Pinned CPU-0 4-Arm Benchmark ({rounds} rounds, median us/call) ===");

    // 1. Large CSR SpMV f64 (4096x4096, ~9 nnz/row, nrhs=1)
    {
        let (csr, row_u32, col_u32) = make_csr_f64(4096, 4096, 9, 101);
        let nnz = csr.nnz();
        let x = make_dmatrix_f64(4096, 1, 102);
        let y0 = make_dmatrix_f64(4096, 1, 103);
        let mut y_up = y0.clone();
        let mut y_na = y0.clone();
        let mut y_rb = y0.as_slice().to_vec();
        let mut y_ro = y0.as_slice().to_vec();
        let t_up = measure_median_us(rounds, 40, || {
            upstream_spmm_csr_dense(0.5, (&mut y_up).into(), 1.25, Op::NoOp(&csr), Op::NoOp((&x).into()));
            black_box(&y_up);
        });
        let t_na = measure_median_us(rounds, 40, || {
            spmm_csr_dense(0.5, &mut y_na, 1.25, Op::NoOp(&csr), Op::NoOp(&x));
            black_box(&y_na);
        });
        let t_rb = measure_median_us(rounds, 40, || {
            unsafe {
                nalgebra_rattle_spmv_csr_f64_base(
                    4096, 4096, nnz, 0.5, 1.25,
                    row_u32.as_ptr(), row_u32.len(),
                    col_u32.as_ptr(), col_u32.len(),
                    csr.values().as_ptr(), csr.values().len(),
                    x.as_slice().as_ptr(), x.as_slice().len(),
                    y_rb.as_mut_ptr(), y_rb.len(),
                );
            }
            black_box(&y_rb);
        });
        let t_ro = measure_median_us(rounds, 40, || {
            unsafe {
                nalgebra_rattle_spmv_csr_f64_opt(
                    4096, 4096, nnz, 0.5, 1.25,
                    row_u32.as_ptr(), row_u32.len(),
                    col_u32.as_ptr(), col_u32.len(),
                    csr.values().as_ptr(), csr.values().len(),
                    x.as_slice().as_ptr(), x.as_slice().len(),
                    y_ro.as_mut_ptr(), y_ro.len(),
                );
            }
            black_box(&y_ro);
        });
        println!("WORKLOAD spmv_4096_nnz9_f64  upstream={t_up:.3}  native={t_na:.3} ({:.2}x)  rattle_base={t_rb:.3}  rattle_opt={t_ro:.3}  (nnz={nnz})", t_up / t_na);
    }

    // 2. Medium CSR SpMM NN f64 (4096x4096, ~9 nnz/row, nrhs=8)
    {
        let (csr, row_u32, col_u32) = make_csr_f64(4096, 4096, 9, 201);
        let nnz = csr.nnz();
        let b = make_dmatrix_f64(4096, 8, 202);
        let c0 = make_dmatrix_f64(4096, 8, 203);
        let mut c_up = c0.clone();
        let mut c_na = c0.clone();
        let mut c_rb = c0.as_slice().to_vec();
        let mut c_ro = c0.as_slice().to_vec();
        let t_up = measure_median_us(rounds, 10, || {
            upstream_spmm_csr_dense(0.5, (&mut c_up).into(), 1.25, Op::NoOp(&csr), Op::NoOp((&b).into()));
            black_box(&c_up);
        });
        let t_na = measure_median_us(rounds, 10, || {
            spmm_csr_dense(0.5, &mut c_na, 1.25, Op::NoOp(&csr), Op::NoOp(&b));
            black_box(&c_na);
        });
        let t_rb = measure_median_us(rounds, 10, || {
            unsafe {
                nalgebra_rattle_spmm_csr_f64_base(
                    4096, 4096, 8, nnz, 0.5, 1.25,
                    row_u32.as_ptr(), row_u32.len(),
                    col_u32.as_ptr(), col_u32.len(),
                    csr.values().as_ptr(), csr.values().len(),
                    b.as_slice().as_ptr(), b.as_slice().len(),
                    c_rb.as_mut_ptr(), c_rb.len(),
                );
            }
            black_box(&c_rb);
        });
        let t_ro = measure_median_us(rounds, 10, || {
            unsafe {
                nalgebra_rattle_spmm_csr_f64_opt(
                    4096, 4096, 8, nnz, 0.5, 1.25,
                    row_u32.as_ptr(), row_u32.len(),
                    col_u32.as_ptr(), col_u32.len(),
                    csr.values().as_ptr(), csr.values().len(),
                    b.as_slice().as_ptr(), b.as_slice().len(),
                    c_ro.as_mut_ptr(), c_ro.len(),
                );
            }
            black_box(&c_ro);
        });
        println!("WORKLOAD spmm_nn_4096x8_f64  upstream={t_up:.3}  native={t_na:.3} ({:.2}x)  rattle_base={t_rb:.3}  rattle_opt={t_ro:.3}  (nnz={nnz})", t_up / t_na);
    }

    // 3. Wide CSR SpMM NN f64 (1024x1024, ~32 nnz/row, nrhs=32)
    {
        let (csr, row_u32, col_u32) = make_csr_f64(1024, 1024, 32, 301);
        let nnz = csr.nnz();
        let b = make_dmatrix_f64(1024, 32, 302);
        let c0 = make_dmatrix_f64(1024, 32, 303);
        let mut c_up = c0.clone();
        let mut c_na = c0.clone();
        let mut c_rb = c0.as_slice().to_vec();
        let mut c_ro = c0.as_slice().to_vec();
        let t_up = measure_median_us(rounds, 5, || {
            upstream_spmm_csr_dense(0.5, (&mut c_up).into(), 1.25, Op::NoOp(&csr), Op::NoOp((&b).into()));
            black_box(&c_up);
        });
        let t_na = measure_median_us(rounds, 5, || {
            spmm_csr_dense(0.5, &mut c_na, 1.25, Op::NoOp(&csr), Op::NoOp(&b));
            black_box(&c_na);
        });
        let t_rb = measure_median_us(rounds, 5, || {
            unsafe {
                nalgebra_rattle_spmm_csr_f64_base(
                    1024, 1024, 32, nnz, 0.5, 1.25,
                    row_u32.as_ptr(), row_u32.len(),
                    col_u32.as_ptr(), col_u32.len(),
                    csr.values().as_ptr(), csr.values().len(),
                    b.as_slice().as_ptr(), b.as_slice().len(),
                    c_rb.as_mut_ptr(), c_rb.len(),
                );
            }
            black_box(&c_rb);
        });
        let t_ro = measure_median_us(rounds, 5, || {
            unsafe {
                nalgebra_rattle_spmm_csr_f64_opt(
                    1024, 1024, 32, nnz, 0.5, 1.25,
                    row_u32.as_ptr(), row_u32.len(),
                    col_u32.as_ptr(), col_u32.len(),
                    csr.values().as_ptr(), csr.values().len(),
                    b.as_slice().as_ptr(), b.as_slice().len(),
                    c_ro.as_mut_ptr(), c_ro.len(),
                );
            }
            black_box(&c_ro);
        });
        println!("WORKLOAD spmm_nn_1024x32_f64 upstream={t_up:.3}  native={t_na:.3} ({:.2}x)  rattle_base={t_rb:.3}  rattle_opt={t_ro:.3}  (nnz={nnz})", t_up / t_na);
    }

    // 4. Transposed RHS CSR SpMM NT f64 (1024x1024, ~32 nnz/row, nrhs=16)
    {
        let (csr, row_u32, col_u32) = make_csr_f64(1024, 1024, 32, 401);
        let nnz = csr.nnz();
        let b_t = make_dmatrix_f64(16, 1024, 402);
        let c0 = make_dmatrix_f64(1024, 16, 403);
        let mut c_up = c0.clone();
        let mut c_na = c0.clone();
        let mut c_rb = c0.as_slice().to_vec();
        let mut c_ro = c0.as_slice().to_vec();
        let t_up = measure_median_us(rounds, 8, || {
            upstream_spmm_csr_dense(0.5, (&mut c_up).into(), 1.25, Op::NoOp(&csr), Op::Transpose((&b_t).into()));
            black_box(&c_up);
        });
        let t_na = measure_median_us(rounds, 8, || {
            spmm_csr_dense(0.5, &mut c_na, 1.25, Op::NoOp(&csr), Op::Transpose(&b_t));
            black_box(&c_na);
        });
        let t_rb = measure_median_us(rounds, 8, || {
            unsafe {
                nalgebra_rattle_spmm_csr_bt_f64_base(
                    1024, 1024, 16, nnz, 0.5, 1.25,
                    row_u32.as_ptr(), row_u32.len(),
                    col_u32.as_ptr(), col_u32.len(),
                    csr.values().as_ptr(), csr.values().len(),
                    b_t.as_slice().as_ptr(), b_t.as_slice().len(),
                    c_rb.as_mut_ptr(), c_rb.len(),
                );
            }
            black_box(&c_rb);
        });
        let t_ro = measure_median_us(rounds, 8, || {
            unsafe {
                nalgebra_rattle_spmm_csr_bt_f64_opt(
                    1024, 1024, 16, nnz, 0.5, 1.25,
                    row_u32.as_ptr(), row_u32.len(),
                    col_u32.as_ptr(), col_u32.len(),
                    csr.values().as_ptr(), csr.values().len(),
                    b_t.as_slice().as_ptr(), b_t.as_slice().len(),
                    c_ro.as_mut_ptr(), c_ro.len(),
                );
            }
            black_box(&c_ro);
        });
        println!("WORKLOAD spmm_nt_1024x16_f64 upstream={t_up:.3}  native={t_na:.3} ({:.2}x)  rattle_base={t_rb:.3}  rattle_opt={t_ro:.3}  (nnz={nnz})", t_up / t_na);
    }

    // 5. Small cache-resident CSR SpMV f64 (256x256, ~16 nnz/row, nrhs=1)
    {
        let (csr, row_u32, col_u32) = make_csr_f64(256, 256, 16, 501);
        let nnz = csr.nnz();
        let x = make_dmatrix_f64(256, 1, 502);
        let y0 = make_dmatrix_f64(256, 1, 503);
        let mut y_up = y0.clone();
        let mut y_na = y0.clone();
        let mut y_rb = y0.as_slice().to_vec();
        let mut y_ro = y0.as_slice().to_vec();
        let t_up = measure_median_us(rounds, 400, || {
            upstream_spmm_csr_dense(0.5, (&mut y_up).into(), 1.25, Op::NoOp(&csr), Op::NoOp((&x).into()));
            black_box(&y_up);
        });
        let t_na = measure_median_us(rounds, 400, || {
            spmm_csr_dense(0.5, &mut y_na, 1.25, Op::NoOp(&csr), Op::NoOp(&x));
            black_box(&y_na);
        });
        let t_rb = measure_median_us(rounds, 400, || {
            unsafe {
                nalgebra_rattle_spmv_csr_f64_base(
                    256, 256, nnz, 0.5, 1.25,
                    row_u32.as_ptr(), row_u32.len(),
                    col_u32.as_ptr(), col_u32.len(),
                    csr.values().as_ptr(), csr.values().len(),
                    x.as_slice().as_ptr(), x.as_slice().len(),
                    y_rb.as_mut_ptr(), y_rb.len(),
                );
            }
            black_box(&y_rb);
        });
        let t_ro = measure_median_us(rounds, 400, || {
            unsafe {
                nalgebra_rattle_spmv_csr_f64_opt(
                    256, 256, nnz, 0.5, 1.25,
                    row_u32.as_ptr(), row_u32.len(),
                    col_u32.as_ptr(), col_u32.len(),
                    csr.values().as_ptr(), csr.values().len(),
                    x.as_slice().as_ptr(), x.as_slice().len(),
                    y_ro.as_mut_ptr(), y_ro.len(),
                );
            }
            black_box(&y_ro);
        });
        println!("WORKLOAD spmv_256_nnz16_f64  upstream={t_up:.3}  native={t_na:.3} ({:.2}x)  rattle_base={t_rb:.3}  rattle_opt={t_ro:.3}  (nnz={nnz})", t_up / t_na);
    }

    // 6. Non-multiple-of-4 RHS CSR SpMM NN f64 (1024x1024, ~16 nnz/row, nrhs=5)
    {
        let (csr, row_u32, col_u32) = make_csr_f64(1024, 1024, 16, 601);
        let nnz = csr.nnz();
        let b = make_dmatrix_f64(1024, 5, 602);
        let c0 = make_dmatrix_f64(1024, 5, 603);
        let mut c_up = c0.clone();
        let mut c_na = c0.clone();
        let mut c_rb = c0.as_slice().to_vec();
        let mut c_ro = c0.as_slice().to_vec();
        let t_up = measure_median_us(rounds, 40, || {
            upstream_spmm_csr_dense(0.5, (&mut c_up).into(), 1.25, Op::NoOp(&csr), Op::NoOp((&b).into()));
            black_box(&c_up);
        });
        let t_na = measure_median_us(rounds, 40, || {
            spmm_csr_dense(0.5, &mut c_na, 1.25, Op::NoOp(&csr), Op::NoOp(&b));
            black_box(&c_na);
        });
        let t_rb = measure_median_us(rounds, 40, || {
            unsafe {
                nalgebra_rattle_spmm_csr_f64_base(
                    1024, 1024, 5, nnz, 0.5, 1.25,
                    row_u32.as_ptr(), row_u32.len(),
                    col_u32.as_ptr(), col_u32.len(),
                    csr.values().as_ptr(), csr.values().len(),
                    b.as_slice().as_ptr(), b.as_slice().len(),
                    c_rb.as_mut_ptr(), c_rb.len(),
                );
            }
            black_box(&c_rb);
        });
        let t_ro = measure_median_us(rounds, 40, || {
            unsafe {
                nalgebra_rattle_spmm_csr_f64_opt(
                    1024, 1024, 5, nnz, 0.5, 1.25,
                    row_u32.as_ptr(), row_u32.len(),
                    col_u32.as_ptr(), col_u32.len(),
                    csr.values().as_ptr(), csr.values().len(),
                    b.as_slice().as_ptr(), b.as_slice().len(),
                    c_ro.as_mut_ptr(), c_ro.len(),
                );
            }
            black_box(&c_ro);
        });
        println!("WORKLOAD spmm_nn_1024x5_f64  upstream={t_up:.3}  native={t_na:.3} ({:.2}x)  rattle_base={t_rb:.3}  rattle_opt={t_ro:.3}  (nnz={nnz})", t_up / t_na);
    }

    // 7. CSC SpMM NN f64 (1024x1024, ~32 nnz/row, nrhs=8) -- exercises Op::Transpose(a)
    {
        let (csr, _, _) = make_csr_f64(1024, 1024, 32, 701);
        let csc = CscMatrix::from(&csr);
        let b = make_dmatrix_f64(1024, 8, 702);
        let c0 = make_dmatrix_f64(1024, 8, 703);
        let mut c_up = c0.clone();
        let mut c_na = c0.clone();
        let t_up = measure_median_us(rounds, 10, || {
            upstream_spmm_csc_dense(0.5, (&mut c_up).into(), 1.25, Op::NoOp(&csc), Op::NoOp((&b).into()));
            black_box(&c_up);
        });
        let t_na = measure_median_us(rounds, 10, || {
            spmm_csc_dense(0.5, &mut c_na, 1.25, Op::NoOp(&csc), Op::NoOp(&b));
            black_box(&c_na);
        });
        println!("WORKLOAD spmm_csc_1024x8_f64 upstream={t_up:.3}  native={t_na:.3} ({:.2}x)  (nnz={})", t_up / t_na, csc.nnz());
    }

    // 8. f32 CSR SpMM NN (4096x4096, ~9 nnz/row, nrhs=8)
    {
        let csr = make_csr_f32(4096, 4096, 9, 801);
        let b = make_dmatrix_f32(4096, 8, 802);
        let c0 = make_dmatrix_f32(4096, 8, 803);
        let mut c_up = c0.clone();
        let mut c_na = c0.clone();
        let t_up = measure_median_us(rounds, 15, || {
            upstream_spmm_csr_dense(0.5_f32, (&mut c_up).into(), 1.25_f32, Op::NoOp(&csr), Op::NoOp((&b).into()));
            black_box(&c_up);
        });
        let t_na = measure_median_us(rounds, 15, || {
            spmm_csr_dense(0.5_f32, &mut c_na, 1.25_f32, Op::NoOp(&csr), Op::NoOp(&b));
            black_box(&c_na);
        });
        println!("WORKLOAD spmm_nn_4096x8_f32  upstream={t_up:.3}  native={t_na:.3} ({:.2}x)  (nnz={})", t_up / t_na, csr.nnz());
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mode = args.get(1).map(String::as_str).unwrap_or("parity");
    match mode {
        "parity" => run_parity(),
        "bench" => {
            let label = args.get(2).map(String::as_str).unwrap_or("nalgebra");
            run_bench(label);
        }
        "dump-two-ref" => {
            let out = args.get(2).map(String::as_str).unwrap_or("/tmp/nalgebra_two_ref.json");
            dump_two_ref_json(out);
        }
        other => panic!("unknown mode: {other}"),
    }
}

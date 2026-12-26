> **AI disclosure:** AI agents wrote this patch, its tests and this description, working under my direction.

CSR and CSC sparse-dense matrix multiplication runs 1.47x to 4.02x faster across `f64` and `f32` workloads on x86-64 Linux. This speeds up `spmm_csr_dense`, `spmm_csc_dense`, `&csr * &dense`, and `&csc * &dense`.

## What users get

We measured pinned CPU-0 medians (`taskset -c 0`, 25 rounds after warm-up, interleaved in one process). The test host is an AMD Ryzen 9 7900X3D running Linux x86-64. We built with `rustc 1.100.1 --release` and default `nalgebra-sparse` features (`nalgebra-sparse` uses portable Rust with no external SpBLAS backend).

| Workload | Before (`main` `3142794`) | After | Speedup |
|---|---:|---:|---:|
| CSR SpMV `4096x4096` (~9 nnz/row, `nrhs=1`, `f64`) | 37.24 us | 19.43 us | 1.92x |
| CSR SpMV `256x256` (~16 nnz/row, `nrhs=1`, `f64`, cache-resident) | 2.00 us | 1.36 us | 1.47x |
| CSR SpMM `A * B` `4096x4096` (~9 nnz/row, `nrhs=8`, `f64`) | 202.49 us | 114.29 us | 1.77x |
| CSR SpMM `A * B` `1024x1024` (~32 nnz/row, `nrhs=32`, `f64`) | 544.39 us | 226.85 us | 2.40x |
| CSR SpMM `A * B` `1024x1024` (~16 nnz/row, `nrhs=5`, `f64`, non-multiple of 4) | 41.11 us | 21.02 us | 1.96x |
| CSR SpMM `A * B^T` `1024x1024` (~32 nnz/row, `nrhs=16`, `f64`) | 327.03 us | 118.67 us | 2.76x |
| CSC SpMM `A * B` `1024x1024` (~32 nnz/row, `nrhs=8`, `f64`) | 466.92 us | 116.11 us | 4.02x |
| CSR SpMM `A * B` `4096x4096` (~9 nnz/row, `nrhs=8`, `f32`) | 167.65 us | 97.74 us | 1.72x |

No workload regressed. Sparse-sparse multiplication (`spmm_cs_prealloc`, `spmm_cs_prealloc_unchecked`), sparse addition (`spadd_cs_prealloc`), and dense `Matrix::gemm` do not call `spmm_cs_dense` and see no change.

Cost:

- **Linked code size:** On a minimal `--release` binary calling CSR NN, CSR NT, and CSC NN (`f64`) plus CSR NN (`f32`), `size` reports `.text` growing from 336,200 B to 341,738 B (+5,538 B, +1.6%). Total `dec` grows from 350,122 B to 358,316 B (+8,194 B).
- **Runtime helpers:** `nm -u` shows zero new external symbols.
- **Stack:** Zero stack scratch arrays added. Only four scalar accumulators live on the stack.
- **Code added:** +215 / -33 lines in `nalgebra-sparse/src/ops/serial/cs.rs` using safe Rust with no new dependencies or features. Unit tests add +232 lines in `nalgebra-sparse/tests/unit_tests/ops.rs`.

## What changed

- `nalgebra-sparse/src/ops/serial/cs.rs`: `spmm_cs_dense` serves `spmm_csr_dense`, `spmm_csc_dense`, and the `CsrMatrix`/`CscMatrix` `Mul` impls in `nalgebra-sparse/src/ops/impl_std_ops.rs`.
  - Hoists `match (a, b)` outside all loops instead of branching on `b` per nonzero.
  - Uses contiguous column slices (`column(j).data.into_slice()` and `column_iter_mut()`) instead of 2D `b.index((k, j))` inside the innermost loop.
  - Blocks 4 dense columns at once for `(Op::NoOp(a), Op::NoOp(b))` so each sparse row loads once across 4 columns.
  - Uses `b.fixed_rows::<4>(j)` for contiguous 4-element loads in `(Op::NoOp(a), Op::Transpose(b))`.
  - Uses 4-way unrolled accumulation (`as_chunks::<4>()`) for single and remainder columns.
  - Loops columns outside for `Op::Transpose(a)` (used by `spmm_csc_dense` and transposed CSR) over contiguous slices of `C` and `B`. Keeps `*c_ij *= beta.clone()` so IEEE-754 `0.0 * NaN = NaN` stays unchanged.
- `nalgebra-sparse/tests/unit_tests/ops.rs`:
  - Adds deterministic tests for row nnz 0..9 and column counts 0..9 across all four transpose modes.
  - Covers strided submatrix views (`view` and `view_mut`), `f64`, `f32`, `i32`, and IEEE-754 `beta = 0.0` with `NaN`.

## Testing

Floating-point outputs differ slightly where additions reassociate (4-way unrolling in single/remainder columns and hoisting `alpha * b_kj` in `Op::Transpose(a)`). We checked a 48x40x5 `f64` fixture (`alpha = 1.625`, `beta = -0.375`, ~13 nnz/row) against unmodified `main` and exact rationals (`fractions.Fraction`).

- **SpMV (`nrhs = 1`, 48 outputs):** 23 outputs differ from `main` (max 3 ULP, `1.332e-15`). 12 moved closer to exact rationals and 11 moved farther. Max error vs exact rationals dropped from `1.115e-15` to `6.744e-16`.
- **CSR SpMM NN and NT (`nrhs = 5`, 240 outputs):** Columns 0..3 (192 outputs) match `main` bit-for-bit. In column 4, 19 of 48 outputs differ (max 4 ULP, `1.776e-15`), with 11 closer to exact rationals and 8 farther. Max error vs exact rationals stays `1.115e-15`.
- **CSC SpMM NN (`nrhs = 5`, 240 outputs):** 133 outputs differ from `main` (max 8 ULP, `8.882e-16`), with 65 closer to exact rationals and 68 farther. Max error vs exact rationals stays `8.981e-16`.
- Exact integer types (`i32`) match identically across all unit and property tests.

Commands run on x86-64 Linux (`rustc 1.100.1`):

```sh
cargo fmt -- --check
cargo clippy --manifest-path nalgebra-sparse/Cargo.toml
cargo build --manifest-path nalgebra-sparse/Cargo.toml --no-default-features
cargo build --manifest-path nalgebra-sparse/Cargo.toml
cargo check --target wasm32-unknown-unknown --manifest-path nalgebra-sparse/Cargo.toml
cargo test --release --manifest-path nalgebra-sparse/Cargo.toml --features compare,proptest-support,io,serde-serialize
```

Target coverage:

- Linux x86-64 (`--no-default-features`, default, and `--features compare,proptest-support,io,serde-serialize`): **run**. All 129 unit tests and 33 doc tests pass, with 0 clippy warnings in `cs.rs`.
- `wasm32-unknown-unknown`: **compiled only** (`cargo check` passes).
- ARM64, macOS, and Windows: **not tested**.

## Proof

> **Proof scope:** the proofs cover our separate Rattle kernels, not this patch.

Our local `rattle-opt` branch (not published upstream) holds six x86-64 Linux Rattle kernels: `spmv_csr_f64_base`, `spmm_csr_f64_base`, `spmm_csr_bt_f64_base`, `spmv_csr_f64_opt`, `spmm_csr_f64_opt`, and `spmm_csr_bt_f64_opt`. They prove total with 0 axioms. They reuse `@rattle_dsp_proofs//dsp_core::{valid_csr, u32_at, fir_mac64, load_f64x4, fir_mac_fma_f64x4, dot_seq_q, dot_4way_eq_seq_q}` to prove CSR bounds safety and that 4-way striped row sums match sequential sums over rationals. Checked via `bazel test @rattle_dsp_proofs//dsp_core:dsp_core_test //base/... //opt/...`.

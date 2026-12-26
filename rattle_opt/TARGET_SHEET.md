# `nalgebra` (`nalgebra-sparse`) Target Sheet

Complete execution-environment, numerical-contract, and upstream-policy dossier for `dimforge/nalgebra` (`nalgebra-sparse/src/ops/serial/cs.rs`).
Every target claim, exactness claim, and benchmark in `rattle_opt/` traces directly to a configuration recorded here.

## 1. Repository & Upstream Policy

| Field | Value | Source |
|---|---|---|
| **Upstream repository** | `https://github.com/dimforge/nalgebra` | `git remote -v`, `Cargo.toml` |
| **Scratchpad fork** | `https://github.com/offlineartisan/nalgebra` (`origin`) | `git remote -v` |
| **Root license** | `Apache-2.0` (permissive; `copyleft_flag = false`) | `LICENSE`, `Cargo.toml` |
| **Target file license** | `Apache-2.0` (workspace member `nalgebra-sparse/Cargo.toml`, no conflicting per-file header in `nalgebra-sparse/src/ops/serial/cs.rs`) | `nalgebra-sparse/Cargo.toml` |
| **PR base branch** | **`main`** (verified via `git branch -r`: `upstream/HEAD -> upstream/main`; `.github/workflows/nalgebra-ci-build.yml` triggers on `branches: [main]`; no `dev` branch exists) | `git branch -r`, `.github/workflows/nalgebra-ci-build.yml` |
| **CONTRIBUTING.md / AI policy** | None present in repository (`ai_policy = none`, `issue_first = false`). Still apply full `rattlecage-pr` AI disclosure and proof-scope disclosures. | Repository root |
| **Rust edition / MSRV** | Edition `2024`, workspace MSRV `1.89.0` | `Cargo.toml`, `nalgebra-sparse/Cargo.toml`, `.github/workflows/nalgebra-ci-build.yml` |
| **Formatting gate** | `cargo fmt -- --check` (`rustfmt.toml`: `edition = "2024"`, `use_try_shorthand = true`, `use_field_init_shorthand = true`) | `.github/workflows/nalgebra-ci-build.yml`, `rustfmt.toml` |
| **Linter gate** | `cargo clippy` (`clippy.toml`: `too-many-arguments-threshold = 8`, `type-complexity-threshold = 675`) | `.github/workflows/nalgebra-ci-build.yml`, `clippy.toml` |
| **Scratchpad isolation** | All Rattle proofs, Bazel files, FFI harnesses, and ledgers stay strictly on local branch `rattle-opt` under `rattle_opt/`. Native upstream optimization lives on clean branch `perf/sparse-spmm-csr-hoist` off `upstream/main` with zero Rattle artifacts. | Policy |
| **Coding conventions** | Idiomatic Rust 2024, generic over `T: Scalar + ClosedAddAssign + ClosedMulAssign + Zero + One`, explicit `assert_eq!` dimension invariants at function entry, safe slice APIs preferred (or soundness-justified minimal indexing backed by `SparsityPattern` invariants). | `nalgebra-sparse/src/ops/serial/cs.rs` |
| **Work in flight** | Checked open PRs on `dimforge/nalgebra` (`gh pr list --state all`): `#1652` (rotation), `#1651`/`#1648` (SVD), `#1649` (Matrix Market parser), `#1647`/`#1645` (householder/matrix_view), `#1646` (matrix eq), `#1644`/`#1643`/`#1642` (quaternion). **Zero open PR conflicts** touching `nalgebra-sparse/src/ops/serial/cs.rs`. | `gh pr list`, `scouts/nalgebra.json` |

## 2. Intended Execution Environments & Build Matrix

| Target / Preset | Hot-Path Backend (`spmm_cs_dense`) | Compiler / Arch | Default FP Contraction | Stack Constraints | Verification Coverage on This Host |
|---|---|---|---|---|---|
| **Linux x86-64 default (release)** | Portable Rust generic `spmm_cs_dense` (no external BLAS/SpBLAS backend exists in `nalgebra-sparse`) | `rustc 1.100.1` / `x86_64-unknown-linux-gnu` (`--release`) | OFF (Rust does not contract `a * b + c` to FMA unless `.mul_add()` is called) | Standard OS thread stack (8 MB); zero stack-scratch arrays added | **Run** (native unit tests, proptests, FFI parity, pinned CPU-0 benchmarks, `size`) |
| **`nalgebra-sparse --no-default-features`** | Portable Rust generic `spmm_cs_dense` | `rustc 1.100.1` / `x86_64-unknown-linux-gnu` | OFF | Standard OS thread stack | **Run** (`cargo build` + `cargo test`) |
| **`nalgebra-sparse --all-features`** | Portable Rust generic `spmm_cs_dense` | `rustc 1.100.1` / `x86_64-unknown-linux-gnu` | OFF | Standard OS thread stack | **Run** (`cargo test --release --all-features`) |
| **`nalgebra` workspace `no_std` (`x86_64-unknown-none`, `thumbv7em-none-eabihf`)** | Workspace `nalgebra` is `no_std`; note `nalgebra-sparse` currently uses `std` (`std::ops::Range`, `std::error::Error`, `Vec`, `String`) and CI only builds `nalgebra-sparse` with `--no-default-features` on host target. Our patch adds zero new `std` dependencies. | `rustc 1.100.1` | OFF | N/A (`nalgebra-sparse` requires `std`) | **Compiled / tested** on host `--no-default-features`; workspace `nalgebra` untouched |
| **WebAssembly (`wasm32-unknown-unknown`)** | Portable Rust generic `spmm_cs_dense` (no x86 intrinsics required if pure portable Rust) | `rustc` / `wasm32` | OFF | 1 MB default WASM stack; zero large stack frames | **Compiled only** if `wasm32-unknown-unknown` target installed, else **Not tested** (marked explicitly) |
| **ARM64 / macOS (Apple Silicon)** | Portable Rust generic `spmm_cs_dense` | `rustc` / `aarch64` | OFF (Rust never silently contracts `a * b + c`) | Standard OS thread stack | **Not tested** on hardware (pure portable Rust; no arch-specific unsafe) |

## 3. Configuration Options

| Option / Feature | Default | Effect on output | Effect on speed or memory | Upstream tests that build it |
|---|---|---|---|---|
| `nalgebra-sparse` default features (`[]`) | **Default** (no features enabled) | None | Standard release optimization (`opt-level = 3`) | `cd nalgebra-sparse && cargo build`, `cargo test` |
| `--no-default-features` | Same as default (`nalgebra-sparse` has no default features) | None | Identical | CI `build-nalgebra` job |
| `proptest-support` | Off | Enables proptest strategies | Test-only | CI `test-nalgebra-sparse` |
| `compare` | Off | Enables `matrixcompare-core` | Test-only | CI `test-nalgebra-sparse` |
| `io` | Off | Enables Matrix Market parser | Unrelated to `cs.rs` | CI `test-nalgebra-sparse` |
| `serde-serialize` | Off | Enables serde impls | Unrelated to `cs.rs` | CI `test-nalgebra-sparse` |
| `slow-tests` | Off | Runs heavier proptests | Test-only | CI `test-nalgebra-sparse` (`--release`) |

## 4. Shipped-Build Impact Truth Table

`nalgebra-sparse` has **no** external SpBLAS / MKL / Accelerate dispatch: **every** call to CSR or CSC sparse-dense matrix multiplication (`spmm_csr_dense`, `spmm_csc_dense`, `&csr * &dense`, `&csc * &dense`, and `CsrMatrix`/`CscMatrix` `Mul` operator impls in `nalgebra-sparse/src/ops/impl_std_ops.rs`) unconditionally executes `nalgebra-sparse/src/ops/serial/cs.rs::spmm_cs_dense`.

- **Directly accelerated:**
  - `Op::NoOp(a), Op::NoOp(b)`: CSR `A * B` and CSC `A^T * B` (both SpMV `nrhs == 1` and SpMM `nrhs > 1`).
  - `Op::NoOp(a), Op::Transpose(b)`: CSR `A * B^T` and CSC `A^T * B^T`.
  - `Op::Transpose(a), Op::NoOp(b)` and `Op::Transpose(a), Op::Transpose(b)`: CSC `A * B`, CSC `A * B^T`, CSR `A^T * B`, CSR `A^T * B^T` (hoisting `match b` and switching to contiguous column-major access on `C` and `B`).
- **Not affected:**
  - Sparse-sparse multiplication (`spmm_cs_prealloc`, `spmm_cs_prealloc_unchecked`).
  - Sparse addition (`spadd_cs_prealloc`) and dense-dense `nalgebra::Matrix::gemm`.

## 5. Numerical & Cross-Backend API Contract

- **Precision regime:** **Regime C** (algebraic equivalence over exact `ℚ` + IEEE-754 binary64/binary32 error bound) for 4-way unrolled accumulation in SpMV (`Op::NoOp(a), Op::NoOp(b)` single-column remainder) and FMA accumulation in the Rattle `opt` kernel; **exact integer/ring equality** for all exact integer types (`i32`, `i64`, etc.) and **0 ULP bit-exact** for 4-column register blocking (`Op::NoOp(a), Op::NoOp(b)` with `nrhs >= 4`, which preserves the exact per-column sequential `k`-loop order when `acc` is not reassociated, or bounded `≤ O(nnz_row · u)` when 4-way unrolled).
  - Note: We must check whether `nalgebra-sparse`'s proptest suite uses `i32` (exact associative ring — always 0 diff) and also measure two-reference comparison on `f64` and `f32`!
- **Two references (per `BACKPORT.md` §3):**
  1. **Previous implementation (compatibility oracle):** unmodified `upstream/main` `spmm_csr_dense` / `spmm_csc_dense` (`3142794`).
  2. **Independent reference (accuracy):** exact rational arithmetic `ℚ` (Python `fractions.Fraction` over exact IEEE-754 binary64 inputs, rounded once to nearest `f64` at the end), independent of both upstream and our code.
- **API contract:**
  - Generic over `T: Scalar + ClosedAddAssign + ClosedMulAssign + Zero + One` (must remain valid for non-float rings: `i32`, `i64`, `Complex<f64>`, etc., and non-`Copy` `Scalar` types via `.clone()`!).
  - Supports strided `DMatrixView` / `DMatrixViewMut` (note `DMatrixView<'_, T>` has `RStride = U1, CStride = Dyn`, so columns are contiguous when `b.strides().0 == 1`, and we still keep a clean fallback if `strides().0 != 1` or general view).
  - Supports `nrows == 0`, `ncols == 0`, `nrhs == 0`, `nnz == 0`, empty rows, `alpha == 0`, `beta == 0`, `beta == 1`, non-multiples of 4 (`nrhs = 1, 2, 3, 5, 7`, `row_nnz = 0, 1, 2, 3, 5, 7`).

## 6. Stack Frame Budget

- Zero stack-allocated scratch arrays are added to `spmm_cs_dense`. Only scalar loop variables and 4 register accumulators (`4 * size_of::<T>()`, i.e. 32 bytes for `f64`) live on the stack.
- Binary size delta (`size` on a minimal linked binary calling `spmm_csr_dense` and `spmm_csc_dense` for `f64`/`f32`) will be measured before and after in `FLOW_LEDGER.md`.

## 7. Role of Rattle & Portable Proofs in This Fork

- **Shared proofs (`@rattle_dsp_proofs//dsp_core`):** Reused directly without copying: `valid_csr`, `u32_at`, `fir_mac64`, `fir_mac_fma64`, `fir_mac_fma_f64x4`, `load_f64x4`, `store_f64x4`, `add64`, `mul64`, `dot_seq_q`, `dot_lane4_q`, `dot_4way_assoc_q`, `dot_4way_eq_seq_q`, `fir_mac_fma_f64x4_lane`.
- **Fork-specific proofs (`rattle_opt/base`, `rattle_opt/opt`, `rattle_opt/src`):** Stay strictly on branch `rattle-opt`. Prove totality (`#![total]`, `proved = True`, 0 axioms), `valid_csr`-guarded bounds elimination, lane-exact `f64x4` FMA steps, and exact `ℚ` equivalence between sequential and 4-way striped CSR dot products.
- **Direct Rust FFI (`rattle_opt/include/nalgebra_rattle.h` + `libnalgebra_rattle.so`):** On x86-64 Linux, a scratchpad-only Rust harness links `libnalgebra_rattle.so` alongside `nalgebra-sparse` to verify parity and measure the AVX2+FMA performance ceiling.
- **Upstream PR branch (`perf/sparse-spmm-csr-hoist`):** Clean, zero-Rattle, idiomatic Rust patch to `nalgebra-sparse/src/ops/serial/cs.rs` + unit tests. Rattle proofs cover the x86-64 Rattle kernels in `rattle_opt/` only — never the native Rust backport.

# `nalgebra` (`nalgebra-sparse`) Flow Ledger

- **Scratchpad checkout:** `/home/offlineartisan/code/rattle-scratchpad/nalgebra`
- **Upstream repo:** `https://github.com/dimforge/nalgebra` (`Apache-2.0`)
- **Fork remote (`origin`):** `https://github.com/offlineartisan/nalgebra`
- **PR base branch:** `main` (`upstream/main` at `3142794`, verified via `git branch -r` and `.github/workflows/nalgebra-ci-build.yml`; no `dev` branch exists)
- **Branches:**
  - `rattle-opt`: Rattle proofs, Bazel module, C ABI header, FFI harness, check/bench scripts, Target Sheet, PR draft, and Flow Ledger (`rattle_opt/`)
  - `perf/sparse-spmm-csr-hoist` (`f13d0e0` off `3142794`): Clean native Rust optimization in `nalgebra-sparse/src/ops/serial/cs.rs` + unit tests in `nalgebra-sparse/tests/unit_tests/ops.rs` (zero Rattle files)
- **Target sheet:** [`TARGET_SHEET.md`](TARGET_SHEET.md)
- **Host:** x86-64 Linux (`AMD Ryzen 9 7900X3D 12-Core Processor`, AVX2 + FMA + AVX-512), `rustc 1.100.1`, `cargo 1.100.1`, Bazel `8.4.2`

## 1. Upstream Rules & Scout Summary (per `rattlecage-pr` §1)

- **Effective license:** `Apache-2.0` (repo root `LICENSE`, `Cargo.toml`, `nalgebra-sparse/Cargo.toml`; zero copyleft files; `rattle-opt` is permissive).
- **AI policy:** None present (no `CONTRIBUTING.md` or `AI_POLICY.md` in repo). Full AI disclosure and proof-scope disclosure included per `rattlecage-pr` §2.
- **Issue-first / go-ahead rule:** None (`issue_first = false`).
- **Base branch & template:** Base branch is `main`. No `.github/PULL_REQUEST_TEMPLATE.md` present; use `rattlecage-pr` §2 layout.
- **Required checks (`.github/workflows/nalgebra-ci-build.yml`):** `cargo fmt -- --check`, `cargo clippy`, `cargo build --no-default-features` / default / `--all-features` in `nalgebra-sparse`, `cargo test --manifest-path=nalgebra-sparse/Cargo.toml --features compare,proptest-support,io,serde-serialize`.
- **Open & recently merged PRs touching target files:** None touch `nalgebra-sparse/src/ops/serial/cs.rs`.
- **Jev proof match (from scout dossier `nalgebra.json`):** `csr_dot_linalg (p=0.97)`, `jev_coverage = 1.33`, `jev_headroom = 2.79`; matched `dsp_core` primitives: `valid_csr`, `fir_mac_fma64`, `fir_mac_fma_f64x4`, `dot4_fma_f64x4`, `dot_4way_assoc_q`, `dot_4way_eq_seq_q`, `load_f64x4`. (Local `jev_proof_match.py` invocation failed to parse `pub fn load_f64x4` in `dsp_core/src/lib.rt`, so `dsp_core` was inspected directly per `rattlecage` Step 2.2.)

## 2. Portable Rattle Proofs (`rattle_opt/base`, `rattle_opt/opt`, `rattle_opt/src`)

- **Shared proofs reused from `@rattle_dsp_proofs//dsp_core` (zero duplicates via `dup_scan.py --min 2 --extra rattle_opt`):**
  - Specs & lemmas: `valid_csr`, `u32_at`, `fir_mac64`, `fir_mac_fma64`, `dot_seq_q`, `dot_lane4_q`, `dot_4way_eq_seq_q`, `lane_f64`, `clane_f64`, `Canon::canon`.
  - Proved Rattle primitives: `add64`, `mul64`, `fir_mac64`, `fir_mac_fma64`, `fir_mac_fma_f64x4`, `load_f64x4`.
- **Proved crates (`#![total]`, `proved = True`, 0 axioms, 0 forbidden tokens):**
  - `//base:nalgebra_base` (`nalgebra_base_test` PASSED): `spmv_csr_f64_base`, `spmm_csr_f64_base`, `spmm_csr_bt_f64_base` + `CsrTheorems` (`spmm_affine_beta_zero_q`, `spmm_affine_alpha_zero_q`, `dot_seq_scale_l_q`).
  - `//opt:nalgebra_opt` (`nalgebra_opt_test` PASSED): `spmv_csr_f64_opt` (4-way striped `f64x4` FMA), `spmm_csr_f64_opt` (4-column register-blocked `f64x4` FMA + 4-way striped remainder), `spmm_csr_bt_f64_opt` (contiguous `load_f64x4` 4-column `f64x4` FMA) + `CsrOptTheorems` (`csr_row_dot_4way_eq_seq_q` instantiating `dsp_core`'s `dot_4way_eq_seq_q`).
  - `//:nalgebra_bridge` + `//:libnalgebra_rattle.so` (`135 KB`, `o3 = True, whole_program = True`): BUILT.
- **Disassembly audit (`objdump -d -j .rattle.text build/libnalgebra_rattle.so`):**
  - **66** AVX2+FMA `vfmadd231pd`/`vfmadd231sd` instructions emitted.
  - **0** `ud2` traps inside any exported kernel body (only the 2 uncalled `_overflow` and `_panic` runtime stubs contain `ud2`).
- **Rattle planted-bug checks:**
  1. `opt/src/lib.rt`: `while p4 + 4 <= row_end` -> `while p4 + 3 <= row_end` (out-of-bounds `load_f64x4`): **REFUSED** by `bazel test //opt:nalgebra_opt_test` (`exit 1`). Restored.
  2. `base/src/lib.rt`: `row_offsets[i + 1]` -> `row_offsets[i + 2]` (out-of-bounds CSR row offset): **REFUSED** by `bazel test //base:nalgebra_base_test` (`exit 1`). Restored.
  3. Clean re-verification: `bazel test --nocache_test_results @rattle_dsp_proofs//dsp_core:dsp_core_test //base/... //opt/...` — **3/3 PASSED**.

## 3. Native Rust Backport (`perf/sparse-spmm-csr-hoist`, commit `f13d0e0`)

> **Proof scope:** Rattle proofs cover the x86-64 Linux kernels in `rattle_opt/` only — never the native Rust backport.

### Optimization triage (`BACKPORT.md` §1)

- **Bucket A (backported in 100% safe, generic Rust in `nalgebra-sparse/src/ops/serial/cs.rs`):**
  1. Hoist `match (a, b)` outside all loops (eliminating per-nonzero dispatch branch).
  2. Replace 2D bounds-checked `b.index((k, j))` with contiguous column slices (`column(j).data.into_slice()`, `column_iter_mut()`) and `assert!(k < b_nrows)` to collapse 4 per-column bounds checks into 1.
  3. 4-column register blocking for `(Op::NoOp(a), Op::NoOp(b))` and contiguous `b.fixed_rows::<4>(j)` 4-column blocking for `(Op::NoOp(a), Op::Transpose(b))`.
  4. 4-way unrolled accumulation (`as_chunks::<4>()`) in `cs_row_dot_slice` and remainder columns.
  5. Outer-column contiguous slice traversal for `Op::Transpose(a)` (accelerating `spmm_csc_dense` and transposed CSR) while preserving `*c_ij *= beta.clone()` for IEEE-754 `0.0 * NaN = NaN`.
- **Bucket B (Rattle-only, not forced into upstream):**
  - Proof-discharged static bounds elimination via `valid_csr` without runtime bounds checks (zero `ud2` in `.rattle.text`).
  - Explicit AVX2+FMA `f64x4` `mul_add` intrinsics (`vfmadd231pd`).

### Native planted-bug checks (7/7 compiled and caught at runtime)

Every mutation compiled cleanly under `#[deny(unused)]` and failed `cargo test --release --manifest-path nalgebra-sparse/Cargo.toml --features proptest-support,compare,io --test unit spmm_cs_dense` (`exit 101`):

| Mutation | Caught by |
|---|---|
| M1: `cs_row_dot_slice` lane 3 (`cc[3]` -> `cc[2]`) | `spmm_cs_dense_blocking_remainders_and_strided_views`, `spmm_cs_dense_f64_f32_and_ieee754_beta_zero_nan` |
| M2: `cs_row_dot_slice` remainder (`b_col[k]` -> `b_col[0]`) | `spmm_cs_dense_blocking_remainders_and_strided_views`, `spmm_cs_dense_f64_f32_and_ieee754_beta_zero_nan` |
| M3: NN 4-col `dot2` (`b2[k]` -> `b1[k]`) | `spmm_cs_dense_blocking_remainders_and_strided_views`, `spmm_cs_dense_f64_f32_and_ieee754_beta_zero_nan` |
| M4: NT 4-col `b4[3]` -> `b4[2]` | `spmm_cs_dense_blocking_remainders_and_strided_views`, `spmm_cs_dense_f64_f32_and_ieee754_beta_zero_nan` |
| M5: NT remainder (`b.column(k)` -> `b.column(0)`) | `spmm_cs_dense_blocking_remainders_and_strided_views`, `spmm_cs_dense_f64_f32_and_ieee754_beta_zero_nan` |
| M6: `Op::Transpose(a)` `beta == 0` fill-zero replacing `*c_ij *= beta` | `spmm_cs_dense_f64_f32_and_ieee754_beta_zero_nan` (IEEE-754 `0.0 * NaN = NaN`) |
| M7: `Op::Transpose(a)` accumulation zeroed | `spmm_cs_dense_blocking_remainders_and_strided_views`, `spmm_cs_dense_f64_f32_and_ieee754_beta_zero_nan` |

### Target & CI verification matrix

| Target / Configuration | Status | Result |
|---|---|---|
| Linux x86-64 `nalgebra-sparse --no-default-features` | **Run** | `cargo build` PASS |
| Linux x86-64 `nalgebra-sparse` default features | **Run** | `cargo build` PASS, `cargo fmt -- --check` PASS, `cargo clippy` 0 warnings in `cs.rs` |
| Linux x86-64 `nalgebra-sparse --features compare,proptest-support,io,serde-serialize` (`--release`) | **Run** | 129 unit tests + 33 doc tests PASSED |
| `wasm32-unknown-unknown` (`nalgebra-sparse`) | **Compiled only** | `cargo check --target wasm32-unknown-unknown` PASS |
| ARM64 / macOS / Windows | **Not tested** | Pure portable safe Rust; no platform-specific code |

## 4. Two-Reference Compatibility & Exact-`ℚ` Accuracy Audit

Deterministic `48 × 40 × 5` `f64` fixture (`alpha = 1.625`, `beta = -0.375`, ~13 nnz/row, checked by `scripts/two_ref_check.py` against unmodified `upstream/main` `3142794` and exact Python `fractions.Fraction`):

| Arm | `n` | Diffs vs `main` | Max ULP vs `main` | Max Abs vs `main` | `main` Max Err vs `ℚ` | Cand Max Err vs `ℚ` | Closer / Farther / Tied |
|---|---:|---:|---:|---:|---:|---:|---|
| `native` SpMV (`nrhs=1`) | 48 | 23 | 3 | `1.332e-15` | `1.115e-15` | `6.744e-16` | 12 / 11 / 0 |
| `rattle-base` SpMV | 48 | 0 | 0 | `0.000e+00` | `1.115e-15` | `1.115e-15` | 0 / 0 / 0 |
| `rattle-opt` SpMV | 48 | 25 | 3 | `1.332e-15` | `1.115e-15` | `6.603e-16` | 16 / 9 / 0 |
| `native` SpMM NN (`nrhs=5`) | 240 | 19 (all in col 4; cols 0..3 = 0 ULP) | 4 | `1.776e-15` | `1.115e-15` | `1.115e-15` | 11 / 8 / 0 |
| `rattle-base` SpMM NN | 240 | 0 | 0 | `0.000e+00` | `1.115e-15` | `1.115e-15` | 0 / 0 / 0 |
| `rattle-opt` SpMM NN | 240 | 108 | 4 | `8.882e-16` | `1.115e-15` | `9.104e-16` | 65 / 43 / 0 |
| `native` SpMM NT (`nrhs=5`) | 240 | 19 (all in col 4; cols 0..3 = 0 ULP) | 4 | `1.776e-15` | `1.115e-15` | `1.115e-15` | 11 / 8 / 0 |
| `native` CSC NN (`nrhs=5`) | 240 | 133 | 8 | `8.882e-16` | `8.981e-16` | `8.981e-16` | 65 / 68 / 0 |

Worst-case individual triplets:
- `native` SpMV worst compat (`idx=26`): `ℚ = 2.1903804213986904`, `upstream = 2.1903804213986917`, `native = 2.1903804213986904` (`3 ULP`, native hits exact rounded `ℚ`).
- `native` SpMM NN/NT worst compat (`idx=215`, col 4): `ℚ = -3.492904802773297`, `upstream = -3.4929048027732965`, `native = -3.4929048027732983` (`4 ULP`, `1.776e-15`).
- `native` CSC NN worst compat (`idx=126`): `ℚ = 0.60275390787214633`, `upstream = 0.60275390787214578`, `native = 0.60275390787214667` (`8 ULP`, `8.882e-16`).

## 5. Pinned CPU-0 Interleaved 4-Arm Benchmark & Complete Cost

- **Machine:** AMD Ryzen 9 7900X3D 12-Core Processor, Linux x86-64, pinned to core 0 (`taskset -c 0`), 25 rounds after 150 ms CPU frequency warm-up + 3 warm-up rounds per arm, interleaved in one process.
- **Compiler & config:** `rustc 1.100.1`, `--release` (`opt-level = 3`, default `nalgebra-sparse` features, portable Rust scalar backend — `nalgebra-sparse` has no external SpBLAS backend).

| Workload | `upstream-shipped` (µs) | `native-backport` (µs) | Speedup vs shipped | `rattle-base` FFI (µs) | `rattle-opt` FFI (µs) |
|---|---:|---:|---:|---:|---:|
| `spmv_4096_nnz9_f64` (`nnz=35650`) | 37.242 | **19.430** | **1.92×** | 16.274 | 17.461 |
| `spmm_nn_4096x8_f64` (`nnz=35545`) | 202.494 | **114.292** | **1.77×** | 105.596 | 110.844 |
| `spmm_nn_1024x32_f64` (`nnz=31141`) | 544.386 | **226.853** | **2.40×** | 324.836 | 210.458 |
| `spmm_nt_1024x16_f64` (`nnz=31116`) | 327.026 | **118.666** | **2.76×** | 211.731 | 79.149 |
| `spmv_256_nnz16_f64` (`nnz=3817`) | 1.996 | **1.357** | **1.47×** | 1.164 | 1.234 |
| `spmm_nn_1024x5_f64` (`nnz=15648`) | 41.112 | **21.017** | **1.96×** | 23.589 | 18.876 |
| `spmm_csc_1024x8_f64` (`nnz=31148`) | 466.924 | **116.106** | **4.02×** | — | — |
| `spmm_nn_4096x8_f32` (`nnz=35453`) | 167.647 | **97.735** | **1.72×** | — | — |

- Remaining `native-backport` vs `rattle-opt` gap on `spmm_nt_1024x16_f64` (`118.7 µs` vs `79.1 µs`) is Bucket B: Rattle's x86-64 backend emits 256-bit AVX2+FMA `vmovupd` + `vfmadd231pd` with statically discharged bounds checks, whereas default portable `rustc` targets baseline x86-64 SSE2 (`mulpd`/`addpd`) with runtime bounds checks.

### Complete Cost

| Cost Metric | Before (`upstream/main` `3142794`) | After (`perf/sparse-spmm-csr-hoist` `f13d0e0`) | Delta |
|---|---:|---:|---:|
| Linked minimal binary `.text` (`size`) | 336,200 B | 341,738 B | +5,538 B (+1.6%) |
| Linked minimal binary total `dec` (`size`) | 350,122 B | 358,316 B | +8,194 B (+2.3%) |
| External runtime helpers (`nm -u`) | identical | identical | 0 new symbols |
| Stack scratch buffers | 0 B | 0 B (4 scalar accumulators = 32 B for `f64`) | +0 B scratch |
| Code maintenance (`git diff --stat`) | — | `cs.rs`: `+215/-33` (+182 net); `ops.rs`: `+232/-0` | 100% safe Rust, 0 new deps/options |

## 6. Reproducible Gate Verdict (`rattle_opt/scripts/check.sh`)

- `[1/6]` Portable Rattle proofs (`dsp_core` + `base` + `opt` + `nalgebra_bridge` + `libnalgebra_rattle.so`), 0 axioms, 0 `dsp_core` duplicates, 66 AVX2+FMA `vfmadd` instructions: **PASS**
- `[2/6]` Direct Rust FFI parity: **PASS**
- `[3/6]` Topic branch `perf/sparse-spmm-csr-hoist` hygiene (zero Rattle leakage), `cargo fmt`, `cargo clippy` (0 warnings in `cs.rs`), `--no-default-features`, default, `wasm32-unknown-unknown`, full `--release` test suite: **PASS**
- `[4/6]` Two-reference compatibility & exact-`ℚ` accuracy audit: **PASS**
- `[5/6]` Interleaved pinned CPU-0 4-arm benchmark: **PASS**
- `[6/6]` `untificate lint --as PR_BODY.md --json`: **PASS**

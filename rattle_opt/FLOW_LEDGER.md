# `nalgebra` (`nalgebra-sparse`) Flow Ledger

- **Scratchpad checkout:** `/home/offlineartisan/code/rattle-scratchpad/nalgebra`
- **Upstream repo:** `https://github.com/dimforge/nalgebra` (`Apache-2.0`)
- **Fork remote (`origin`):** `https://github.com/offlineartisan/nalgebra`
- **PR base branch:** `main` (`upstream/main` at `3142794`, verified via `git branch -r` and `.github/workflows/nalgebra-ci-build.yml`; no `dev` branch exists)
- **Branches:**
  - `rattle-opt`: Rattle proofs, Bazel module, C ABI header, FFI harness, check/bench scripts, Target Sheet, and Flow Ledger (`rattle_opt/`)
  - `perf/sparse-spmm-csr-hoist`: Clean native Rust optimization in `nalgebra-sparse/src/ops/serial/cs.rs` + unit tests (zero Rattle files)
- **Target sheet:** [`TARGET_SHEET.md`](TARGET_SHEET.md)
- **Host:** x86-64 Linux (`AMD Ryzen 9 7900X3D 12-Core Processor`, AVX2 + FMA + AVX-512), `rustc 1.100.1`, `cargo 1.100.1`, Bazel `8.4.2`

## 1. Upstream Rules & Scout Summary (per `rattlecage-pr` §1)

- **Effective license:** `Apache-2.0` (repo root `LICENSE`, `Cargo.toml`, `nalgebra-sparse/Cargo.toml`; zero copyleft files; `rattle-opt` is permissive).
- **AI policy:** None present (no `CONTRIBUTING.md` or `AI_POLICY.md` in repo). Full AI disclosure and proof-scope disclosure included per `rattlecage-pr` §2.
- **Issue-first / go-ahead rule:** None (`issue_first = false`).
- **Base branch & template:** Base branch is `main`. No `.github/PULL_REQUEST_TEMPLATE.md` present; use `rattlecage-pr` §2 layout.
- **Required checks (`.github/workflows/nalgebra-ci-build.yml`):** `cargo fmt -- --check`, `cargo clippy`, `cargo build --no-default-features` / default / `--all-features` in `nalgebra-sparse`, `cargo test --manifest-path=nalgebra-sparse/Cargo.toml --features compare,proptest-support,io,serde-serialize` (and `--release` with `slow-tests`).
- **Open & recently merged PRs touching target files:** None touch `nalgebra-sparse/src/ops/serial/cs.rs`.
- **Jev proof match (from scout dossier `nalgebra.json`):** `csr_dot_linalg (p=0.97)`, `jev_coverage = 1.33`, `jev_headroom = 2.79`; matched `dsp_core` primitives: `valid_csr`, `fir_mac_fma64`, `fir_mac_fma_f64x4`, `dot4_fma_f64x4`, `dot_4way_assoc_q`, `dot_4way_eq_seq_q`, `load_f64x4`. (Local `jev_proof_match.py` invocation hit a parser lookup failure on `pub fn load_f64x4` in `dsp_core/src/lib.rt`, so `dsp_core` was inspected directly per `rattlecage` Step 2.2.)

## 2. Rattle Proofs (`rattle_opt/base`, `rattle_opt/opt`, `rattle_opt/src`)

*(Populated in Step 2 & Step 3.)*

## 3. Native Rust Backport (`perf/sparse-spmm-csr-hoist`)

*(Populated in Step 4.)*

## 4. Two-Reference Compatibility & Accuracy Audit

*(Populated in Step 4.)*

## 5. Pinned CPU-0 Multi-Arm Benchmark & Complete Cost

*(Populated in Step 4.)*

## 6. Reproducible Gate Verdict (`rattle_opt/scripts/check.sh`)

*(Populated in Step 5.)*

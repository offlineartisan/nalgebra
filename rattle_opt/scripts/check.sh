#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RATTLE_OPT_DIR="$ROOT_DIR/rattle_opt"
RATTLE_DSP="${RATTLE_DSP:-${RATTLE_DSP:-$HOME/rattle}}"
DISK_CACHE="${RATTLE_BAZEL_DISK_CACHE:-$HOME/.cache/rattle-bazel-disk-cache}"
TOPIC_BRANCH="${NALGEBRA_TOPIC_BRANCH:-perf/sparse-spmm-csr-hoist}"
TMP_WT="$HOME/scratch/nalgebra-check-wt-$$"

cleanup() {
    if [[ -d "$TMP_WT" ]]; then
        git -C "$ROOT_DIR" worktree remove --force "$TMP_WT" 2>/dev/null || rm -rf "$TMP_WT"
    fi
    rm -f "/tmp/nalgebra_check_up_$$.json" "/tmp/nalgebra_check_nat_$$.json"
}
trap cleanup EXIT

echo "=== [1/6] Portable Rattle proofs, 0-axiom/0-dup audit, and libnalgebra_rattle.so ==="
(
    cd "$RATTLE_OPT_DIR"
    bazel test --override_module=rattle="${RATTLE_DSP:-$HOME/rattle}/rattle" --override_module=rattle_dsp_proofs="${RATTLE_DSP:-$HOME/rattle}/proofs" --nocache_test_results --disk_cache="$DISK_CACHE" \
        @rattle_dsp_proofs//dsp_core:dsp_core_test //base/... //opt/...
    bazel build --override_module=rattle="${RATTLE_DSP:-$HOME/rattle}/rattle" --override_module=rattle_dsp_proofs="${RATTLE_DSP:-$HOME/rattle}/proofs" --disk_cache="$DISK_CACHE" //:nalgebra_bridge //:libnalgebra_rattle.so
    mkdir -p build
    cp -f bazel-bin/libnalgebra_rattle.so build/libnalgebra_rattle.so
    bazel shutdown
)

# 0-axiom check (ignoring comments)
if rg -n --glob '*.rt' --glob '*.antt' '(^|[^a-zA-Z0-9_-])(axiom|sorry|admit|todo!|unimplemented!|trusted)\b' \
    "$RATTLE_OPT_DIR/base" "$RATTLE_OPT_DIR/opt" "$RATTLE_OPT_DIR/proofs" "$RATTLE_OPT_DIR/src" \
    | grep -v -E ':[0-9]+:\s*(--|//)'; then
    echo "ERROR: forbidden proof token found"
    exit 1
fi

# 0 duplicates of dsp_core
DUP_OUT="$(python3 "$RATTLE_DSP/docs/dsp/tools/dup_scan.py" --min 2 --extra "$RATTLE_OPT_DIR")"
if echo "$DUP_OUT" | grep -q "yes"; then
    echo "ERROR: duplicate of dsp_core found:"
    echo "$DUP_OUT"
    exit 1
fi

# Codegen audit: AVX2+FMA present, 0 ud2 inside exported kernels
VFMADD_CNT="$(objdump -d -j .rattle.text "$RATTLE_OPT_DIR/build/libnalgebra_rattle.so" | grep -c "vfmadd" || true)"
if [[ "$VFMADD_CNT" -lt 10 ]]; then
    echo "ERROR: expected AVX2+FMA vfmadd instructions in .rattle.text, found $VFMADD_CNT"
    exit 1
fi
echo "Rattle proofs OK (0 axioms, 0 dsp_core duplicates, $VFMADD_CNT vfmadd instructions in .rattle.text)"

echo "=== [2/6] Direct Rust FFI parity (rattle-opt branch baseline vs libnalgebra_rattle.so) ==="
(
    cd "$RATTLE_OPT_DIR/harness"
    NALGEBRA_RATTLE_LIB_DIR="$RATTLE_OPT_DIR/build" cargo build --release --quiet
    taskset -c 0 ./target/release/nalgebra-rattle-harness parity
    taskset -c 0 ./target/release/nalgebra-rattle-harness dump-two-ref "/tmp/nalgebra_check_up_$$.json"
)

echo "=== [3/6] Topic branch ($TOPIC_BRANCH) hygiene, fmt, clippy, builds, wasm32, full test suite ==="
mkdir -p "$HOME/scratch"
git -C "$ROOT_DIR" worktree add --detach "$TMP_WT" "$TOPIC_BRANCH" >/dev/null
if [[ -e "$TMP_WT/rattle_opt" ]]; then
    echo "ERROR: rattle_opt/ leaked onto $TOPIC_BRANCH!"
    exit 1
fi
(
    cd "$TMP_WT"
    cargo fmt -- --check
    if cargo clippy --manifest-path nalgebra-sparse/Cargo.toml 2>&1 | grep -q "ops/serial/cs.rs"; then
        echo "ERROR: clippy warning in cs.rs"
        exit 1
    fi
    cargo build --manifest-path nalgebra-sparse/Cargo.toml --no-default-features --quiet
    cargo build --manifest-path nalgebra-sparse/Cargo.toml --quiet
    if rustup target list --installed | grep -q "^wasm32-unknown-unknown$"; then
        cargo check --target wasm32-unknown-unknown --manifest-path nalgebra-sparse/Cargo.toml --quiet
    fi
    cargo test --release --manifest-path nalgebra-sparse/Cargo.toml \
        --features compare,proptest-support,io,serde-serialize --quiet
)
echo "Topic branch $TOPIC_BRANCH passed all native gates!"

echo "=== [4/6] Two-reference compatibility & exact-Q accuracy audit on $TOPIC_BRANCH ==="
cp -a "$RATTLE_OPT_DIR/harness" "$TMP_WT/tmp_harness"
rm -rf "$TMP_WT/tmp_harness/target"
sed -i "s|path = \"../..\"|path = \"$TMP_WT\"|g; s|path = \"../../nalgebra-sparse\"|path = \"$TMP_WT/nalgebra-sparse\"|g" \
    "$TMP_WT/tmp_harness/Cargo.toml"
(
    cd "$TMP_WT/tmp_harness"
    NALGEBRA_RATTLE_LIB_DIR="$RATTLE_OPT_DIR/build" cargo build --release --quiet
    taskset -c 0 ./target/release/nalgebra-rattle-harness parity
    taskset -c 0 ./target/release/nalgebra-rattle-harness dump-two-ref "/tmp/nalgebra_check_nat_$$.json"
)
python3 "$RATTLE_OPT_DIR/scripts/two_ref_check.py" "/tmp/nalgebra_check_up_$$.json" "/tmp/nalgebra_check_nat_$$.json"

echo "=== [5/6] Interleaved pinned CPU-0 4-arm benchmark ==="
(
    cd "$TMP_WT/tmp_harness"
    taskset -c 0 ./target/release/nalgebra-rattle-harness bench all
)

echo "=== [6/6] PR description lint (untificate) ==="
if command -v untificate >/dev/null 2>&1 && [[ -f "$RATTLE_OPT_DIR/PR_BODY.md" ]]; then
    untificate lint --as PR_BODY.md --json < "$RATTLE_OPT_DIR/PR_BODY.md"
fi

echo "ALL CHECKS PASSED (exit 0)"

#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RATTLE_OPT_DIR="$ROOT_DIR/rattle_opt"
DISK_CACHE="${RATTLE_BAZEL_DISK_CACHE:-$HOME/.cache/rattle-bazel-disk-cache}"

if [[ ! -f "$RATTLE_OPT_DIR/build/libnalgebra_rattle.so" ]]; then
    mkdir -p "$RATTLE_OPT_DIR/build"
    (cd "$RATTLE_OPT_DIR" && bazel build --disk_cache="$DISK_CACHE" //:libnalgebra_rattle.so)
    cp -f "$RATTLE_OPT_DIR/bazel-bin/libnalgebra_rattle.so" "$RATTLE_OPT_DIR/build/libnalgebra_rattle.so"
    (cd "$RATTLE_OPT_DIR" && bazel shutdown)
fi

cd "$RATTLE_OPT_DIR/harness"
NALGEBRA_RATTLE_LIB_DIR="$RATTLE_OPT_DIR/build" cargo build --release --quiet
taskset -c 0 ./target/release/nalgebra-rattle-harness bench all

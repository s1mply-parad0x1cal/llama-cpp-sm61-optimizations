#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 2 ]; then
    echo "Usage: $0 <build_dir> <tu_target_or_relpath> [ops_comma_sep] [tu_obj_override]" >&2
    echo "Example: $0 build-v4-nommq ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/fattn-vec-instance-f16-q8_0-q8_0.cu.o FLASH_ATTN_EXT,MUL_MAT" >&2
    exit 1
fi

BUILD_DIR="$(realpath "$1")"
TU_TARGET="$2"
OPS="${3:-FLASH_ATTN_EXT,SWIGLU,GEGLU,MUL_MAT}"
TU_OBJ="${4:-$BUILD_DIR/$TU_TARGET}"

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CUDA_DEV="${CUDA_DEV:-0}"
# Masking CUDA_VISIBLE_DEVICES to a single ordinal remaps that GPU to logical CUDA0.
DEVICE_NAME="${DEVICE_NAME:-CUDA0}"
RELINK_TARGETS="${RELINK_TARGETS:-ggml-cuda test-backend-ops}"
AUDIT_OUT_DIR="${AUDIT_OUT_DIR:-$BUILD_DIR/verify_fast}"
DRY_RUN="${DRY_RUN:-0}"
SKIP_OPS="${SKIP_OPS:-0}"

mkdir -p "$AUDIT_OUT_DIR"

if [ "$DRY_RUN" = "1" ]; then
    echo "[dry-run] Stage 1/4: ninja -C '$BUILD_DIR' '$TU_TARGET'"
    echo "[dry-run] Stage 2/4: '$SCRIPT_DIR/dump_telemetry.sh' --all -o '$AUDIT_OUT_DIR/res_usage.txt' '$TU_OBJ'"
    if [ "$SKIP_OPS" != "1" ]; then
        echo "[dry-run] Stage 3/4: ninja -C '$BUILD_DIR' $RELINK_TARGETS"
        echo "[dry-run] Stage 4/4: CUDA_VISIBLE_DEVICES='$CUDA_DEV' '$BUILD_DIR/bin/test-backend-ops' test -b '$DEVICE_NAME' -o '$OPS'"
    fi
    exit 0
fi

echo "=== Stage 1/4: Incremental compile ($TU_TARGET) ==="
ninja -C "$BUILD_DIR" "$TU_TARGET"

echo "=== Stage 2/4: Incremental sm_61 spill audit (all kernels in $TU_OBJ) ==="
if [ ! -f "$TU_OBJ" ]; then
    echo "ERROR: Object file not found after build: $TU_OBJ (pass 4th arg tu_obj_override)." >&2
    exit 1
fi
"$SCRIPT_DIR/dump_telemetry.sh" --all -o "$AUDIT_OUT_DIR/res_usage.txt" "$TU_OBJ"

fn_count=$(grep -c 'Function ' "$AUDIT_OUT_DIR/res_usage.txt" || true)
if [ "$fn_count" -eq 0 ]; then
    echo "ERROR: Telemetry parsed 0 kernels from $TU_OBJ ($AUDIT_OUT_DIR/res_usage.txt)." >&2
    exit 1
fi

if grep -qE 'STACK:[1-9]|[1-9][0-9]* bytes spill' "$AUDIT_OUT_DIR/res_usage.txt"; then
    echo "ERROR: Spill/stack usage detected in $AUDIT_OUT_DIR/res_usage.txt:" >&2
    grep -nE 'Function |STACK:[1-9]|[1-9][0-9]* bytes spill' "$AUDIT_OUT_DIR/res_usage.txt" | awk 'NR<=40' >&2 || true
    exit 1
fi

if [ "$SKIP_OPS" = "1" ]; then
    echo "=== Stages 3–4/4: Skipped (SKIP_OPS=1) ==="
    exit 0
fi

echo "=== Stage 3/4: Relink backend & test target ($RELINK_TARGETS) ==="
read -ra _relink_arr <<< "$RELINK_TARGETS"
ninja -C "$BUILD_DIR" "${_relink_arr[@]}"

echo "=== Stage 4/4: Single-call test-backend-ops (-o $OPS) ==="
if [ -n "${LLAMA_SWAP_URL:-}" ]; then
    running=$(curl -sf --max-time 5 "${LLAMA_SWAP_URL%/}/running" || true)
    running_compact=$(printf '%s' "$running" | tr -d ' \t\r\n')
    if [ "$running_compact" != '{"running":[]}' ]; then
        echo "ERROR: Router at ${LLAMA_SWAP_URL} is unreachable or busy: ${running}" >&2
        exit 1
    fi
fi

CUDA_VISIBLE_DEVICES="$CUDA_DEV" "$BUILD_DIR/bin/test-backend-ops" test -b "$DEVICE_NAME" -o "$OPS"

#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <path/to/libggml-cuda.so|llama-bench> [output_file]" >&2
    exit 1
fi

LIB_PATH="$1"
OUT_FILE="${2:-}"
CUOBJDUMP="${CUOBJDUMP:-$(command -v cuobjdump || echo /opt/cuda/bin/cuobjdump)}"

if [ ! -x "$CUOBJDUMP" ]; then
    echo "ERROR: cuobjdump not found or not executable at '$CUOBJDUMP'. Set CUOBJDUMP=/path/to/cuobjdump." >&2
    exit 1
fi

if [ ! -e "$LIB_PATH" ]; then
    echo "ERROR: target binary or shared library not found: $LIB_PATH" >&2
    exit 1
fi

run_dump() {
    "$CUOBJDUMP" --gpu-architecture sm_61 -res-usage "$LIB_PATH" | awk '
    /Function / {
        fn=$0
        show = (fn ~ /flash_attn/ || fn ~ /mul_mat_vec_q/ || fn ~ /mul_mat_q_few/ || fn ~ /mul_mat_qI/ || fn ~ /quantize_mmq/)
    }
    show { print }
    '
}

if [ -n "$OUT_FILE" ]; then
    mkdir -p "$(dirname "$OUT_FILE")"
    run_dump > "$OUT_FILE"
    echo "Wrote telemetry to $OUT_FILE ($(wc -l < "$OUT_FILE") lines)"
else
    run_dump
fi

#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <path/to/libggml-cuda.so|llama-bench|file.cu.o> [output_file | more_objs...]" >&2
    echo "       $0 [--filter REGEX] [-o output_file] <target1> [target2...]" >&2
    exit 1
fi

CUOBJDUMP="${CUOBJDUMP:-$(command -v cuobjdump || echo /opt/cuda/bin/cuobjdump)}"
FILTER_REGEX="${DUMP_TELEMETRY_FILTER:-flash_attn|mul_mat_vec_q|mul_mat_q_few|mul_mat_qI|quantize_mmq}"
OUT_FILE=""
TARGETS=()

while [ $# -gt 0 ]; do
    case "$1" in
        -o|--out)
            [ $# -ge 2 ] || { echo "ERROR: Missing value for $1" >&2; exit 1; }
            OUT_FILE="$2"
            shift 2
            ;;
        --filter)
            [ $# -ge 2 ] || { echo "ERROR: Missing value for --filter" >&2; exit 1; }
            FILTER_REGEX="$2"
            shift 2
            ;;
        --)
            shift
            TARGETS+=("$@")
            break
            ;;
        *)
            TARGETS+=("$1")
            shift
            ;;
    esac
done

# Backward-compatible 2-arg form: dump_telemetry.sh <lib.so> <output_file>
if [ -z "$OUT_FILE" ] && [ "${#TARGETS[@]}" -eq 2 ]; then
    case "${TARGETS[1]}" in
        *.o|*.so|*.so.*|*/llama-bench|*/llama-server) ;;
        *)
            OUT_FILE="${TARGETS[1]}"
            TARGETS=("${TARGETS[0]}")
            ;;
    esac
fi

if [ "${#TARGETS[@]}" -eq 0 ]; then
    echo "ERROR: No target binary, shared library, or .cu.o provided." >&2
    exit 1
fi

if [ ! -x "$CUOBJDUMP" ]; then
    echo "ERROR: cuobjdump not found or not executable at '$CUOBJDUMP'. Set CUOBJDUMP=/path/to/cuobjdump." >&2
    exit 1
fi

for target in "${TARGETS[@]}"; do
    if [ ! -e "$target" ]; then
        echo "ERROR: target binary or object file not found: $target" >&2
        exit 1
    fi
done

run_dump() {
    local target
    for target in "${TARGETS[@]}"; do
        "$CUOBJDUMP" --gpu-architecture sm_61 -res-usage "$target" | awk -v fre="$FILTER_REGEX" '
        /Function / {
            show = ($0 ~ fre)
        }
        show { print }
        '
    done
}

if [ -n "$OUT_FILE" ]; then
    mkdir -p "$(dirname "$OUT_FILE")"
    run_dump > "$OUT_FILE"
    echo "Wrote telemetry to $OUT_FILE ($(wc -l < "$OUT_FILE") lines)"
else
    run_dump
fi

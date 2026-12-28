#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 [--all] [--filter REGEX] [-o output_file] <target1> [target2...]" >&2
    echo "       $0 <path/to/libggml-cuda.so|llama-bench|file.cu.o> [output_file | more_objs...]" >&2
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
        --all)
            FILTER_REGEX=".*"
            shift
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
    local total_fns=0
    local out
    local rc
    for target in "${TARGETS[@]}"; do
        rc=0
        out=$("$CUOBJDUMP" --gpu-architecture sm_61 -res-usage "$target" | awk -v fre="$FILTER_REGEX" '
        /Function / {
            show = ($0 ~ fre)
        }
        show { print }
        ') || rc=$?
        if [ "$rc" -ne 0 ]; then
            echo "ERROR: cuobjdump pipeline failed (rc=$rc) on: $target" >&2
            return "$rc"
        fi
        if [ -n "$out" ]; then
            printf '%s\n' "$out"
            local n_fn
            n_fn=$(printf '%s\n' "$out" | grep -c 'Function ' || true)
            total_fns=$((total_fns + n_fn))
        fi
    done
    if [ "$total_fns" -eq 0 ]; then
        echo "ERROR: Zero kernels matched telemetry filter '$FILTER_REGEX' in: ${TARGETS[*]}" >&2
        return 1
    fi
}

if [ -n "$OUT_FILE" ]; then
    mkdir -p "$(dirname "$OUT_FILE")"
    tmp_out=$(mktemp "${OUT_FILE}.XXXXXX")
    if run_dump > "$tmp_out"; then
        mv -f "$tmp_out" "$OUT_FILE"
        echo "Wrote telemetry to $OUT_FILE ($(wc -l < "$OUT_FILE") lines)"
    else
        rc=$?
        rm -f "$tmp_out"
        exit "$rc"
    fi
else
    run_dump
fi

#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 2 ]; then
    echo "Usage: $0 <build_dir> <tag> [model_keys_or_paths_space_sep] [mode: full|quick]" >&2
    exit 1
fi

BUILD_DIR="$(realpath "$1")"
TAG="$2"
MODEL_FILTER="${3:-ud_q4_k_xl ud_q3_k_xl ud_iq3_xxs}"
MODE="${4:-full}"

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${OUT_DIR:-$ROOT/results/$TAG}"
mkdir -p "$OUT_DIR"

CUDA_DEV="${CUDA_DEV:-0}"
DEVICE_NAME="${DEVICE_NAME:-CUDA${CUDA_DEV}}"
THREADS="${THREADS:-8}"
PORT="${PORT:-18199}"
MODEL_DIR="${MODEL_DIR:-$HOME/ai_models}"
MAX_IDLE_MIB="${MAX_IDLE_MIB:-64}"
MAX_TEMP_C="${MAX_TEMP_C:-85}"
LLAMA_SWAP_URL="${LLAMA_SWAP_URL:-}"
ALLOW_SWAP_UNLOAD="${ALLOW_SWAP_UNLOAD:-0}"
RUN_MTP="${RUN_MTP:-auto}"

export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"

ensure_gpu_idle() {
    case "$ALLOW_SWAP_UNLOAD" in
        0|false|no|1|true|yes) ;;
        *)
            echo "ERROR: Invalid ALLOW_SWAP_UNLOAD='$ALLOW_SWAP_UNLOAD' (expected 0|false|no|1|true|yes)" >&2
            exit 1
            ;;
    esac

    if [ -n "$LLAMA_SWAP_URL" ]; then
        local base_url="${LLAMA_SWAP_URL%/}"
        local running running_compact
        if ! running=$(curl -sf --max-time 5 "${base_url}/running") || [ -z "$running" ]; then
            echo "ERROR: Failed to query ${base_url}/running (fail-closed router idle check)." >&2
            exit 1
        fi
        running_compact=$(printf '%s' "$running" | tr -d ' \t\r\n')
        if [ "$running_compact" != '{"running":[]}' ]; then
            case "$ALLOW_SWAP_UNLOAD" in
                1|true|yes)
                    echo "Unloading active router model(s) at ${base_url} (ALLOW_SWAP_UNLOAD=1)..."
                    if ! curl -sf --max-time 10 -X POST "${base_url}/api/models/unload" >/dev/null 2>&1; then
                        if ! curl -sf --max-time 10 -X POST "${base_url}/unload" >/dev/null 2>&1; then
                            echo "ERROR: Router unload request failed at ${base_url}." >&2
                            exit 1
                        fi
                    fi
                    sleep 2
                    if ! running=$(curl -sf --max-time 5 "${base_url}/running") || [ -z "$running" ]; then
                        echo "ERROR: Failed to verify ${base_url}/running after unload." >&2
                        exit 1
                    fi
                    running_compact=$(printf '%s' "$running" | tr -d ' \t\r\n')
                    if [ "$running_compact" != '{"running":[]}' ]; then
                        echo "ERROR: Router at ${base_url} still reports active model(s) after unload: ${running}" >&2
                        exit 1
                    fi
                    ;;
                *)
                    echo "ERROR: Router at ${base_url} reports active model(s): ${running}. Benchmarking is read-only by default; unload manually or set ALLOW_SWAP_UNLOAD=1 to explicitly allow eviction." >&2
                    exit 1
                    ;;
            esac
        fi
    fi

    local stats mem temp
    if ! stats=$(nvidia-smi --id="$CUDA_DEV" --query-gpu=memory.used,temperature.gpu --format=csv,noheader,nounits 2>/dev/null | tr -d ' ') || [ -z "$stats" ]; then
        echo "ERROR: Failed to query GPU ${CUDA_DEV} via nvidia-smi (fail-closed idle check)." >&2
        exit 1
    fi
    mem="${stats%,*}"
    temp="${stats#*,}"
    if ! [[ "$mem" =~ ^[0-9]+$ ]] || ! [[ "$temp" =~ ^[0-9]+$ ]]; then
        echo "ERROR: Unexpected nvidia-smi output for GPU ${CUDA_DEV}: '$stats'" >&2
        exit 1
    fi
    if [ "$mem" -ge "$MAX_IDLE_MIB" ]; then
        echo "ERROR: GPU ${CUDA_DEV} (${DEVICE_NAME}) has ${mem} MiB used (>= ${MAX_IDLE_MIB} MiB limit) before benchmark!" >&2
        exit 1
    fi
    if [ "$temp" -ge "$MAX_TEMP_C" ]; then
        echo "ERROR: GPU ${CUDA_DEV} (${DEVICE_NAME}) temperature ${temp}C >= ${MAX_TEMP_C}C stop threshold!" >&2
        exit 1
    fi
    echo "${DEVICE_NAME} idle verified: ${mem} MiB used, ${temp} C"
}

get_model_path() {
    local spec="$1"
    case "$spec" in
        ud_q4_k_xl) echo "$MODEL_DIR/Qwen3.5-9B-MTP-UD-Q4_K_XL.gguf" ;;
        ud_q3_k_xl) echo "$MODEL_DIR/Qwen3.5-9B-MTP-UD-Q3_K_XL.gguf" ;;
        ud_iq3_xxs) echo "$MODEL_DIR/Qwen3.5-9B-MTP-UD-IQ3_XXS.gguf" ;;
        *)
            if [ -f "$spec" ]; then
                realpath "$spec"
            elif [ -f "$MODEL_DIR/$spec" ]; then
                realpath "$MODEL_DIR/$spec"
            else
                echo "ERROR: Unknown model key or missing file: $spec (searched cwd and MODEL_DIR=$MODEL_DIR)" >&2
                exit 1
            fi
            ;;
    esac
}

get_model_slug() {
    local spec="$1"
    case "$spec" in
        ud_q4_k_xl|ud_q3_k_xl|ud_iq3_xxs) echo "$spec" ;;
        *)
            local base
            base="$(basename "$spec")"
            base="${base%.gguf}"
            echo "$base" | tr '[:upper:]' '[:lower:]' | sed 's/[^a-z0-9._-]/_/g'
            ;;
    esac
}

should_run_mtp() {
    local model_path="$1"
    case "$RUN_MTP" in
        1|true|yes) return 0 ;;
        0|false|no) return 1 ;;
        auto)
            case "$(basename "$model_path")" in
                *[Mm][Tt][Pp]*) return 0 ;;
                *) return 1 ;;
            esac
            ;;
        *)
            echo "ERROR: Invalid RUN_MTP='$RUN_MTP' (expected auto|0|1)" >&2
            exit 1
            ;;
    esac
}

run_server_mtp() {
    local model_path="$1"
    local model_key="$2"
    local n_draft="$3"
    local log_file="$OUT_DIR/${model_key}_mtp${n_draft}_server.log"
    local out_json="$OUT_DIR/${model_key}_mtp${n_draft}.json"

    ensure_gpu_idle
    "$BUILD_DIR/bin/llama-server" \
        -m "$model_path" \
        --host 127.0.0.1 --port "$PORT" \
        --device "$DEVICE_NAME" --split-mode none --main-gpu "$CUDA_DEV" --gpu-layers all \
        --jinja --ctx-size 16384 --predict 256 --parallel 1 \
        --threads "$THREADS" --threads-batch "$THREADS" --batch-size 512 --ubatch-size 512 \
        --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on \
        --fit off --cache-ram 0 --ctx-checkpoints 0 --no-context-shift --no-warmup \
        --load-mode none --no-op-offload --slots --kv-offload \
        --spec-type draft-mtp --spec-draft-n-max "$n_draft" \
        --reasoning-format deepseek --reasoning off \
        --chat-template-kwargs '{"enable_thinking":false}' \
        >"$log_file" 2>&1 &
    local srv_pid=$!
    stop_bg_procs() {
        if kill -0 "$srv_pid" 2>/dev/null; then
            kill -TERM "$srv_pid" 2>/dev/null || true
            for _ in $(seq 1 50); do
                kill -0 "$srv_pid" 2>/dev/null || break
                sleep 0.1
            done
            kill -KILL "$srv_pid" 2>/dev/null || true
        fi
        wait "$srv_pid" 2>/dev/null || true
    }
    trap stop_bg_procs RETURN

    for _ in $(seq 1 120); do
        if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
            break
        fi
        if ! kill -0 "$srv_pid" 2>/dev/null; then
            echo "ERROR: llama-server exited prematurely (see $log_file)" >&2
            tail -n 30 "$log_file" >&2 || true
            exit 1
        fi
        sleep 0.5
    done
    if ! curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
        echo "ERROR: llama-server failed health check (see $log_file)" >&2
        tail -n 30 "$log_file" >&2 || true
        exit 1
    fi

    python3 - "$PORT" "$out_json" "$MODE" <<'PYEOF'
import json
import sys
import time
import urllib.request

port = int(sys.argv[1])
out_path = sys.argv[2]
mode = sys.argv[3]
url = f"http://127.0.0.1:{port}/v1/chat/completions"

def call_srv(messages, temp=0.0, max_tokens=256, seed=42):
    payload = {
        "model": "sm61-bench",
        "messages": messages,
        "temperature": temp,
        "top_p": 1.0 if temp == 0.0 else 0.8,
        "top_k": 1 if temp == 0.0 else 20,
        "seed": seed,
        "max_tokens": max_tokens,
        "cache_prompt": False,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    return {
        "wall_s": dt,
        "timings": data.get("timings", {}),
        "text": data["choices"][0]["message"]["content"],
    }

short_prompt = (
    "Write a self-contained CUDA C++ device function using __dp4a and warp shuffles "
    "to compute a quantized int8 dot product over a 256-element K tile, followed by a "
    "concise technical explanation of register pressure and shared memory bank conflicts."
)

# Warmup
_ = call_srv([{"role": "user", "content": "Say ok."}], temp=0.0, max_tokens=16, seed=42)

results = []
# Case 1: Deterministic greedy coding output (checks parity + acceptance)
results.append(("short_greedy", call_srv([{"role": "user", "content": short_prompt}], temp=0.0, max_tokens=256, seed=42)))

# Case 2: Sampling temp=0.7
results.append(("short_temp07", call_srv([{"role": "user", "content": short_prompt}], temp=0.7, max_tokens=256, seed=42)))

if mode == "full":
    # Case 3: ~4K context prompt to trigger long KV FlashAttention during MTP verification
    filler = (
        "Passive SIMD dot products using dp4a process four int8 multiply-accumulates per 32-bit register. "
        "Pascal GP104 provides 256 KB register file per SM and 96 KB shared memory per SM with 48 KB per block. "
    ) * 95
    long_prompt = filler + "\nSummarize the architectural bottleneck above and write a short C++ helper function."
    results.append(("ctx4k_greedy", call_srv([{"role": "user", "content": long_prompt}], temp=0.0, max_tokens=192, seed=42)))

out_obj = {}
for name, r in results:
    out_obj[name] = r
    t = r["timings"]
    dn = t.get("draft_n", 0)
    da = t.get("draft_n_accepted", 0)
    acc = (100.0 * da / dn) if dn else 0.0
    print(f"  [{name}] pp={t.get('prompt_n',0)} ({t.get('prompt_per_second',0):.2f} tok/s), "
          f"tg={t.get('predicted_n',0)} ({t.get('predicted_per_second',0):.2f} tok/s), "
          f"draft={da}/{dn} ({acc:.1f}%), wall={r['wall_s']:.2f}s")

with open(out_path, "w") as f:
    json.dump(out_obj, f, indent=2)
PYEOF

    stop_bg_procs
    trap - RETURN
    sleep 1
}

# Write raw llama-bench JSONL to disk atomically per invocation so parser errors
# never discard completed GPU captures.
run_bench_capture() {
    local out_file="$1"
    shift
    local tmp_out
    tmp_out=$(mktemp "${out_file}.XXXXXX")
    if "$BUILD_DIR/bin/llama-bench" "$@" > "$tmp_out"; then
        cat "$tmp_out" >> "$out_file"
        rm -f "$tmp_out"
    else
        local rc=$?
        echo "ERROR: llama-bench failed (rc=$rc); preserving partial capture at $tmp_out" >&2
        cat "$tmp_out" >> "$out_file" || true
        rm -f "$tmp_out"
        return "$rc"
    fi
}

for spec in $MODEL_FILTER; do
    MPATH=$(get_model_path "$spec")
    MKEY=$(get_model_slug "$spec")
    if [ ! -f "$MPATH" ]; then
        echo "ERROR: Missing model $MPATH" >&2
        exit 1
    fi

    echo "=== Running llama-bench [$TAG] on $MKEY ($MODE) ==="
    ensure_gpu_idle
    if [ -n "${REPS:-}" ]; then
        RUN_REPS="$REPS"
    elif [ "$MODE" = "quick" ]; then
        RUN_REPS=3
    else
        RUN_REPS=5
    fi

    BENCH_OUT="$OUT_DIR/${MKEY}_bench.jsonl"
    rm -f "$BENCH_OUT"

    # 1) Prefill + Decode Q8_0 KV (d=0)
    run_bench_capture "$BENCH_OUT" \
        -m "$MPATH" -dev "$DEVICE_NAME" -sm none -mg "$CUDA_DEV" -ngl 99 -fa 1 -lm none \
        -t "$THREADS" -p 512,2048 -n 128 -ctk q8_0 -ctv q8_0 -r "$RUN_REPS" -o jsonl

    # 2) Consolidated microbatches + filled-context decode (reuses llama-bench cstate KV depth cache; avoids reload)
    if [ "$MODE" = "full" ]; then
        run_bench_capture "$BENCH_OUT" \
            -m "$MPATH" -dev "$DEVICE_NAME" -sm none -mg "$CUDA_DEV" -ngl 99 -fa 1 -lm none \
            -t "$THREADS" -p 1,2,3,4,8 -ub 8 -b 8 -n 64 -d 2048,8192,16384 -ctk q8_0 -ctv q8_0 -r "$RUN_REPS" -o jsonl
        run_bench_capture "$BENCH_OUT" \
            -m "$MPATH" -dev "$DEVICE_NAME" -sm none -mg "$CUDA_DEV" -ngl 99 -fa 1 -lm none \
            -t "$THREADS" -p 1,3,4 -ub 8 -b 8 -n 64 -d 2048,8192 -ctk q4_0 -ctv q4_0 -r "$RUN_REPS" -o jsonl
    else
        run_bench_capture "$BENCH_OUT" \
            -m "$MPATH" -dev "$DEVICE_NAME" -sm none -mg "$CUDA_DEV" -ngl 99 -fa 1 -lm none \
            -t "$THREADS" -p 1,3,4 -ub 8 -b 8 -n 64 -d 2048,8192 -ctk q8_0 -ctv q8_0 -r "$RUN_REPS" -o jsonl
    fi

    # Non-destructive decoupled JSONL check (never modifies raw $BENCH_OUT)
    if ! python3 - "$BENCH_OUT" <<'PY'
import json, sys
p = sys.argv[1]
ok = bad = 0
for ln in open(p, errors="replace"):
    s = ln.strip()
    if not s:
        continue
    try:
        json.loads(s)
        ok += 1
    except json.JSONDecodeError:
        bad += 1
if bad or ok == 0:
    print(f"WARNING: {p} has {ok} valid / {bad} non-JSON lines (raw capture preserved).", file=sys.stderr)
    sys.exit(1)
print(f"  [JSONL] {p}: {ok} valid rows")
PY
    then
        echo "WARNING: Post-capture validation flagged $BENCH_OUT; raw capture kept intact." >&2
    fi

    if should_run_mtp "$MPATH"; then
        echo "=== Running draft-mtp server bench [$TAG] on $MKEY ==="
        run_server_mtp "$MPATH" "$MKEY" 2
        if [ "$MODE" = "full" ]; then
            run_server_mtp "$MPATH" "$MKEY" 3
        fi
    else
        echo "=== Skipping draft-mtp server bench [$TAG] for non-MTP model $MKEY ==="
    fi
done

echo "Completed benchmark suite [$TAG] -> $OUT_DIR"
echo "Parse separately: \"$ROOT/scripts/parse_results.py\" <base_tag> \"$TAG\""

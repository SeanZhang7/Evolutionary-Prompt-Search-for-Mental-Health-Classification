#!/usr/bin/env bash
set -euo pipefail
umask 077
usage() { echo "Usage: $0 [RUN_DIRECTORY]"; }
if [[ ${1:-} == --help || ${1:-} == -h ]]; then usage; exit 0; fi
if (( $# > 1 )); then usage >&2; exit 2; fi
if [[ "$(hostname -s)" != grace ]]; then
    echo "This launcher uses GPU 1 on grace. Run it on grace." >&2
    exit 1
fi
launcher=$(realpath -- "${BASH_SOURCE[0]}")
repo=$(cd -- "$(dirname -- "$launcher")/.." && pwd -P)
out=${1:-"$repo/experiment/runs/matched_g10_grace_gpu1_seqs8_20261204"}
mkdir -p -- "$out"
out=$(cd -- "$out" && pwd -P)
cd -- "$repo"
exec 9>"$out/local-run.lock"
flock -n 9 || { echo "This run already has a worker." >&2; exit 1; }
exec >>"$out/runner.log" 2>&1
log() { printf '%s %s\n' "$(date -Is)" "$*"; }
runtime=/nfs/u50/zhanh279/miniconda3/envs/prompt-search
export PATH="$runtime/bin:$PATH"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-a96bed2a-12ae-726a-b706-007b566a7925
export PROMPT_SEARCH_CONTEXT_TOKENS=8192 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2
export VLLM_NO_USAGE_STATS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
server_pid=
stop_server() {
    [[ -n "$server_pid" ]] || return 0
    kill -TERM -- "-$server_pid" 2>/dev/null || true
    for ((j=0; j<18; j++)); do
        kill -0 -- "-$server_pid" 2>/dev/null || break
        sleep 1
    done
    kill -KILL -- "-$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
    server_pid=
}
on_exit() {
    rc=$?
    trap - EXIT
    stop_server
    log "Worker exit code $rc"
    exit "$rc"
}
trap on_exit EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
trap 'exit 129' HUP
stage() { "$runtime/bin/python" -B scripts/matched_search.py --output "$out" --max-num-seqs 8 --stage "$@"; }
start_server() {
    local free total port deadline
    read -r free total < <(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free,memory.total --format=csv,noheader,nounits | tr -d ',')
    if (( free * 100 < total * 90 )); then
        log "GPU 1 has $free MiB free of $total MiB. Startup requires 90%."
        return 1
    fi
    port=$("$runtime/bin/python" -c 'import socket
with socket.socket() as s:
    s.bind(("127.0.0.1",0))
    print(s.getsockname()[1])')
    export PROMPT_SEARCH_BASE_URL="http://127.0.0.1:$port"
    log "Starting Qwen3.5-9B on GPU 1, port $port; $free MiB free; 8 sequences."
    setsid "$runtime/bin/vllm" serve ./LLM/Qwen3.5-9B --served-model-name qwen35-9b \
        --host 127.0.0.1 --port "$port" --dtype bfloat16 --tensor-parallel-size 1 \
        --max-model-len 8192 --max-num-seqs 8 --gpu-memory-utilization 0.90 \
        --language-model-only --enforce-eager --generation-config vllm --reasoning-parser qwen3 \
        --default-chat-template-kwargs '{"enable_thinking": false}' >>"$out/vllm.log" 2>&1 9>&- &
    server_pid=$!
    deadline=$((SECONDS + 900))
    until curl --noproxy '*' -fs --max-time 2 "$PROMPT_SEARCH_BASE_URL/v1/models" >/dev/null; do
        if ! kill -0 "$server_pid" 2>/dev/null || (( SECONDS >= deadline )); then
            log "Model startup failed; see vllm.log"
            return 1
        fi
        sleep 2
    done
    log "Model server ready (PID $server_pid)."
}
printf '%s\n' "$$" > "$out/worker.pid"
log "Starting worker $$ on grace GPU 1, commit $(git rev-parse --short HEAD); 8 concurrent posts."
if [[ -s "$out/results.md" ]]; then log "Results already exist."; exit 0; fi
stage prepare
pending=$(stage pending)
indices=()
if [[ -n "$pending" ]]; then IFS=, read -r -a indices <<< "$pending"; fi
log "Pending search trajectories: ${#indices[@]} of 114."
start_server
for i in "${indices[@]}"; do
    log "Starting trajectory index $i."
    if ! stage search --index "$i"; then
        if kill -0 "$server_pid" 2>/dev/null && curl --noproxy '*' -fs --max-time 4 "$PROMPT_SEARCH_BASE_URL/health" >/dev/null; then
            log "Trajectory index $i failed; checkpoint retained."
            exit 1
        fi
        log "Service unavailable during trajectory $i; restarting it once and resuming the checkpoint."
        stop_server
        start_server
        stage search --index "$i"
    fi
    log "Completed trajectory index $i."
done
log "Freezing winners and running confirmation."
stage confirm
stop_server
stage report
log "Finished: $out/results.md"

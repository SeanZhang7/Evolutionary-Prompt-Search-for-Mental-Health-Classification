#!/bin/bash -l
#SBATCH --account=def-lahnalaa_gpu
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=04:00:00
set -eo pipefail
umask 077

# Slurm spools this script, so the submitter passes the original project path.
repo=$1
output=$2
stage=$3
formal_max_num_seqs=${4:-1}
case "$formal_max_num_seqs" in
    1|8) ;;
    *) echo "Expected a formal --max-num-seqs value of 1 or 8" >&2; exit 2 ;;
esac
cd "$repo"
module load python/3.14.2 cuda/13.2 opencv/4.14.0
set -u
runtime=${MATCHED_RUNTIME:-"$(dirname -- "$repo")/.prompt-search-narval-gpu"}
python="$runtime/bin/python"
job=${SLURM_JOB_ID:?}
export PROMPT_SEARCH_CONTEXT_TOKENS=8192 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_ENGINE_READY_TIMEOUT_S=1200
export XDG_CACHE_HOME="${SLURM_TMPDIR:-/tmp/depsign-$job}/matched-cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
mkdir -p "$MPLCONFIGDIR"

run() {
    "$python" -B experiment/matched_search.py --output "$output" --max-num-seqs "$formal_max_num_seqs" --stage "$@"
}

benchmark_widths=()
benchmark_args=()
case "$stage" in
    search) index=${SLURM_ARRAY_TASK_ID:?} ;;
    finish) run freeze ;;
    benchmark) benchmark_widths=(1 8) ;;
    benchmark-wide) benchmark_widths=(8 16 32); benchmark_args=(--baseline-seqs 8) ;;
    *) echo "Unknown job stage $stage" >&2; exit 2 ;;
esac

# Hold a node-local port lock for this process's lifetime. A job-specific start
# point also spreads out simultaneous server startups on shared GPU nodes.
port_dir="/tmp/depsign-matched-ports-$(id -u)"
mkdir -p -m 700 "$port_dir"
[[ -O "$port_dir" && ! -L "$port_dir" ]] || { echo "Unsafe port-lock directory" >&2; exit 1; }
port=
for ((offset=0; offset<128; offset++)); do
    candidate=$((20000 + (job + offset) % 30000))
    exec {port_fd}>"$port_dir/$candidate.lock"
    if flock -n "$port_fd" && "$python" -B -c 'import socket,sys
with socket.socket() as probe:
    probe.bind(("127.0.0.1", int(sys.argv[1])))' "$candidate" 2>/dev/null; then
        port=$candidate
        break
    fi
    exec {port_fd}>&-
done
[[ -n "$port" ]] || { echo "No unused local port" >&2; exit 1; }
export PROMPT_SEARCH_BASE_URL="http://127.0.0.1:$port"
echo "Allocation $job, array ${SLURM_ARRAY_JOB_ID:-none}, index ${SLURM_ARRAY_TASK_ID:-none}, node $(hostname), stage $stage, port $port"
nvidia-smi -L

stop_server() {
    if [[ -n "${server_pid:-}" ]]; then
        local target=$server_pid i
        # The benchmark restarts on the same GPU. Reap the engine workers too.
        if (( ${#benchmark_widths[@]} )); then target="-$server_pid"; fi
        kill -TERM -- "$target" 2>/dev/null || true
        for ((i=0; i<15; i++)); do
            kill -0 -- "$target" 2>/dev/null || break
            sleep 1
        done
        # A cold-starting server can miss TERM and keep the allocation alive.
        # Slurm also collects descendants when this batch step exits.
        if kill -0 -- "$target" 2>/dev/null; then
            kill -KILL -- "$target" 2>/dev/null || true
        fi
        wait "$server_pid" 2>/dev/null || true
        server_pid=
    fi
}
trap stop_server EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

start_server() {
    local max_num_seqs=$1 log=$2 deadline
    local -a launcher=()
    if (( ${#benchmark_widths[@]} )); then launcher=(setsid); fi
    "${launcher[@]}" "$runtime/bin/vllm" serve ./LLM/Qwen3.5-9B --served-model-name qwen35-9b \
        --host 127.0.0.1 --port "$port" --dtype bfloat16 --tensor-parallel-size 1 \
        --max-model-len 8192 --max-num-seqs "$max_num_seqs" --gpu-memory-utilization 0.90 \
        --language-model-only --enforce-eager --generation-config vllm \
        --reasoning-parser qwen3 --default-chat-template-kwargs '{"enable_thinking": false}' >> "$log" 2>&1 &
    server_pid=$!
    # Allow cold filesystem and model imports on a newly assigned node.
    deadline=$((SECONDS + 1800))
    while (( SECONDS < deadline )); do
        if ! kill -0 "$server_pid" 2>/dev/null; then
            tail -n 25 "$log" >&2
            return 1
        fi
        if curl -fs --max-time 2 "$PROMPT_SEARCH_BASE_URL/v1/models" >/dev/null; then
            return 0
        fi
        sleep 2
    done
    echo "Model startup timed out; inspect $log" >&2
    return 1
}

if (( ${#benchmark_widths[@]} )); then
    for max_num_seqs in "${benchmark_widths[@]}"; do
        start_server "$max_num_seqs" "$output/vllm-$job-seqs-$max_num_seqs.log"
        "$python" -B experiment/matched_batch_benchmark.py --output "$output" --max-num-seqs "$max_num_seqs" "${benchmark_args[@]}"
        stop_server
    done
    exit 0
fi

echo "Formal vLLM max_num_seqs=$formal_max_num_seqs"
start_server "$formal_max_num_seqs" "$output/slurm/vllm-$job.log"
if [[ "$stage" == search ]]; then
    run search --index "$index"
else
    run confirm
    stop_server
    run report
fi

#!/bin/bash
set -eo pipefail
shopt -s inherit_errexit
umask 077
usage() {
    echo "Usage: $0 --output /absolute/path/to/prepared/scratch/run [--max-num-seqs 1|8] [--resume]" >&2
}
output=
resume=false
max_num_seqs=1
while (( $# )); do
    case "$1" in
        --output) (( $# >= 2 )) || { usage; exit 2; }; output=$2; shift 2 ;;
        --max-num-seqs)
            [[ ${2:-} == 1 || ${2:-} == 8 ]] || { usage; exit 2; }
            max_num_seqs=$2; shift 2 ;;
        --resume) resume=true; shift ;;
        *) usage; exit 2 ;;
    esac
done
[[ "$output" == /* ]] || { usage; exit 2; }
output=$(realpath -e -- "$output")
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
for mode in binary three_class; do
    [[ -s "$output/$mode/protocol.json" ]] || { echo "Run the offline prepare stage for $output first." >&2; exit 2; }
done
control="$output/slurm"
mkdir -p -m 700 -- "$control"
exec {submit_fd}>"$control/submit.lock"
flock -x "$submit_fd"
if [[ -s "$output/results.md" && -s "$output/binary/confirmation.json" && -s "$output/three_class/confirmation.json" ]]; then
    echo "Completed report: $output/results.md"
    exit 0
fi

# Keep a private, append-only history of submission attempts. In normal use a
# second invocation can attach a missing final job but never submits another array.
short_key=$(printf '%s' "$output" | sha256sum | cut -c 1-12)
round_number=1
shopt -s nullglob
rounds=("$control"/attempt-*)
if (( ${#rounds[@]} )); then
    round=${rounds[-1]}
    number=${round##*/attempt-}
    round_number=$((10#$number))
else
    round="$control/attempt-0001"
fi
mkdir -p -m 700 -- "$round"

# An intent is committed before sbatch. If interrupted between Slurm accepting
# the job and writing the ID, recover it by its unique job name.
record_id() {
    printf '%s\n' "$2" > "$1.tmp"
    mv -f -- "$1.tmp" "$1"
}
recover_id() {
    local stage=$1 name since queued history ids count
    [[ -f "$round/$stage.intent" && ! -f "$round/$stage.id" ]] || return 0
    name=$(cat "$round/$stage.intent")
    since=$(date -d "@$(stat -c %Y "$round/$stage.intent")" '+%Y-%m-%d')
    queued=$(squeue --me --name="$name" -h -o '%i')
    history=$(sacct -X -n -P --starttime="$since" --name="$name" -o JobID,JobName%64)
    ids=$( { printf '%s\n' "$queued"; awk -F'|' -v name="$name" '$2==name {print $1}' <<< "$history"; } |
           awk 'NF {sub(/_.*/, "", $1); if ($1 ~ /^[0-9]+$/) print $1}' | sort -u)
    count=$(awk 'NF {n++} END {print n+0}' <<< "$ids")
    if (( count != 1 )); then
        echo "Cannot identify a unique Slurm job for $name. Inspect squeue/sacct before retrying. If no job was accepted, move $round/$stage.intent aside and invoke this script again." >&2
        return 1
    fi
    record_id "$round/$stage.id" "$ids"
}
recover_id search
recover_id finish
search_id=
finish_id=
[[ ! -f "$round/search.id" ]] || search_id=$(cat "$round/search.id")
[[ ! -f "$round/finish.id" ]] || finish_id=$(cat "$round/finish.id")

if [[ "$resume" == true && ( -n "$search_id" || -n "$finish_id" ) ]]; then
    # A user-wide snapshot also handles expired Slurm job IDs. A scheduler error
    # terminates the script with the existing submission history intact.
    queued=$(squeue --me -h -o '%i')
    active=$(awk -v search="$search_id" -v finish="$finish_id" 'NF {
        sub(/_.*/, "", $1); if ($1==search || $1==finish) print $1
    }' <<< "$queued")
    if [[ -z "$active" ]]; then
        round_number=$((round_number+1))
        printf -v round '%s/attempt-%04d' "$control" "$round_number"
        mkdir -m 700 -- "$round"
        search_id=
        finish_id=
    fi
fi
if [[ -n "$finish_id" ]]; then
    echo "Recorded search $search_id and finalizer $finish_id ($round). Use --resume after failed jobs finish."
    exit 0
fi

submit_job() {
    local stage=$1 name result id
    shift
    name="md-${short_key}-${round_number}-${stage}"
    record_id "$round/$stage.intent" "$name"
    # --chdir and --output make calls independent of the submitter's current directory.
    if ! result=$(sbatch --parsable --chdir="$repo" --job-name="$name" "$@" \
                  "$repo/experiment/matched_narval.sbatch" "$repo" "$output" "$stage" "$max_num_seqs" \
                  2>"$round/$stage.sbatch-stderr"); then
        cat "$round/$stage.sbatch-stderr" >&2
        # These are explicit controller rejections. Transport failures are
        # ambiguous and keep the intent so the next call reconciles with Slurm.
        if grep -Eiq 'invalid (account|partition|qos)|violates accounting/qos policy|invalid job array specification|batch job submission failed: job dependency problem' \
                "$round/$stage.sbatch-stderr"; then
            mv -- "$round/$stage.intent" "$round/$stage.rejected"
        fi
        return 1
    fi
    if [[ -s "$round/$stage.sbatch-stderr" ]]; then cat "$round/$stage.sbatch-stderr" >&2; fi
    id=${result%%;*}
    if [[ ! "$id" =~ ^[0-9]+$ ]]; then
        echo "Unrecognized sbatch response: $result. Inspect $round/$stage.intent." >&2
        return 1
    fi
    record_id "$round/$stage.id" "$id"
    printf '%s\n' "$id"
}

# The pending check validates the requested width against both frozen protocols,
# including when an interrupted submission only needs its finalizer.
module load python/3.14.2 cuda/13.2 opencv/4.14.0
runtime=${MATCHED_RUNTIME:-"$(dirname -- "$repo")/.prompt-search-narval-gpu"}
indices=$(cd "$repo" && PYTHONDONTWRITEBYTECODE=1 "$runtime/bin/python" -B experiment/matched_search.py \
          --stage pending --output "$output" --max-num-seqs "$max_num_seqs")
if [[ "$max_num_seqs" == 8 ]]; then
    array_limit=24
    search_time=02:00:00
    finish_time=03:00:00
else
    array_limit=6
    search_time=04:00:00
    finish_time=06:00:00
fi
if [[ -z "$search_id" ]]; then
    printf '%s\n' "$indices" > "$round/indices"
    if [[ -z "$indices" ]]; then
        search_id=skip
        record_id "$round/search.id" "$search_id"
    else
        [[ "$indices" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "Invalid pending index list." >&2; exit 1; }
        if [[ "$indices" == "$(seq -s , 0 113)" ]]; then
            indices=0-113
        fi
        search_id=$(submit_job search --array="${indices}%${array_limit}" --time="$search_time" \
                    --output="$control/search-%A_%a.log" --open-mode=append)
        echo "Submitted search array $search_id."
    fi
fi
dependency=()
if [[ "$search_id" != skip ]]; then
    dependency=(--dependency="afterok:$search_id" --kill-on-invalid-dep=yes)
fi
finish_id=$(submit_job finish "${dependency[@]}" --time="$finish_time" \
            --output="$control/finish-%j.log" --open-mode=append)
echo "Submitted finalizer $finish_id. Logs and allocation IDs: $round"

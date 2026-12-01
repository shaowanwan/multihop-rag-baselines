#!/bin/bash
# Run on one Slurm GPU node: start a local vLLM server, then run the baselines.
#SBATCH --job-name=mhrag
#SBATCH --partition=L40s_students
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/mhrag_%j.log
#
# Usage: sbatch scripts/smoke_slurm.sh <data.json> <llm_path> <embedding_path> [n_smoke] [n_full]
#   1) smoke run on n_smoke questions (all methods); 2) if it passes, n_full questions:
#      all methods with HippoRAG 2 retrieval, plus single-round RAG and ITER-RETGEN with dense retrieval for reference.
# Environment: ENV_DIR (python env with hipporag==2.0.0a4), PORT (default 8000),
#   CORPUS (optional corpus json; default: paragraphs of the selected questions),
#   SAVE_DIR (HippoRAG index dir; put an existing openie_results_ner_<llm>.json there to skip OpenIE),
#   SMOKE_METHODS / FULL_METHODS (default: all three baselines), DENSE_METHODS (default: single iter_retgen); FULL_METHODS=none runs only the dense methods, DENSE=0 to skip the dense ITER-RETGEN reference run
set -euo pipefail
DATA=$1; LLM_PATH=$2; EMB_PATH=$3; N_SMOKE=${4:-5}; N_FULL=${5:-0}
ENV_DIR=${ENV_DIR:-$PWD/.venv}; PORT=${PORT:-8000}
export PATH=$ENV_DIR/bin:$PATH PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
export OPENAI_API_KEY=EMPTY            # local vLLM server, no real key
mkdir -p logs
SERVED=$(basename "$LLM_PATH")
JOB=${SLURM_JOB_ID:-local}
hostname; nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
# use the first assigned GPU that is empty and passes a real CUDA allocation (some nodes have faulty GPUs)
PICK=""
for g in ${CUDA_VISIBLE_DEVICES//,/ }; do
    used=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
    if [ "$used" -lt 500 ] && CUDA_VISIBLE_DEVICES=$g python -c "import torch; torch.zeros(1, device='cuda')" >/dev/null 2>&1; then PICK=$g; break; fi
    echo "GPU $g unusable"
done
[ -z "$PICK" ] && { echo "NO_USABLE_GPU"; exit 3; }
export CUDA_VISIBLE_DEVICES=$PICK; echo "USING_GPU $PICK"

python -m vllm.entrypoints.openai.api_server --model "$LLM_PATH" --served-model-name "$SERVED" \
    --port $PORT --gpu-memory-utilization 0.45 --max-model-len 16384 > logs/vllm_$JOB.log 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null || true' EXIT
for i in $(seq 1 120); do
    curl -s localhost:$PORT/v1/models >/dev/null 2>&1 && break
    sleep 5
done
curl -s localhost:$PORT/v1/models | head -c 300; echo

COMMON=(--llm "$SERVED" --llm-base-url http://localhost:$PORT/v1 --embedding "$EMB_PATH" --save-dir "${SAVE_DIR:-outputs/index}")
[ -n "${CORPUS:-}" ] && COMMON+=(--corpus "$CORPUS")
if [ "$N_SMOKE" -gt 0 ]; then
    python run.py --data "$DATA" --n "$N_SMOKE" --methods ${SMOKE_METHODS:-self_ask iter_retgen tog} --retrieval hipporag \
        "${COMMON[@]}" --out outputs/smoke_$JOB
    echo "=== SMOKE DONE"
fi

if [ "$N_FULL" -gt 0 ]; then
    if [ "${FULL_METHODS:-}" != "none" ]; then
        python run.py --data "$DATA" --n "$N_FULL" --methods ${FULL_METHODS:-self_ask iter_retgen tog} --retrieval hipporag \
            "${COMMON[@]}" --out outputs/full_$JOB
    fi
    if [ "${DENSE:-1}" = "1" ]; then
        python run.py --data "$DATA" --n "$N_FULL" --methods ${DENSE_METHODS:-single iter_retgen} --retrieval dense "${COMMON[@]}" --out outputs/full_$JOB
    fi
    echo "=== FULL DONE"
fi

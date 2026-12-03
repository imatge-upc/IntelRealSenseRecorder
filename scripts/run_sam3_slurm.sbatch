#!/usr/bin/env bash
#SBATCH --job-name=sam3-head-labels
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
# Optional cluster-specific selectors (uncomment as needed):
# #SBATCH --partition=gpu
# #SBATCH --constraint=vram24g

# ==============================================================================
# Slurm Array Template for SAM 3 Head Auto-Labeling (label_heads_sam3.py)
# ==============================================================================
# Before first submission on the cluster:
#   1. Request access to `facebook/sam3` on Hugging Face and download `sam3.pt`
#      on the login node (compute nodes often lack outbound internet):
#        huggingface-cli login
#        hf download facebook/sam3 sam3.pt --local-dir ./weights
#   2. Install runtime dependencies in a virtualenv or conda env (no pyrealsense2):
#        pip install ultralytics opencv-python numpy pillow torch torchvision
#      (Or for --backend meta: install https://github.com/facebookresearch/sam3)
#   3. Create the Slurm log directory and submit:
#        mkdir -p logs
#        sbatch --export=ALL,UNPACKED_DIR=recordings/d455f_unpacked,CALIB_JSON=recordings/floor_calibration.json,OUT_DIR=datasets/heads_sam3 scripts/run_sam3_slurm.sbatch
# ==============================================================================

set -euo pipefail

# --- Configurable parameters (override via sbatch --export=ALL,KEY=VALUE) ---
PROJECT_DIR="${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
UNPACKED_DIR="${UNPACKED_DIR:?Set UNPACKED_DIR to your unpacked recording folder}"
OUT_DIR="${OUT_DIR:-${PROJECT_DIR}/datasets/heads_sam3}"
CALIB_JSON="${CALIB_JSON:-}"

BACKEND="${BACKEND:-ultralytics}"
MODE="${MODE:-video}"
WEIGHTS="${WEIGHTS:-sam3.pt}"
PROMPT="${PROMPT:-human head}"
CONF="${CONF:-0.35}"
DEPTH_MODE="${DEPTH_MODE:-gray}"
CHUNK_SIZE="${CHUNK_SIZE:-200}"
CHUNK_OVERLAP="${CHUNK_OVERLAP:-8}"
STRIDE="${STRIDE:-1}"
QA_EVERY="${QA_EVERY:-30}"
PORTRAIT="${PORTRAIT:-1}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

# Optional environment activation
VENV_PATH="${VENV_PATH:-}"
CONDA_ENV="${CONDA_ENV:-}"

cd "${PROJECT_DIR}"
mkdir -p logs "${OUT_DIR}"

if [[ -n "${VENV_PATH}" ]]; then
    # shellcheck disable=SC1090
    source "${VENV_PATH}/bin/activate"
elif [[ -n "${CONDA_ENV}" ]]; then
    eval "$(conda shell.bash hook)"
    conda activate "${CONDA_ENV}"
fi

# Prevent OpenBLAS / OpenMP thread oversubscription inside Slurm tasks
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

echo "============================================================"
echo "Job ID      : ${SLURM_JOB_ID:-local} (array task ${SLURM_ARRAY_TASK_ID:-0}/${SLURM_ARRAY_TASK_COUNT:-1})"
echo "Node        : $(hostname)"
echo "GPU         : $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "Python      : $(which python)"
echo "Input dir   : ${UNPACKED_DIR}"
echo "Output dir  : ${OUT_DIR}"
echo "Calibration : ${CALIB_JSON:-<none>}"
echo "Scratch dir : ${SLURM_TMPDIR:-/tmp}"
echo "============================================================"

CMD=(
    python "${PROJECT_DIR}/label_heads_sam3.py"
    "${UNPACKED_DIR}"
    --output-dir "${OUT_DIR}"
    --backend "${BACKEND}"
    --mode "${MODE}"
    --weights "${WEIGHTS}"
    --prompt "${PROMPT}"
    --conf "${CONF}"
    --depth-mode "${DEPTH_MODE}"
    --chunk-size "${CHUNK_SIZE}"
    --chunk-overlap "${CHUNK_OVERLAP}"
    --stride "${STRIDE}"
    --qa-every "${QA_EVERY}"
    --scratch-dir "${SLURM_TMPDIR:-/tmp}"
    --slurm-array
)

if [[ -n "${CALIB_JSON}" ]]; then
    CMD+=(--calibration "${CALIB_JSON}")
fi

if [[ "${PORTRAIT}" == "1" ]]; then
    CMD+=(--portrait)
fi

if [[ -n "${EXTRA_ARGS}" ]]; then
    # shellcheck disable=SC2206
    EXTRA_ARR=(${EXTRA_ARGS})
    CMD+=("${EXTRA_ARR[@]}")
fi

echo "Running: ${CMD[*]}"
"${CMD[@]}"

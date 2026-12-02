#!/bin/bash
# Launch a training run with nohup; any extra args are passed through to train.py.
# Usage: bash start_training.sh [hydra overrides...]
#   e.g. bash start_training.sh training.project=DirectCrowd_SDD dataset.datasets=[stanford] ...
#   Multirun (-m) is supported; each sweep gets its own results/<project>/run-<ts>/.

# Prerequisite: activate the DirectCrowd Conda environment before running this script.
#   conda activate directcrowd
# See requirements.txt for dependency installation instructions.

# Move to the project directory
cd "$(cd "$(dirname "$0")" && pwd)"

# Run wandb in offline mode (avoids API key issues)
export WANDB_MODE=offline

EXTRA_ARGS=("$@")

# Detect Hydra multirun and pick up a training.project= override if present
MULTIRUN=0
PROJECT_NAME=""
for arg in "$@"; do
    case "$arg" in
        -m|--multirun) MULTIRUN=1 ;;
        training.project=*) PROJECT_NAME="${arg#training.project=}" ;;
    esac
done

# Fall back to the project defined in config.yaml
if [ -z "$PROJECT_NAME" ]; then
    PROJECT_NAME=$(python - <<'PY'
from omegaconf import OmegaConf
cfg = OmegaConf.load("configs/config.yaml")
print(cfg.training.project)
PY
)
fi

BASE_OUTPUT_DIR=$(python - <<'PY'
from omegaconf import OmegaConf
cfg = OmegaConf.load("configs/config.yaml")
print(cfg.logger.output_dir if cfg.logger.output_dir is not None else "results")
PY
)

if [ "$MULTIRUN" -eq 1 ]; then
    # Multirun: let train.py create a run-<ts> dir per sweep; capture combined stdout
    RUN_DIR="${BASE_OUTPUT_DIR}/${PROJECT_NAME}"
    mkdir -p "${RUN_DIR}"
    LOG_FILE="${RUN_DIR}/multirun-$(date +%s).log"
else
    # Single run: pin one run dir so train.py writes config/log/checkpoint together
    RUN_NAME="run-$(date +%s)"
    RUN_DIR="${BASE_OUTPUT_DIR}/${PROJECT_NAME}/${RUN_NAME}"
    mkdir -p "${RUN_DIR}"
    export DIRECTCROWD_RUN_NAME="${RUN_NAME}"
    export DIRECTCROWD_OUTPUT_DIR="${RUN_DIR}"
    cp configs/config.yaml "${RUN_DIR}/config.yaml"
    LOG_FILE="${RUN_DIR}/train.log"
fi

# Run training in the background
nohup python train.py "${EXTRA_ARGS[@]}" > "${LOG_FILE}" 2>&1 &

PID=$!
echo "Training started in background, PID: $PID"
echo "Run directory: ${RUN_DIR}"
echo "Log file: ${LOG_FILE}"
echo "Commands:"
echo "  view log:  tail -f ${LOG_FILE}"
echo "  view proc: ps aux | grep 'python train.py' | grep -v grep"
echo "  stop:      kill $PID"
echo ""

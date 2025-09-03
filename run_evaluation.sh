#!/usr/bin/env bash
set -euo pipefail

# --- CONFIG ---
ENV_NAME="human_action_recognition"
PYTHON_VERSION="3.10"
RESULTS_DIR="/content/drive/MyDrive/FALL_2025_CVS"  # NEED TO CHANGE BASED ON LOCATION WHERE IT DOWNLOADED
EVAL_SCRIPT="${RESULTS_DIR}/evaluate.py"   # IN THIS FILE NEED TO CHANGE THE LOCATION OF THE SAVED WEIGHT WHEREVER THE CODE IS RUNNING I USED COLAB SO THE LCOATION WAS MENTIONED LIKE THAT ONLY
REQ_FILE="${RESULTS_DIR}/requirements.txt" 

echo ">>> Starting evaluation script"
echo "Environment name: ${ENV_NAME}"
echo "Eval script path: ${EVAL_SCRIPT}"

# --- CONDA SETUP ---
if ! command -v conda &>/dev/null; then
  echo "ERROR: conda not found. Please install Anaconda/Miniconda or load it on your cluster."
  exit 1
fi
# enable 'conda activate'
source "$(conda info --base)/etc/profile.d/conda.sh"

# --- CREATE / ACTIVATE ENV ---
if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "Conda env '${ENV_NAME}' already exists."
else
  echo "Creating conda env '${ENV_NAME}' (python=${PYTHON_VERSION})..."
  conda create -y -n "${ENV_NAME}" "python=${PYTHON_VERSION}"
fi
conda activate "${ENV_NAME}"

# --- INSTALL TORCH STACK (GPU build) ---  FFOR MY RUN I USED GOOGLE COLAB
echo "Installing PyTorch + CUDA build..."
conda install -y -c pytorch -c nvidia pytorch=2.3 torchvision=0.18 torchaudio=2.3 pytorch-cuda=12.1

# --- INSTALL REQUIREMENTS.TXT FILE LIB ---
if [ ! -f "${REQ_FILE}" ]; then
  echo "ERROR: requirements.txt not found at ${REQ_FILE}"
  exit 1
fi
pip install --upgrade pip
pip install -r "${REQ_FILE}"

# --- GPU CHECK ---
python - << 'PY'
import torch, torchvision
print("CUDA available:", torch.cuda.is_available())
print("Torch:", torch.__version__, "| TorchVision:", torchvision.__version__)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY

# --- RUN EVALUATION ---
if [ ! -f "${EVAL_SCRIPT}" ]; then
  echo "ERROR: evaluate.py not found at ${EVAL_SCRIPT}"
  exit 1
fi

echo ">>> Running evaluation.py ..."
python "${EVAL_SCRIPT}"

echo "Evaluation finished. Results saved in ${RESULTS_DIR}"

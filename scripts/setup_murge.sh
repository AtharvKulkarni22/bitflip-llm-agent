#!/usr/bin/env bash
# One-time environment setup on a MURGe-lab nlp server.
#
# The thing that bites people here: your home directory is small AFS. A conda
# env plus a 19 GB model will fill it instantly. Everything below therefore
# lives on /nas-ssd2/$USER, and only tiny config stays in ~.
#
#   bash scripts/setup_murge.sh
#
# Re-running is safe.

set -euo pipefail

USER_NAME="${USER:-$(whoami)}"
BASE="${FLIPGUARD_BASE:-/nas-ssd2/${USER_NAME}}"
ENV_DIR="${BASE}/envs/flipguard"
HF_DIR="${BASE}/hf_cache"
MINICONDA="${BASE}/miniconda3"

echo "=============================================="
echo " user          ${USER_NAME}"
echo " base          ${BASE}"
echo " python env    ${ENV_DIR}"
echo " HF cache      ${HF_DIR}"
echo "=============================================="

# ---- 0. the SSD must exist and be writable -------------------------------
if [ ! -d "/nas-ssd2" ]; then
  echo "FATAL: /nas-ssd2 not found. Try /nas-ssd, or check you are on an nlp server."
  exit 1
fi
mkdir -p "${BASE}" "${HF_DIR}" "${BASE}/envs"
if ! touch "${BASE}/.writetest" 2>/dev/null; then
  echo "FATAL: cannot write to ${BASE}. Ask in Slack / your cluster administrator for space."
  exit 1
fi
rm -f "${BASE}/.writetest"

# ---- 1. miniconda on the SSD (NOT in home) -------------------------------
if [ ! -x "${MINICONDA}/bin/conda" ]; then
  echo "[1/4] installing miniconda to ${MINICONDA}"
  curl -fsSL https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh \
       -o "${BASE}/miniconda.sh"
  bash "${BASE}/miniconda.sh" -b -p "${MINICONDA}"
  rm -f "${BASE}/miniconda.sh"
else
  echo "[1/4] miniconda already at ${MINICONDA}"
fi
# shellcheck disable=SC1091
source "${MINICONDA}/etc/profile.d/conda.sh"

# ---- 2. the project env --------------------------------------------------
if [ ! -d "${ENV_DIR}" ]; then
  echo "[2/4] creating python 3.11 env"
  conda create -y -p "${ENV_DIR}" python=3.11
else
  echo "[2/4] env already exists"
fi
conda activate "${ENV_DIR}"

# ---- 3. dependencies -----------------------------------------------------
echo "[3/4] installing dependencies (this downloads a few GB of CUDA wheels)"
pip install --upgrade pip

# Torch from PyPI, not from a pinned cuXXX index. The default wheel now bundles
# its own CUDA runtime (torch 2.15 ships CUDA 13.2), which matches the lab's
# driver 580 / CUDA 13.0. Pinning an index URL like .../whl/cu124 ages badly:
# PyTorch retires old CUDA lines, so the pin either 404s or silently installs a
# stale build. NVIDIA drivers are backward compatible, so the current wheel is
# the right default on any of these nodes.
pip install torch

pip install "transformers>=5.2.0" accelerate agentdojo

# Optional but strongly recommended on Qwen3.5. Its 24 gated-DeltaNet layers
# fall back to a reference PyTorch implementation without these, which is
# correct but much slower, and this sweep is already long. They compile CUDA
# kernels, so they can fail; the code runs fine without them.
echo "    optional DeltaNet kernels (safe to fail)..."
pip install flash-linear-attention || echo "    flash-linear-attention failed, continuing (slower)"
pip install causal-conv1d || echo "    causal-conv1d failed, continuing (slower)"

# ---- 4. point Hugging Face at the SSD ------------------------------------
echo "[4/4] writing ${BASE}/flipguard_env.sh"
cat > "${BASE}/flipguard_env.sh" <<EOF
# source this before every run
source ${MINICONDA}/etc/profile.d/conda.sh
conda activate ${ENV_DIR}

# Qwen3.5-9B is ~19 GB. Home is small AFS, so the cache MUST live here.
export HF_HOME=${HF_DIR}
export HF_HUB_ENABLE_HF_TRANSFER=1
export TOKENIZERS_PARALLELISM=false

# Leave the sweep reproducible and quiet.
export PYTHONUNBUFFERED=1
EOF

echo
echo "Done. Before each run:"
echo "    source ${BASE}/flipguard_env.sh"
echo
echo "Then pre-download the model once (so the sweep does not race on it):"
echo "    source ${BASE}/flipguard_env.sh"
echo "    hf download Qwen/Qwen3.5-9B"
echo
echo "Check it landed on the SSD and not in your home directory:"
echo "    du -sh ${HF_DIR}"

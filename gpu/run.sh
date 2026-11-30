#!/usr/bin/env bash
# Score every question with Qwen3.5-4B and MedGemma-4B on one NVIDIA GPU (bf16), then pack the results.
#
#   bash gpu/run.sh            # directly on a GPU machine
#   sbatch gpu/run.sh          # on a SLURM cluster (edit the #SBATCH lines if your cluster needs a partition)
#
# Takes roughly 15-30 minutes on an H100, most of it downloading the two models (~17 GB).
#SBATCH --job-name=medrouter
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=medrouter_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"

echo "== GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || { echo "No NVIDIA GPU visible here."; exit 1; }
test -f data/questions.parquet || { echo "data/questions.parquet is missing: unpack the whole archive."; exit 1; }

echo "== Python environment (.venv-gpu, first run only takes a few minutes)"
PY=${PYTHON:-python3}
[ -d .venv-gpu ] || "$PY" -m venv .venv-gpu
source .venv-gpu/bin/activate
pip install -q --upgrade pip
pip install -q -r gpu/requirements-gpu.txt
python3 -c "import torch, transformers; assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'; \
print('torch', torch.__version__, '| transformers', transformers.__version__, '|', torch.cuda.get_device_name(0))"

status=0
echo "== Qwen3.5-4B"
python3 scripts/03_score.py --model qwen3.5-4b --backend hf ${QWEN_PATH:+--path "$QWEN_PATH"} || status=1

echo "== MedGemma-4B"
if python3 -c "from huggingface_hub import model_info; model_info('google/medgemma-4b-it')" 2>/dev/null || [ -n "${MEDGEMMA_PATH:-}" ]; then
  python3 scripts/03_score.py --model medgemma-4b --backend hf ${MEDGEMMA_PATH:+--path "$MEDGEMMA_PATH"} || status=1
else
  echo "MedGemma is gated and this account cannot see it. Fix, then run this script again (Qwen will be skipped,"
  echo "it is cached):  1) open https://huggingface.co/google/medgemma-4b-it and accept the terms"
  echo "                2) huggingface-cli login   (paste a read token from https://huggingface.co/settings/tokens)"
  status=1
fi

echo "== Packing results"
tar czf medrouter_gpu_results.tar.gz data/scores/*.parquet data/scores/*.json 2>/dev/null || true
ls -la data/scores/
echo
echo "Send this file back: $(pwd)/medrouter_gpu_results.tar.gz"
exit $status

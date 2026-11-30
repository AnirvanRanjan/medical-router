#!/usr/bin/env bash
# Robustness runs for the paper, on the 6,056 cal + test questions, for both models:
#   original order, reversed option order, and options without the question.
#
#   bash gpu/robustness.sh                       # H100 / A100: bf16, one GPU (~30-45 min)
#   DTYPE=float32 DEVICE=auto bash gpu/robustness.sh   # Kaggle "GPU T4 x2": float32 split over both cards (~4-6 h)
#
# T4s have no fast bf16 and Gemma 3 is unstable in float16, hence float32 split over the two cards.
# Resumable: answers are cached in data/cache/; if the session stops, run the same command again.
#SBATCH --job-name=medrouter-robust
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=medrouter_robust_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
DTYPE=${DTYPE:-bfloat16}
DEVICE=${DEVICE:-cuda}

nvidia-smi --query-gpu=name,memory.total --format=csv || { echo "No NVIDIA GPU visible here."; exit 1; }
test -f data/questions.parquet || { echo "data/questions.parquet is missing: unpack the whole archive."; exit 1; }
if [ -z "${NO_VENV:-}" ]; then
  [ -d .venv-gpu ] || python3 -m venv .venv-gpu
  source .venv-gpu/bin/activate
fi
pip install -q -r gpu/requirements-gpu.txt
python3 -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'; print(torch.cuda.device_count(), 'GPU(s)')"

status=0
for model in qwen3.5-4b medgemma-4b; do
  for variant in original reversed no_question; do
    echo "== $model, $variant ($DTYPE, $DEVICE)"
    python3 scripts/03_score.py --model "$model" --backend hf --dtype "$DTYPE" --device "$DEVICE" \
      --variant "$variant" --eval-only || status=1
  done
done

tar czf medrouter_robustness_results.tar.gz data/scores/*_"$DTYPE"_*.parquet data/scores/*_"$DTYPE"_*.json 2>/dev/null || true
ls -la data/scores/
echo "Send this file back: $(pwd)/medrouter_robustness_results.tar.gz"
exit $status

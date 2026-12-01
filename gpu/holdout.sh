#!/usr/bin/env bash
# The final, held-out test: score the 5,000 unused MedQA / MedMCQA train questions once with both models.
# Everything else (routers, thresholds, three starts) is frozen before these scores are read.
#
#   bash gpu/holdout.sh                                  # H100 / A100: bf16, like the main run (~10 min)
#   DTYPE=float32 DEVICE=auto bash gpu/holdout.sh        # Kaggle "GPU T4 x2" (~1.5-2 h)
#SBATCH --job-name=medrouter-holdout
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=medrouter_holdout_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
DTYPE=${DTYPE:-bfloat16}
DEVICE=${DEVICE:-cuda}
nvidia-smi --query-gpu=name,memory.total --format=csv || { echo "No NVIDIA GPU visible here."; exit 1; }
test -f data/questions_holdout.parquet || { echo "data/questions_holdout.parquet is missing: rebuild with scripts/02_build_table.py and re-pack."; exit 1; }
if [ -z "${NO_VENV:-}" ]; then
  [ -d .venv-gpu ] || python3 -m venv .venv-gpu
  source .venv-gpu/bin/activate
fi
pip install -q -r gpu/requirements-gpu.txt
status=0
for model in qwen3.5-4b medgemma-4b; do
  echo "== $model, held-out questions ($DTYPE, $DEVICE)"
  python3 scripts/03_score.py --model "$model" --backend hf --dtype "$DTYPE" --device "$DEVICE" \
    --table data/questions_holdout.parquet --suffix "_${DTYPE}_holdout" || status=1
done
tar czf medrouter_holdout_results.tar.gz data/scores/*_holdout.parquet data/scores/*_holdout.json 2>/dev/null || true
ls -la data/scores/
echo "Send this file back: $(pwd)/medrouter_holdout_results.tar.gz"
exit $status

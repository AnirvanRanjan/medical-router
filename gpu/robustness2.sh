#!/usr/bin/env bash
# Second robustness run, for both models:
#   1. cal + test questions with the options shifted by one place  (a second reordering for the order check)
#   2. cal + test questions with a differently worded prompt        (prompt sensitivity)
#   3. the 5,000 held-out questions with the options reversed       (the order check on fresh questions)
#
#   bash gpu/robustness2.sh                                  # H100 / A100: bf16 (~20 min)
#   DTYPE=float32 DEVICE=auto bash gpu/robustness2.sh        # Kaggle "GPU T4 x2" (~4-5 h)
#   MODELS=medgemma-4b VARIANTS=prompt2 HOLDOUT=0 DTYPE=float32 DEVICE=auto bash gpu/robustness2.sh
#                                                            # only MedGemma's second prompt (~1 h on Kaggle)
# Use the SAME precision as the first robustness and held-out runs (float32 on Kaggle).
#SBATCH --job-name=medrouter-robust2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=medrouter_robust2_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
DTYPE=${DTYPE:-bfloat16}
DEVICE=${DEVICE:-cuda}
nvidia-smi --query-gpu=name,memory.total --format=csv || { echo "No NVIDIA GPU visible here."; exit 1; }
for f in data/questions.parquet data/questions_holdout.parquet; do
  test -f "$f" || { echo "$f is missing: run scripts/02_build_table.py and gpu/pack.sh again."; exit 1; }
done
if [ -z "${NO_VENV:-}" ]; then
  [ -d .venv-gpu ] || python3 -m venv .venv-gpu
  source .venv-gpu/bin/activate
fi
pip install -q -r gpu/requirements-gpu.txt
status=0
MODELS=${MODELS:-"qwen3.5-4b medgemma-4b"}
VARIANTS=${VARIANTS:-"cyclic prompt2"}
HOLDOUT=${HOLDOUT:-1}
for model in $MODELS; do
  for variant in $VARIANTS; do
    echo "== $model, $variant ($DTYPE, $DEVICE)"
    python3 scripts/03_score.py --model "$model" --backend hf --dtype "$DTYPE" --device "$DEVICE" \
      --variant "$variant" --eval-only || status=1
  done
  [ "$HOLDOUT" = 1 ] || continue
  echo "== $model, held-out questions, options reversed ($DTYPE, $DEVICE)"
  python3 scripts/03_score.py --model "$model" --backend hf --dtype "$DTYPE" --device "$DEVICE" \
    --variant reversed --table data/questions_holdout.parquet --suffix _holdout || status=1
done
tar czf medrouter_robustness2_results.tar.gz data/scores/*_"$DTYPE"_cyclic.* data/scores/*_"$DTYPE"_prompt2.* \
  data/scores/*_"$DTYPE"_reversed_holdout.* 2>/dev/null || true
ls -la data/scores/
echo "Send this file back: $(pwd)/medrouter_robustness2_results.tar.gz"
exit $status

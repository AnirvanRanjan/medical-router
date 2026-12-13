#!/usr/bin/env bash
# Thinking mode for Qwen3.5-4B on one H100: reasoning first (vLLM), then the answer read exactly as before.
#
#   bash gpu/thinking.sh             # directly on the GPU machine
#   sbatch gpu/thinking.sh           # SLURM
#   STAGES="1 2" bash gpu/thinking.sh    # only some stages
#
# Stages (each resumable: stop and run again, finished questions are kept):
#   1  main table, all splits, original order     (~11k questions; the routers train on the train split)
#   2  held-out table, original order              (5,000)
#   3  cal + test, options reversed                (for the order gate)
#   4  held-out table, options reversed
# Roughly 2-4 hours on one H100 with vLLM (reasoning budget 4,096 tokens per question).
# Only Qwen is used (MedGemma has no thinking mode), so no Hugging Face token is needed.
#SBATCH --job-name=medrouter-think
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=medrouter_think_%j.log
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
STAGES=${STAGES:-"1 2 3 4"}
MAXTOK=${MAXTOK:-4096}

nvidia-smi --query-gpu=name,memory.total --format=csv || { echo "No NVIDIA GPU visible here."; exit 1; }
test -f data/questions.parquet || { echo "data/questions.parquet is missing: unpack the whole archive."; exit 1; }

if [ -z "${NO_VENV:-}" ]; then
  [ -d .venv-think ] || ${PYTHON:-python3} -m venv .venv-think
  source .venv-think/bin/activate
  pip install -q --upgrade pip
  pip install -q -U vllm || echo "vLLM did not install: falling back to plain transformers (much slower)"
  pip install -q -r gpu/requirements-gpu.txt
fi
python3 -c "import torch; assert torch.cuda.is_available(), 'PyTorch cannot see the GPU'; print('torch', torch.__version__, torch.cuda.get_device_name(0))" || exit 1
ENGINE=vllm
python3 -c "import vllm; print('vllm', vllm.__version__)" || ENGINE=hf

status=0
stage () {                       # stage <n> <description> <args...>
  local n=$1 desc=$2; shift 2
  case " $STAGES " in *" $n "*) ;; *) return ;; esac
  echo "== stage $n: $desc"
  if ! python3 scripts/13_thinking.py generate --engine "$ENGINE" --max-tokens "$MAXTOK" "$@"; then
    if [ "$ENGINE" = vllm ]; then
      echo "vLLM failed for this model: retrying stage $n with plain transformers (slower)"
      python3 scripts/13_thinking.py generate --engine hf --batch 48 --max-tokens "$MAXTOK" "$@" || { status=1; return; }
    else
      status=1; return
    fi
  fi
  python3 scripts/13_thinking.py score --max-tokens "$MAXTOK" "$@" || status=1
}
stage 1 "main table, original order" --table data/questions.parquet
if [ -f data/questions_holdout.parquet ]; then
  stage 2 "held-out, original order" --table data/questions_holdout.parquet --suffix _holdout
fi
stage 3 "cal + test, options reversed" --table data/questions.parquet --eval-only --variant reversed
if [ -f data/questions_holdout.parquet ]; then
  stage 4 "held-out, options reversed" --table data/questions_holdout.parquet --suffix _holdout --variant reversed
fi

tar czf medrouter_thinking_results.tar.gz data/scores/*_thinking* 2>/dev/null || true
ls -la data/scores/ | grep thinking
echo
echo "Send this file back: $(pwd)/medrouter_thinking_results.tar.gz"
exit $status

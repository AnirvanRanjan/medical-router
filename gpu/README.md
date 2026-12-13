# Running the scoring on an NVIDIA GPU (H100)

The Mac runs 4-bit MLX builds at 2–9 s per question (~22 h for both models). On an H100 the same
~11k questions take minutes per model with the original bf16 weights.

**On the Mac** (after `python3 scripts/02_build_table.py`):
```bash
bash gpu/pack.sh                 # -> medical-router-gpu.tar.gz (code + data/questions.parquet, ~5 MB)
```

**On the GPU machine** — one command:
```bash
tar xzf medical-router-gpu.tar.gz && cd medical-router && bash gpu/run.sh
```
(or `sbatch gpu/run.sh` on SLURM). Needs Linux, Python ≥ 3.10, an NVIDIA GPU with ≥ 16 GB, and
internet to pypi.org and huggingface.co. MedGemma is gated: the account must have accepted the terms
at https://huggingface.co/google/medgemma-4b-it and be logged in (`huggingface-cli login`); the script
says so and still scores Qwen if not. No internet on compute nodes? Download the models on the login
node (`huggingface-cli download Qwen/Qwen3.5-4B --local-dir models/qwen`) and run
`QWEN_PATH=models/qwen MEDGEMMA_PATH=models/medgemma bash gpu/run.sh`.

**Back on the Mac**: unpack `medrouter_gpu_results.tar.gz` in the project folder, then
`python3 scripts/04_analyse.py`.

Precision: these scores come from the bf16 models; the Mac runs 4-bit builds of the same models.
Say which you report. The Mac pilot (180 questions, `data/scores/*_pilot.parquet`) gives a direct
4-bit vs bf16 comparison on the same questions.

## Thinking mode (Qwen3.5-4B, one H100)

Qwen reasons first (vLLM, up to 4,096 tokens per question), then its answer is read as in the main runs.
Main table (all splits), held-out table, and both again with the options reversed; about 2–4 hours.
Public model, so no Hugging Face token is needed.

```bash
tar xzf medical-router-gpu.tar.gz && cd medical-router && bash gpu/thinking.sh
```

Resumable: if it stops, run the same command again. Send back `medrouter_thinking_results.tar.gz`.

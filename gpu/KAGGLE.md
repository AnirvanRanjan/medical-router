# Robustness runs on Kaggle (free "GPU T4 x2")

Scores the 6,056 cal + test questions with both models three ways (original order, reversed options,
options without the question). Float32 split over the two T4s; about 4–6 hours, within one session.

**Once:**
1. On huggingface.co, accept the terms at https://huggingface.co/google/medgemma-4b-it and make a
   read token (Settings → Access Tokens).
2. On kaggle.com, verify your phone number (needed for GPUs and Internet).

**On the Mac** (after pulling the latest code):
```bash
bash gpu/pack.sh
```
This makes `medical-router-gpu.tar.gz` (code + question table).

**On Kaggle:**
1. Datasets → New Dataset → upload `medical-router-gpu.tar.gz`, keep it **Private**, create.
2. Code → New Notebook → File → Import Notebook → upload `gpu/kaggle_robustness.ipynb`.
3. Right panel: Add Input → your dataset. Session options: **Accelerator: GPU T4 x2**, **Internet: on**.
4. Add-ons → Secrets → add `HF_TOKEN` with your Hugging Face token, and tick it for this notebook.
5. Run cells 1 and 2 interactively to check that the files and MedGemma access are fine, then
   **Save Version → Save & Run All (Commit)**. You can close the browser; it keeps running.
6. When it finishes, open the version → Output → download `medrouter_robustness_results.tar.gz`.

**Back on the Mac:**
```bash
tar xzf ~/Downloads/medrouter_robustness_results.tar.gz && python3 scripts/07_variants.py
```
This writes `notes/variants.md`.

If the run stops early (12-hour limit, or the weekly 30-hour GPU quota), commit again: finished
questions are not cached across Kaggle versions, so it restarts that model, but each model/variant
writes its file as soon as it is done.

---

# Final held-out test on Kaggle

5,000 unused MedQA / MedMCQA questions, scored once with both models (about 1.5–2 hours on T4 x2).

**On the Mac:**
```bash
python3 scripts/02_build_table.py
```
It must print `fingerprint d760893a94ce` for `data/questions_holdout.parquet`; if not, stop and check.
Then `bash gpu/pack.sh` (the archive now includes the held-out table).

**On Kaggle:** upload the new `medical-router-gpu.tar.gz` as a new version of your private dataset,
import `gpu/kaggle_holdout.ipynb`, same settings as before (GPU T4 x2, Internet on, `HF_TOKEN` secret),
Save & Run All. Download `medrouter_holdout_results.tar.gz` from Output.

**Back on the Mac:**
```bash
tar xzf ~/Downloads/medrouter_holdout_results.tar.gz && python3 scripts/10_holdout.py
```
This writes `notes/holdout.md`. Read it once; don't change any method afterwards.

---

# Second robustness run on Kaggle

Shifted options and a second prompt on the cal + test questions, and the reversed order on the held-out
questions, for both models (about 4–5 hours on T4 x2, float32 like the earlier runs).

**On the Mac:** pull, then `python3 scripts/02_build_table.py` (fingerprint `d760893a94ce`) and
`bash gpu/pack.sh`.

**On Kaggle:** new version of the private dataset with the new `medical-router-gpu.tar.gz`; import
`gpu/kaggle_robustness2.ipynb`; GPU T4 x2, Internet on, `HF_TOKEN` secret; Save & Run All. Download
`medrouter_robustness2_results.tar.gz` from Output.

**Back on the Mac:**
```bash
tar xzf ~/Downloads/medrouter_robustness2_results.tar.gz && python3 scripts/07_variants.py && python3 scripts/12_order_gate.py
```

# MedGemma, second prompt only (Kaggle)

The first prompt2 run was unusable (letter mass 0). The prompt is fixed; Qwen's second prompt was
scored on CPU (bf16). MedGemma's runs here (about 1–1.5 hours on T4 x2, float32).

**On the Mac:** `git pull`, then `bash gpu/pack.sh` (the upload must contain the fixed prompt).

**On Kaggle:** new version of the private dataset with the new `medical-router-gpu.tar.gz`; import
`gpu/kaggle_prompt2_medgemma.ipynb`; GPU T4 x2, Internet on, `HF_TOKEN` secret; Save & Run All.
Download `medrouter_robustness2_results.tar.gz` from Output.

**Back on the Mac:**
```bash
tar xzf ~/Downloads/medrouter_robustness2_results.tar.gz && python3 scripts/07_variants.py && python3 scripts/12_order_gate.py
```

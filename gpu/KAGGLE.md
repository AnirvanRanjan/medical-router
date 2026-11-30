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

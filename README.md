# Which medical questions are too risky for a small model?

A risk-first evaluation of a cost-aware router on **MedQA**, **MedMCQA** and **PubMedQA**. Two 4-bit
models run on a MacBook — **Qwen3.5-4B** (general) and **MedGemma-4B** (medical) — and a router decides
which questions they may answer and which must be escalated.

The question is not "how much does it save?" but:

1. **Can we certify in advance** that the questions answered locally are wrong at most α of the time?
2. **Does one overall guarantee hide specialties where it fails** (e.g. pharmacology, management)?
3. **Which errors can no confidence-based router catch**, because the model is confidently wrong?
4. **Does a medical model fail more safely**, and does a second model's disagreement catch what
   confidence misses?

It extends my B.Tech major project, a certified cost-aware router between a laptop model and GPT-4
([AnirvanRanjan/cost-aware-router](https://github.com/AnirvanRanjan/cost-aware-router)), from "keep ≥95%
of the frontier's quality" to "bound the error rate on what the small model answers".
Method and validity notes: [`DESIGN.md`](DESIGN.md).

> **Status:** pipeline built and tested on synthetic data; model runs pending. Research code, not a
> clinical tool.

---

## How it works

```
question ──► small model on the Mac: one forward pass → P(A), P(B), P(C), P(D)
                    │
                    ▼
            risk score (confidence, or a learned P(wrong), optionally + a second model)
                    │
         score ≤ τ* ─┴─ score > τ*
              │             │
      answer locally    escalate (larger model / clinician)
```

τ\* is chosen on a calibration split with a finite-sample bound (seed-free Waudby-Smith–Ramdas,
Learn-then-Test) so that **P(wrong | answered locally) ≤ α with 95% confidence**, then checked once
on a held-out test split, overall and per specialty.

## Data

| Dataset | Evaluated on | Groups | Licence |
|---|---|---|---|
| MedQA (USMLE, 4 options) | test, 1,273 | USMLE step | CC BY 4.0 |
| MedMCQA | validation, 4,183 | 21 subjects | Apache-2.0 |
| PubMedQA (expert-labelled) | 600 of 1,000 | — | MIT |

Plus a router-training sample (1,500 MedQA-train, 3,000 MedMCQA-train de-duplicated against
validation, 400 PubMedQA). Every question is also tagged by what it asks (diagnosis, management,
pharmacology, mechanism) and flagged for negated stems ("all EXCEPT"), doses / lab values and MedMCQA
multi-statement questions. Data are downloaded by the scripts and never committed.

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip3 install -r requirements.txt

python3 scripts/01_download.py          # data/raw/  (MedQA, MedMCQA, PubMedQA)
python3 scripts/02_build_table.py       # data/questions.parquet: ~11k questions, splits, tags

# MedGemma is gated: accept the Health AI Developer Foundations terms on
# https://huggingface.co/mlx-community/medgemma-4b-it-4bit, then `huggingface-cli login`.

python3 scripts/03_score.py --model qwen3.5-4b --limit 20     # pilot: 20 per dataset/split, check the printout
python3 scripts/03_score.py --model medgemma-4b --limit 20
python3 scripts/03_score.py --model qwen3.5-4b                # full run, 1–4 s per question on an M1 (longest for PubMedQA); resumable
python3 scripts/03_score.py --model medgemma-4b

python3 scripts/04_analyse.py           # notes/risk_report.md, notes/results.json, notes/figs/
python3 scripts/05_precision.py         # notes/precision.md: 4-bit pilot vs bf16 GPU on the same 180 questions
```

**Faster: an NVIDIA GPU.** `bash gpu/pack.sh` makes one file with the code and the question table;
on the GPU machine `tar xzf medical-router-gpu.tar.gz && cd medical-router && bash gpu/run.sh` scores
both models in bf16 in minutes and packs the results to bring back (`gpu/README.md`).

No Mac? Everything except step 3 runs anywhere, and the whole pipeline can be checked with fake
models:

```bash
python3 scripts/make_synthetic.py
python3 scripts/02_build_table.py --raw data/raw_synth --out data/questions_synth.parquet
python3 scripts/03_score.py --model fake  --table data/questions_synth.parquet --out-dir data/scores_synth
python3 scripts/03_score.py --model fake2 --table data/questions_synth.parquet --out-dir data/scores_synth
python3 scripts/04_analyse.py --table data/questions_synth.parquet --scores data/scores_synth --out notes/synthetic
pytest -q
```

## Layout

| Path | What |
|---|---|
| `medrouter/data.py` | loaders for the three datasets, task tags and flags, splits |
| `medrouter/prompts.py` | the single prompt every model sees |
| `medrouter/scoring.py` | MLX option scoring (mlx-lm, falling back to mlx-vlm for MedGemma), SQLite cache |
| `medrouter/signals.py` | confidence signals, second-opinion features, calibration error |
| `medrouter/router.py` | risk scores: confidence, learned, learned + second model |
| `medrouter/risk.py` | selective-risk certificate (seed-free WSR + Learn-then-Test), per-group version |
| `medrouter/analysis.py` | the report |
| `tests/` | loaders, tagging, the certificate's validity in simulation, end-to-end on synthetic data |

## Limitations

The guarantee covers questions drawn like the calibration set: exam-style multiple choice, not real
patients or free text. "Wrong" means "disagrees with the exam key". Benchmark questions may be in the
models' training data. This is a research evaluation and must not be used for clinical decisions.

## Licence

Code MIT. Datasets keep their own licences (above); MedGemma is under Google's Health AI Developer
Foundations terms.

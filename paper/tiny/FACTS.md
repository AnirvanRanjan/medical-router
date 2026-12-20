# Fact sheet for the tiny paper

Numbers only, checked against `notes/risk_report.md`, `notes/results.json`, `notes/precision.md` and
`paper/make_figures.py`, `notes/robustness.md`, `notes/variants.md`. Write the sentences yourself; take the numbers from here.

## Data
- MedQA test 1,273 · MedMCQA validation 4,183 · PubMedQA evaluated 600 → 6,056 evaluated
- Calibration 3,028 · test 3,028 (stratified by dataset and subject)
- Router training: 4,900 (MedQA train 1,500 · MedMCQA train 3,000 · PubMedQA 400)
- Total 10,956 questions scored per model
- Models: Qwen3.5-4B, MedGemma-4B-it; bf16; chat template, thinking off; one forward pass, letter probabilities

## Accuracy and calibration (cal + test)
| | MedQA | MedMCQA | PubMedQA | All | ECE | errors with conf ≥ 0.9 |
|---|---|---|---|---|---|---|
| MedGemma | 55.5% | 51.8% | 74.5% | 54.8% | 0.422 | 86.8% |
| Qwen | 70.0% | 59.2% | 76.8% | 63.2% | 0.084 | 7.2% |

- PubMedQA "maybe": 10.8% of answer keys; models choose it ~1%; correct on 3% of "maybe" questions

## Certified coverage, test (coverage, observed risk in brackets); δ = 0.05, 3 starting points at δ/3
| router | MedGemma α=10% | MedGemma α=20% | Qwen α=10% | Qwen α=20% |
|---|---|---|---|---|
| confidence | none | 7.1% (11.7%) | 24.9% (7.4%) | 50.9% (16.3%) |
| learned | none | 9.3% (14.9%) | 22.9% (8.1%) | 47.1% (15.6%) |
| learned + second | 22.5% (6.6%, CI 5.0–8.7%) | 40.9% (13.8%) | 24.2% (7.5%) | 47.8% (14.3%) |
- α = 5%: nothing certified for either model

## Second opinion (test)
- Models agree on 1,798 of 3,028 (59%); accuracy when agreeing 75.1%
- When disagreeing (1,230): MedGemma right 26.7%, Qwen right 46.8%
- MedGemma confidently wrong (≥ 0.9): 1,165 of 1,349 errors (86.4%); Qwen disagrees on 770 (66.1%)
- Over 100 re-splits, learned + second beats MedGemma's own confidence in 100/100 (median +21.8 pts at α=10%)
- Rule "agree, then confidence": MedGemma nothing at α=10%, 29.6% vs 44.1% at α=20%

## Under the global threshold (α = 10%, learned + second, risk among kept)
- Management: MedGemma 13.0% (9/69) · Qwen 10.1% (7/69)
- USMLE Step 2&3: MedGemma 11.6% (10/86) · Qwen 13.6% (14/103)
- Statistics: MedGemma 14.3% (2/14) · Qwen 13.3% (2/15)
- Overall: MedGemma 6.6% · Qwen 7.5%
- After Benjamini–Hochberg (q = 0.10, one-sided exact binomial): only dermatology significant
  (3 of 4 kept wrong, both models); management and Step 2&3 NOT significant

## Group-conditional (8 merged groups, 289–659 cal each, δ/8)
- α = 10%: nothing kept in any group, either model
- α = 20%: MedGemma 3 groups → overall 12.5% (vs 40.9% global); Qwen 2 groups → 11.8% (vs 47.8%)

## Stability (100 random cal/test re-splits, learned + second)
- α = 10%: MedGemma median 21.8% [13.3, 24.8], keeps nothing 0/100, test risk > α 1/100
- α = 10%: Qwen median 23.4% [14.9, 27.8], keeps nothing 1/100, test risk > α 1/99
- Single start (before): keeps nothing 10/100 for both
- α = 20%: MedGemma 44.1% [40.7, 47.3]; Qwen 49.8% [47.4, 52.2]

## Shift (certify on two datasets, read on the third; learned + second)
- α = 10%: within α in all 6 cases (5.8–8.5%)
- α = 20%: MedQA+PubMedQA → MedMCQA breaks: MedGemma 23.9%, Qwen 20.4%

## Option order and no question (float32 re-run, 6,056 questions; agrees with bf16 on 99.1% / 98.1%)
- MedGemma: reversed changes 40% of answers (same 60.4%), accuracy 54.7 → 49.0%, confidence 0.97 / 0.96
- MedGemma PubMedQA: 74.3 → 54.2%; picks whatever option comes first
- Qwen: same 70.1%, accuracy 63.2 → 61.6%, confidence 0.72 / 0.71; PubMedQA stable (95.2%)
- Options only (chance 25%): MedGemma 32.4% (confidence 0.93), Qwen 33.5% (confidence 0.56)
- Baselines: always A 32% (MedMCQA) / 28% (MedQA); longest option 30.9% / 27.0%

## Kept answers under reordering (α = 10%, learned + second)
- Same option when reversed, kept / escalated: MedGemma 85.1% / 54.0%; Qwen 97.0% / 62.0%
- Kept questions shown reversed: MedGemma risk 19.0% [16.2, 22.1] (vs 6.8% original); Qwen 9.4% (vs 7.5%)
- Re-certified in reversed order: MedGemma 13.8% coverage, 4.5% risk; Qwen 18.3%, 5.8%

## Order-consistency gate (keep only if same option in both orders; α = 10%, learned + second)
- MedGemma: 19.5% coverage, 6.6% risk in original AND reversed order (no gate: 22.5%, reversed 19.0%)
- Qwen: 24.3%, 7.3% in both (no gate: 24.2%, reversed 9.4%)
- α = 20%: MedGemma 34.7%, 13.5% / 13.6% (no gate: reversed 28.6%)
- Unseen third order (shifted by one): MedGemma reversed-gate kept risk 9.3% [7.2, 11.9] (α=10%); gate on both orders 18.9% at 6.5% in all three
- Held-out, gate (α=10%): MedGemma 26.4% at 3.9% in both orders (no gate: 4.5% original, 11.9% reversed); α=20% 42.4% at 9.5% (no gate reversed 20.2%)

## Cost (H100 bf16, median per question)
- MedGemma 24 ms · Qwen 41 ms · both (rescued router) 65 ms
- Qwen alone, confidence: 24.9% coverage at 7.4% risk (α = 10%)

## Router-training luck (20 retrains, 80% subsample, α = 10%, learned + second)
- MedGemma median 19.8% [13.1, 22.4], never empty, max risk 7.5%
- Qwen median 22.1% [18.2, 24.2], max risk 8.5%

## α = 5% calibration size (resampled, 20 draws each)
- MedGemma l+s certifies 2/20, 3/20, 12/20, 20/20, 20/20 at 3k, 6k, 12k, 24k, 48k; coverage 9–12%; best possible 15.7%
- Qwen confidence 0, 2, 5, 9, 17 of 20; best possible 16.5%

## Serious questions (management + diagnosis), α = 10%
- Two groups at δ/2: no serious question kept, both models (MedGemma 16.6% coverage, Qwen 15.8%)
- Serious errors count double: MedGemma keeps nothing; Qwen 24.3% (serious 3.5% error)
- Main certificate: MedGemma serious kept 156 at 9.6% error; Qwen 116 at 4.3%

## Final held-out test (5,000 unused MedQA/MedMCQA train questions, scored once, frozen)
- All certified thresholds within α
- MedGemma l+s: α=10% 28.6% coverage, 4.5% risk [3.5, 5.7]; α=20% 46.7%, 9.9%
- Qwen confidence: α=10% 25.0%, 4.2% [3.3, 5.5]; α=20% 53.3%, 13.6%
- Accuracy MedGemma 62.8%, Qwen 67.3%; MedGemma 84.6% of errors at conf ≥ 0.9, ECE 0.34 (Qwen 5.1%, 0.05)
- Qwen l+s: α=10% 30.2%, 4.7% [3.7, 5.9]; α=20% 52.6%, 11.3%

## Thinking mode (Qwen, vLLM, budget 4,096 tokens; cal + test unless noted)
- Accuracy 63.2% → 74.7% (MedQA 70.0% → 89.2%); mean confidence 0.72 → 0.97; ECE 0.084 → 0.227
- Errors at conf ≥ 0.9: 7.2% → 84.1%; AUROC (confidence vs error) 0.778 → 0.722
- Same answer when reversed: 70.1% → 81.4%
- α=10% test: confidence 0.0% (direct 24.9%, 7.4%); learned+second 38.6%, 8.5% (direct 24.2%, 7.5%)
- Order gate, α=10%: confidence 34.6%, 7.4% both orders; learned+second 48.9%, 8.1% both orders
- Held-out, α=10%: learned+second 53.7%, 3.8%; with gate 63.0%, 4.6%; all within α
- 32.3% hit the budget (accuracy 56.1% thinking / 44.7% direct; finished 83.7% / 72.1%)
- Median 2,824 generated tokens per question

## Second prompt wording (Qwen bf16 CPU; MedGemma float32 Kaggle T4)
- Same answer 75.5%; accuracy 63.2% → 60.2%
- α=10%: kept answers 7.2–8.7% risk under prompt2 (all routers, gates); α=20% gated 20.3–21.0%
- MedGemma: same answer 85.7%; accuracy 54.7% → 54.4%; l+s α=10% 6.6–7.8% (with/without gate); α=20% all rows 10.6–16.8%

## 4-bit vs bf16 (180 pilot questions)
- MedGemma 60.6 → 61.7%, same answer 88.9%, flips 7/9, p = 0.80, ECE 0.35 / 0.35
- Qwen 66.1 → 71.1%, same answer 82.2%, flips 6/15, p = 0.08, ECE 0.13 / 0.09

## Task tags vs hand labels (150 random questions, from wording, rule tags hidden)
- Doctor (150): agreement 50.7%, κ = 0.41; rules precise for management 90% / diagnosis 84%, recall 31% / 62%; "recall" 75 vs 31
- Doctor vs non-clinician: 51.7%, κ = 0.43 (one task per question is ambiguous)
- Non-clinician (149): agreement 60.4%, Cohen's κ = 0.48 (moderate)
- Diagnosis: rules find 92% of hand-labelled diagnosis questions; risk & complications and statistics weak
- Rules over-use "recall" (74 vs 56)
- Without tag features: MedGemma l+s α=10% 22.5% → 20.4%; others move < 1 pt (no finding depends on tags)

## Method parameters
- Betting test: Waudby-Smith & Ramdas; bet size capped at 0.5; 50 fixed orderings averaged
- Learn-then-Test fixed sequences; 400-point grid from train-split score quantiles; three starts at
  c0, 2/3 c0, 1/3 c0 (c0 = largest coverage with train risk ≤ α/2, out-of-fold, at least 5%), each at δ/3
- Learned router: gradient-boosted trees (scikit-learn HistGradientBoosting)

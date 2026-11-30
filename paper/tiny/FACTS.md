# Fact sheet for the tiny paper

Numbers only, checked against `notes/risk_report.md`, `notes/results.json`, `notes/precision.md` and
`paper/make_figures.py`. Write the sentences yourself; take the numbers from here.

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

## Certified coverage, test (coverage, observed risk in brackets); δ = 0.05
| router | MedGemma α=10% | MedGemma α=20% | Qwen α=10% | Qwen α=20% |
|---|---|---|---|---|
| confidence | none | none | 25.1% (7.5%) | 51.8% (16.7%) |
| learned | none | 14.4% (17.0%) | 24.6% (8.3%) | 48.9% (16.3%) |
| learned + second | 22.9% (6.9%, CI 5.3–9.1%) | 41.5% (14.0%) | 25.4% (7.8%) | 48.1% (14.6%) |
- α = 5%: nothing certified for either model

## Second opinion (test)
- Models agree on 1,798 of 3,028 (59%); accuracy when agreeing 75.1%
- When disagreeing (1,230): MedGemma right 26.7%, Qwen right 46.8%
- MedGemma confidently wrong (≥ 0.9): 1,165 of 1,349 errors (86.4%); Qwen disagrees on 770 (66.1%)

## Where the global threshold breaks (α = 10%, learned + second, risk among kept)
- Management: MedGemma 12.9% [6.9, 22.7] · Qwen 11.0% [5.7, 20.2]
- USMLE Step 2&3: MedGemma 11.6% [6.4, 20.1] · Qwen 13.3% [8.1, 21.1]
- Statistics (n = 50): MedGemma 13.3% · Qwen 12.5%
- Skin (9 test questions): 3 of 4 (MedGemma) and 3 of 5 (Qwen) kept answers wrong
- Overall: MedGemma 6.9% · Qwen 7.8%

## Group-conditional (8 merged groups, 289–659 cal each, δ/8)
- α = 10%: nothing kept in any group, either model
- α = 20%: MedGemma only PubMedQA → overall 6.0% (vs 41.5% global); Qwen PubMedQA + Step 2&3 → 10.0% (vs 48.1%)

## Stability (50 random cal/test re-splits, learned + second)
- α = 10%: MedGemma median 23.4% [0, 25.2], keeps nothing 6/50, test risk > α 0/44
- α = 10%: Qwen median 24.7% [0, 28.4], keeps nothing 5/50, test risk > α 0/45
- α = 20%: MedGemma 45.0% [41.4, 47.7]; Qwen 50.3% [48.3, 52.1]; never empty

## 4-bit vs bf16 (180 pilot questions)
- MedGemma 60.6 → 61.7%, same answer 88.9%, flips 7/9, p = 0.80, ECE 0.35 / 0.35
- Qwen 66.1 → 71.1%, same answer 82.2%, flips 6/15, p = 0.08, ECE 0.13 / 0.09

## Method parameters
- Betting test: Waudby-Smith & Ramdas; bet size capped at 0.5; 50 fixed orderings averaged
- Learn-then-Test fixed sequence; 400-point grid from train-split score quantiles; starts at largest
  coverage with train risk ≤ α/2 (out-of-fold), at least 5%
- Learned router: gradient-boosted trees (scikit-learn HistGradientBoosting)

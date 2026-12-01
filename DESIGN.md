# Design: which medical questions are too risky for a small model?

## The question

A cost-aware router (the major project, `AnirvanRanjan/cost-aware-router`) answers on a laptop when a
small model is confident and escalates otherwise. In general QA the danger of a wrong local answer is
a lower score. In medicine a wrong answer can be a wrong diagnosis or a wrong drug, so the question
changes from *"how much money can we save at 95% of the frontier's quality?"* to:

1. **Can we certify, before deployment, that the questions answered locally are wrong at most
   α of the time?** (selective risk control)
2. **Does one global guarantee hide specialties where it fails?** (group-conditional risk)
3. **Which errors can no confidence-based router catch?** (confident-wrong answers)
4. **Does a medical small model (MedGemma-4B) fail more safely than a general one (Qwen3.5-4B), and
   does asking both catch errors either would miss?** (second opinion)

The headline is the share of questions that can be answered locally **with** the guarantee, by
dataset and by specialty, and a description of what gets escalated and why. Cost is a by-product:
under the API-spend model of the major project, every locally answered question is free.

## Data

| Dataset | Used for evaluation | Used for training the router | Groups | Licence |
|---|---|---|---|---|
| MedQA (USMLE, 4 options) | test, 1,273 | sample of train (default 1,500) | USMLE step (1 vs 2&3); clinical task | CC BY 4.0 (check: the -hf mirror says CC BY-SA 4.0) |
| MedMCQA | validation, 4,183 (test labels are not public) | sample of train (default 3,000), de-duplicated against validation | 21 subjects; clinical task | Apache-2.0 |
| PubMedQA (expert-labelled) | 600 of the 1,000 | the other 400 | reasoning setting (one group) | MIT |

The evaluation pool is split 50/50 into **calibration** and **test**, stratified by dataset and group
(seed 7). τ\* is chosen on calibration only; test is read once. Raw data are downloaded by
`scripts/01_download.py` and never committed.

Every question becomes one record: `id, dataset, split, question, options{A..}, answer, group,
domain, task, flags`. `task` is a rule-based tag read from the question's last sentence, where an
exam question says what it wants (statistics, diagnosis, management, mechanism, pharmacology,
risk & complications, anatomy & localisation; "recall" when none applies, which is mostly short
MedMCQA fact questions; "research" for all of PubMedQA), so that risk can be read by what the
question asks, not only by subject. `domain` merges the 24 groups into 8 by curriculum phase (basic
sciences; para-clinical & public health; medicine & allied; surgery, O&G & allied; dental; USMLE
Step 1; USMLE Step 2&3; PubMedQA). `flags` mark negated stems ("all EXCEPT", "NOT"), MedMCQA "multi" questions, and
questions with doses or lab values.

## Models and signals

Both models run 4-bit on a MacBook through MLX, and score each question with **one forward pass**:
the next-token probabilities of the option letters after an "Answer:" prompt (as in the major
project's Track B). No generation, no sampling, so every number is deterministic.

* Qwen3.5-4B (`mlx-community/Qwen3.5-4B-MLX-4bit`), the major project's local model.
* MedGemma-4B (`mlx-community/medgemma-4b-it-4bit`), Google's medical Gemma 3 model. Gated: accept
  the Health AI Developer Foundations terms on Hugging Face first.

The scoring can also run on an NVIDIA GPU with the original bf16 weights (`Qwen/Qwen3.5-4B`,
`google/medgemma-4b-it`) through transformers: same prompt, same chat template, same letter read-out
(`HFScorer`, `gpu/`). Results state which precision they come from; the two are never mixed, and the
Mac pilot gives a 4-bit vs bf16 check on the same questions.

Per model and question: chosen letter, `p_chosen`, `margin` (lead over the runner-up), `entropy` over
the options. Across the two models: `agree`, and the other model's probability for this model's
answer.

## Routers (risk scores; higher = riskier, escalate if score > τ)

| Name | Score | Trained? |
|---|---|---|
| `confidence` | 1 − p_chosen of the answering model | no |
| `learned` | P(wrong) from gradient-boosted trees on the answering model's signals + dataset, task and flags | yes, router-train split |
| `learned+second` | as `learned`, plus the other model's signals and agreement | yes |

Each router is evaluated with each model as the one that answers (so 6 combinations).

## The guarantee (selective risk)

Keep question *i* local iff `score_i ≤ τ`. We want

    P(wrong | kept) ≤ α   with probability ≥ 1 − δ over the calibration draw   (α = 0.10, δ = 0.05).

For a threshold fixed in advance, the calibration questions it keeps are an i.i.d. sample of
"questions this router keeps", so H0(τ): P(wrong | kept) > α is tested on the kept questions' 0/1
errors with the Waudby-Smith–Ramdas betting martingale, K_t = ∏ (1 − ν_t (w_t − α)): wealth grows on
each correct answer and shrinks on each wrong one. The terminal wealth over each of 50 orderings is an
e-value; their mean is an e-value, so p = min(1, 1 / mean) is valid with no seed to choose (the major
project's T60). Bet sizes are capped at ν ≤ 0.5.

Thresholds are tested in a **fixed sequence** (Learn-then-Test, no multiple-testing penalty) from
cautious to permissive; τ\* is the last one rejected. The sequence must start where there is enough
evidence: a threshold that keeps five questions can never be certified, and a sequence that opened
with it would stop at once. So the start is chosen on the **router-train** split (independent of
calibration): the largest coverage at which train risk ≤ α/2, and at least 5%. Grids and starts use
out-of-fold scores for the learned routers. If even the first threshold fails, everything is
escalated: too little evidence means send it to someone who knows.

**Three starting points.** A single fixed sequence is brittle: on an unlucky calibration draw its
first test fails and nothing is kept (10 of 100 random re-splits at α = 0.10). So three sequences
are run, starting at that coverage and at 2/3 and 1/3 of it (at least 5%), each at δ/3 (Bonferroni
over the three), and τ\* is the most permissive threshold any of them certifies. The guarantee is
unchanged; in 100 re-splits this kept something in 100/100 (MedGemma) and 99/100 (Qwen) at
α = 0.10, at a cost of 1–2 points of median coverage (`scripts/06_robustness.py`).

In simulation (`tests/test_risk.py`, 100 draws per α) the certified threshold never exceeded α in
true risk, and reached 74% coverage where the best possible was 89% (α = 0.10).

**Group-conditional version.** The same test run separately in every group with δ / G
(Bonferroni over G groups), so that *every* specialty meets α simultaneously with probability 1 − δ.
Small groups certify little and therefore escalate more, which is the honest outcome. It is run on
the 8 merged `domain`s, not the 24 specialties (8–660 calibration questions each, too few at δ/24),
at α = 0.10 and 0.20.

**Stability.** The certificate is read on one cal/test split. To show how much the numbers owe to that
split, the pooled cal + test questions are re-split at random (stratified by dataset) R = 50 times,
re-certified and re-read: the report gives the spread of coverage and test risk and how often the
certificate keeps nothing.

## What is reported (`scripts/04_analyse.py` → `notes/risk_report.md` + figures)

1. Accuracy, calibration (ECE) and confident-wrong rate per model and dataset.
2. Risk-coverage curves on test for every router × model.
3. Certified coverage at α ∈ {0.05, 0.10, 0.20}: global τ\*, test selective risk with a 95% CI.
4. **Per specialty / task, under the global τ\***: coverage and selective risk with CIs, and which
   groups exceed α. Then the group-conditional thresholds and what they cost in coverage.
5. **Confident-wrong answers** (p_chosen ≥ 0.9 and wrong): rate by dataset, specialty, task and flag;
   how many the second model's disagreement catches; examples.
6. Agreement analysis: accuracy and risk when the two models agree vs disagree.

## Validity notes

* The guarantee is marginal over questions drawn like the calibration set. It says nothing about a
  question from another distribution (real patients, other exams, free text).
* Benchmark answers are not clinical outcomes; "wrong" means "disagrees with the exam key".
* MedQA and MedMCQA questions may be in the models' pre-training data; that inflates accuracy but
  does not break the guarantee, which only needs calibration and test to be exchangeable.
* This is a research evaluation, not a clinical tool.

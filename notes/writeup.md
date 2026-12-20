# Which medical questions are too risky for a small language model?

*Draft write-up. Numbers come from `notes/risk_report.md` (bf16 GPU run, three-start certificate),
`notes/robustness.md` (100 re-splits, shift, group tests), `notes/variants.md` (option order, no
question) and `notes/precision.md` (4-bit pilot vs bf16).*

## Summary

Small open models (about 4B parameters) can run on a laptop or a hospital server without sending
patient text to an outside API. They are also wrong a third to a half of the time on medical exam
questions. This project asks a risk-first question: **can we certify which questions a small model may
answer on its own, so that among those it answers, it is wrong at most α of the time, with 95%
confidence?** Everything else is escalated to a human or a larger model.

I scored two 4B models, a general one (Qwen3.5-4B) and a medical one (MedGemma-4B), on 10,956
questions from MedQA (USMLE), MedMCQA (Indian PG entrance exams) and PubMedQA (expert-labelled research
questions). I then trained routers that predict P(wrong) and certified a threshold with a
distribution-free test (seed-free Waudby-Smith–Ramdas betting with Learn-then-Test, three starting
points).

Main findings:

1. **The medical model is the dangerous one.** MedGemma is less accurate than Qwen (54.8% vs 63.2%) and
   far worse calibrated (ECE 0.42 vs 0.08): 87% of its errors are given with ≥ 90% confidence. It stays
   97% confident in answers that change 40% of the time when the options are reordered, and 93%
   confident with no question at all. On its own signals nothing can be certified at α = 10%. It is just
   as overconfident in a 4-bit laptop build, so this is the model, not the quantisation.
2. **A second model rescues it.** Adding Qwen's signals and whether the two models agree lets MedGemma
   answer 22.5% of test questions locally at α = 10% (observed risk 6.6%), and the gain holds in all of
   100 random re-splits. A simple "both agree and confident" rule is not enough.
3. **The global guarantee is thinnest where it matters.** Management questions run at 10–13% risk under
   the global threshold and USMLE Step 2&3 at 12–14%, against 7–8% overall, but none of these is
   significantly above α after correction for multiple groups. Only dermatology is (3 of 4 kept wrong).
4. **Per-group guarantees need much more data than we have.** Certifying each of 8 merged specialty
   groups separately keeps nothing at α = 10%, even with 290–660 calibration questions per group.
5. **If the model can be chosen, choose the calibrated one.** Qwen alone, on its own confidence,
   certifies 24.9% at 7.4% risk, about as much as rescued MedGemma, without running a second model
   (41 ms vs 65 ms per question), and its guarantee survives reordering the options; MedGemma's does not
   (19% risk on its kept questions when reversed) unless re-certified.
6. **Tighter targets and serious questions need much more data.** α = 5% would need about 24,000
   calibration questions; certifying management and diagnosis questions on their own escalates all of
   them at α = 10%.
7. **The certificate holds, and with three starting points it is stable.** Over 100 random re-splits,
   test risk exceeded α at most once, and the certificate kept something in 100/100 (MedGemma) and
   99/100 (Qwen). It also held at α = 10% when certified on two datasets and used on the third, but not
   at α = 20% from US to Indian exam questions.
8. **Reasoning buys accuracy, not self-knowledge.** With thinking on, Qwen's accuracy rises from 63.2%
   to 74.7%, but 84% of its errors now come with ≥ 90% confidence (7% without), and its own confidence
   certifies nothing at α = 10%. The learned router still certifies and keeps more (38.6% at 8.5%
   risk, against 24.2%), and requiring a second reasoning run on reversed options to agree keeps 48.9%
   at 8.1% in both orders (63.0% at 4.6% on the held-out questions).

## 1. Question

Most work on routing between small and large models asks how much money can be saved while keeping
accuracy close to the large model. In medicine the cost of a wrong answer is not symmetric, so I
started from the risk side: fix the error rate you are willing to accept among locally answered
questions (α), and ask how many questions the small model can then answer, and which ones it must not.

Three sub-questions:

- How accurate and how well calibrated are small general vs medical models?
- How much can be certified at α = 5%, 10%, 20%, and does a second small model help?
- Does one global guarantee hide specialties or question types where it fails?

### Related work (all checked)

- **Overconfidence on medical questions:** Bentegeac et al., JMIR 2025: nine LLMs on 2,522 MedQA questions,
  all overconfident; token probabilities predict accuracy better than stated confidence.
- **Answer-position bias:** Zheng et al., ICLR 2024: LLMs prefer some option letters; reordering options
  changes answers. Our reversal results are the medical version of this.
- **Conformal prediction for multiple choice:** Kumar et al., ICML 2023 workshop: prediction sets from
  LLM option probabilities, with coverage guarantees.
- **Abstention in medical QA:** Machcha et al., EACL 2026 (MedAbstain benchmark).
- **Closest, concurrent:** Wang, Wang & Yang, NeurIPS 2026 GenAI4Health workshop (ProbeGuard): certified
  abstention from how several medical LLMs reach consensus (stratified Learn-then-Test); finds 13.4% of
  unanimous votes on MedQA are wrong. Difference: we use one second model's agreement as a router
  feature and study what the guarantee costs (model choice, question type, specialty, presentation).

## 2. Data and models

| Dataset | Evaluated (cal + test) | Router training | Groups |
|---|---|---|---|
| MedQA (USMLE, 4 options) | 1,273 (test set) | 1,500 (train sample) | USMLE Step 1, Step 2&3 |
| MedMCQA (4 options) | 4,183 (validation set) | 3,000 (train sample, de-duplicated) | 21 subjects |
| PubMedQA (yes / no / maybe) | 600 | 400 | one group |

The evaluated questions are split 50/50 into calibration (3,028) and test (3,028), stratified by dataset
and specialty. The threshold is chosen on calibration only; test is read once.

Each question is also tagged with what it asks (diagnosis, management, mechanism, pharmacology,
statistics, risk & complications, anatomy & localisation, plain fact recall, or research for PubMedQA),
using transparent rules on the question's last sentence, and with flags for negated stems ("all
EXCEPT"), numbers and lab values, and MedMCQA multi-answer items.

**Models.** Qwen3.5-4B and MedGemma-4B (instruction-tuned), bf16 weights, on an NVIDIA H100. Each
question needs one forward pass: the prompt ends at "Answer:", and the model's probabilities for the
option letters are read off directly (no generated text to parse). A pilot on a MacBook (4-bit MLX
builds, 180 questions) confirmed that both models put essentially all their next-token probability on
the option letters.

## 3. Method

**Routers.** Each router gives a risk score; a question is answered locally if its score is at most a
threshold τ.

- `confidence`: 1 − probability of the chosen option.
- `learned`: gradient-boosted trees predicting P(wrong) from the model's signals (top probability,
  margin, entropy), question length, dataset, task tag and flags. Trained on the router-training split.
- `learned+second`: the same, plus the other model's signals, its probability for this model's chosen
  answer, and whether the two models agree.

**Certificate.** For a fixed τ, the null hypothesis is that P(wrong | kept) > α. It is tested on the
kept calibration questions with a Waudby-Smith–Ramdas betting martingale: wealth grows on correct answers
and shrinks on wrong ones. To avoid choosing a random ordering, the terminal wealth is averaged over 50
fixed orderings (an average of e-values is an e-value). Candidate thresholds are tested in a fixed
sequence from cautious to permissive (Learn-then-Test). One sequence stops at its first failure, so on
an unlucky calibration split it keeps nothing; I run three, starting at a coverage chosen on the
training split and at 2/3 and 1/3 of it, each at δ/3, and take the most permissive threshold any of
them certifies. If none certifies anything, everything is escalated. The result: P(wrong | answered locally) ≤ α with probability at least 95%, with no
assumption about the model or the score.

**Group-conditional version.** The same test run within each group at δ/G (Bonferroni), so that every
group meets α at once. I use 8 merged groups (basic sciences; para-clinical & public health; medicine &
allied; surgery, O&G & allied; dental; USMLE Step 1; USMLE Step 2&3; PubMedQA), because the 24
specialties have as few as 8 calibration questions each.

## 4. Results

### 4.1 Accuracy and calibration (calibration + test questions)

| Model | MedQA | MedMCQA | PubMedQA | All | ECE | Errors given with ≥ 0.9 confidence |
|---|---|---|---|---|---|---|
| Qwen3.5-4B | 70.0% | 59.2% | 76.8% | 63.2% | 0.084 | 7.2% |
| MedGemma-4B | 55.5% | 51.8% | 74.5% | 54.8% | 0.422 | 86.8% |

The medical model is both less accurate and badly overconfident. Its confidently wrong answers are
exactly the errors that no confidence threshold can catch.

Neither model ever really answers "maybe" on PubMedQA (about 1% of their choices, against 10.8% of the
answer keys), so they get almost every "maybe" question wrong (3%).

### 4.2 Certified coverage (test split)

Coverage = share of questions answered locally; risk = share of those that are wrong.

| Answering model | Router | α = 5% | α = 10% | α = 20% |
|---|---|---|---|---|
| MedGemma | confidence | nothing | nothing | 7.1% (risk 11.7%) |
| MedGemma | learned | nothing | nothing | 9.3% (risk 14.9%) |
| MedGemma | learned + second | nothing | **22.5% (risk 6.6%)** | 40.9% (risk 13.8%) |
| Qwen | confidence | nothing | 24.9% (risk 7.4%) | 50.9% (risk 16.3%) |
| Qwen | learned | nothing | 22.9% (risk 8.1%) | 47.1% (risk 15.6%) |
| Qwen | learned + second | nothing | 24.2% (risk 7.5%) | 47.8% (risk 14.3%) |

Every certified threshold kept observed test risk below α. Nothing can be certified at α = 5% for
either model.

For Qwen, which is well calibrated, a learned router adds nothing over plain confidence. For MedGemma,
the second model's signals are the difference between answering nothing and answering about a quarter
of the questions. Across 100 random re-splits the gain is positive every time (median +21.8 points at
α = 10%, +36.7 at α = 20%), and a hand-written rule (answer when both models agree, ordered by
confidence) certifies nothing at α = 10% and 30% against 44% at α = 20%.

### 4.3 Why a second opinion works

When the two models agree (59% of test questions), they are right 75.1% of the time. When they disagree,
MedGemma is right only 26.7% of the time and Qwen 46.8%. Of MedGemma's 1,165 confidently wrong test
answers, Qwen disagrees on 770 (66%). Agreement is a signal of error that the overconfident model cannot
produce about itself.

### 4.4 Where the global guarantee is thin (α = 10%, router learned + second)

The global threshold keeps overall risk at 6.6–7.5%, but some kinds of question run higher:

| Questions kept locally | MedGemma risk | Qwen risk |
|---|---|---|
| Management ("next step", "treatment of choice") | 13.0% (9 of 69) | 10.1% (7 of 69) |
| USMLE Step 2&3 (clinical) | 11.6% (10 of 86) | 13.6% (14 of 103) |
| Statistics (study design, bias, tests) | 14.3% (2 of 14) | 13.3% (2 of 15) |
| Dermatology | 3 of 4 wrong | 3 of 4 wrong |
| Overall | 6.6% | 7.5% |

With one-sided exact binomial tests and Benjamini–Hochberg correction (q = 0.10) within each family
(task, merged group, specialty), **only dermatology is significantly above α**, for both models.
Management and Step 2&3 are warnings, not proven failures, but they point the same way for two
different models, and they are the clinically weightiest questions.

### 4.5 Group-conditional guarantees

At α = 10%, certifying each of the 8 merged groups separately (at δ/8) keeps **nothing** in any group
for either model. At α = 20%, three groups certify for MedGemma (para-clinical & public health,
PubMedQA, USMLE Step 2&3; overall coverage 12.5% vs 40.9% with one threshold) and two for Qwen
(para-clinical & public health, PubMedQA; 11.8% vs 47.8%).

So a guarantee that holds for every specialty is not free: with a few hundred calibration questions per
group, it costs most of the coverage. Per-specialty safety claims need thousands of labelled questions
per specialty, not hundreds.

### 4.6 Stability and shift

I pooled the calibration and test questions and re-split them at random 100 times, re-certifying each
time (router learned + second):

| | Certificate | α = 10%: coverage, median [95% range] | Keeps nothing | Test risk over α |
|---|---|---|---|---|
| MedGemma | 3 starts | 21.8% [13.3, 24.8%] | 0 / 100 | 1 of 100 |
| MedGemma | 1 start (before) | 23.5% [0, 25.8%] | 10 / 100 | 2 of 90 |
| Qwen | 3 starts | 23.4% [14.9, 27.8%] | 1 / 100 | 1 of 99 |
| Qwen | 1 start (before) | 24.8% [0, 28.6%] | 10 / 100 | 2 of 90 |

At α = 20% coverage is stable (MedGemma 44%, Qwen 50%, never empty). Three starting points remove the
empty certificates at a cost of 1–2 points of median coverage.

**Shift.** Certifying on two datasets and reading on the third: at α = 10% observed risk stayed below
α in all six model × target combinations (5.8–8.5%). At α = 20%, a threshold certified on MedQA and
PubMedQA reached 23.9% (MedGemma) and 20.4% (Qwen) on MedMCQA. The guarantee does not carry over from
US to Indian exam questions without recalibrating.

### 4.7 4-bit (laptop) vs bf16 (GPU)

On the same 180 pilot questions (60 per dataset), 4-bit MLX builds on a MacBook vs bf16 on the GPU:

| Model | Accuracy 4-bit → bf16 | Same answer | Right → wrong / wrong → right | McNemar p | Mean confidence 4-bit / bf16 | ECE 4-bit / bf16 |
|---|---|---|---|---|---|---|
| MedGemma | 60.6% → 61.7% | 88.9% | 7 / 9 | 0.80 | 0.95 / 0.97 | 0.35 / 0.35 |
| Qwen | 66.1% → 71.1% | 82.2% | 6 / 15 | 0.08 | 0.75 / 0.76 | 0.13 / 0.09 |

Three things follow:

- **MedGemma's overconfidence is the model, not the quantisation.** It is just as overconfident at
  both precisions (mean confidence 0.95–0.97, ECE 0.35 at both), while being right only about 61% of
  the time.
- **4-bit probably costs Qwen accuracy, but 180 questions cannot prove it.** bf16 fixed 15 of its 4-bit
  errors and introduced 6 new ones (5 points net, p = 0.08). The loss is largest on MedMCQA (58% → 68%).
- **About one answer in six changes** between the two builds. All numbers in this write-up are for
  bf16, and a certificate made for one build should not be carried over to the other without
  re-certifying on that build's own scores.

Both builds put all of their next-token probability on the option letters (median letter mass 1.00 in
the 4-bit pilot), so reading the answer from the letter probabilities is valid.

### 4.8 Option order and options without the question

All 6,056 calibration + test questions were re-scored in float32 on two T4 GPUs (which agrees with the
main bf16 run on 99.1% / 98.1% of answers), once with the options reversed and once without the
question.

| | Accuracy, original → reversed | Same option | Right in both | Confidence | Options only (chance 25%) | Confidence, options only |
|---|---|---|---|---|---|---|
| MedGemma | 54.7% → 49.0% | 60.4% | 38.5% | 0.97 / 0.96 | 32.4% | 0.93 |
| MedGemma, PubMedQA | 74.3% → 54.2% | 60.2% | 48.7% | 0.99 / 0.95 | – | – |
| Qwen | 63.2% → 61.6% | 70.1% | 52.2% | 0.72 / 0.71 | 33.5% | 0.56 |
| Qwen, PubMedQA | 76.8% → 77.3% | 95.2% | 75.0% | 0.88 / 0.86 | – | – |

- **MedGemma's confidence ignores whether its answer is stable.** 40% of its answers change when the
  options are reversed, and its confidence stays at 0.96–0.97. On PubMedQA it largely picks whichever
  option comes first. Qwen changes 30% and picks by meaning on PubMedQA.
- **Options only:** both models beat chance, but simple patterns explain most of it on MedMCQA (always
  choosing A is right 32% of the time, the longest option 31%). On MedQA they are about 5 points above
  those patterns (27–28%), consistent with some memorisation or with reasoning about which option is
  plausible. MedGemma is 93% confident without the question.
- **For the guarantee:** it covers questions shown with the options in one fixed order.

### 4.9 More checks

- **Kept answers under reordering** (`notes/kept_and_cost.md`). The router keeps the stable answers:
  85% of MedGemma's kept answers survive reversing the options (escalated: 54%), Qwen 97% (62%). But
  shown reversed, MedGemma's kept questions are wrong 19.0% [16.2, 22.1] of the time; Qwen's 9.4%.
  Re-certifying on reversed-order calibration questions restores the bound (MedGemma 13.8% coverage at
  4.5% risk, Qwen 18.3% at 5.8%).
- **Cost.** H100, bf16, median per question: MedGemma 24 ms, Qwen 41 ms; the rescued router runs both
  (65 ms). Qwen alone on its confidence certifies about as much (24.9% at 7.4% risk).
- **Router-training luck** (`notes/more_checks.md`). 20 retrains (new seed, 80% of the training data):
  MedGemma coverage at α = 10% median 19.8% [13.1, 22.4], never empty, never above α. The headline
  22.5% is at the upper end; report about 20%.
- **α = 5%** needs roughly 24,000 calibration questions for MedGemma's router to certify reliably (8× what
  we have), for at most 10–12% coverage; Qwen's confidence is not reliable even at 48,000.
- **Serious errors.** Certifying management + diagnosis separately (two groups at δ/2) escalates all of
  them at α = 10%, for both models; counting their errors double leaves MedGemma nothing. At α = 20% both
  versions keep serious questions at 9–11% error.

### 4.10 Final held-out test (`notes/holdout.md`)

5,000 unused MedQA / MedMCQA training questions, scored once with everything frozen (float32, Kaggle
T4 x2; same routers and thresholds as the main tables). **Every certified threshold stayed within α.**

| | α | Held-out coverage | Held-out risk [95% CI] |
|---|---|---|---|
| MedGemma, learned + second | 10% | 28.6% | 4.5% [3.5, 5.7] |
| MedGemma, learned + second | 20% | 46.7% | 9.9% [8.7, 11.1] |
| Qwen, confidence | 10% | 25.0% | 4.2% [3.3, 5.5] |
| Qwen, confidence | 20% | 53.3% | 13.6% [12.3, 14.9] |

MedGemma stays overconfident (84.6% of errors at ≥ 0.9, ECE 0.34; Qwen 5.1%, 0.05). Both models are more
accurate on these training-split questions (62.8%, 67.3%), so observed risk is lower than on the test
split: the guarantee is conservative here.

### 4.11 Order-consistency gate (`notes/order_gate.md`)

Keep a question only if the router keeps it **and** the model picks the same option with the options in
original and reversed order (one extra forward pass); certify that rule as usual.

| α = 10%, learned + second | Coverage | Risk, original | Risk, reversed |
|---|---|---|---|
| MedGemma, no gate | 22.5% | 6.6% | **19.0%** |
| MedGemma, gate | 19.5% | 6.6% | 6.6% [4.9, 8.9] |
| Qwen, no gate | 24.2% | 7.5% | 9.4% |
| Qwen, gate | 24.3% | 7.3% | 7.3% |

The gate makes MedGemma's guarantee hold in both orders for 3 points of coverage; for Qwen it is free.

- **A third order the gate never saw** (options shifted by one place): MedGemma's gated answers are wrong
  9.3% [7.2, 11.9] of the time at α = 10%, still within α; gating on both orders gives 18.9% coverage at
  6.5% risk in all three orders.
- **Held-out questions** (5,000, read once): MedGemma at α = 10% keeps 26.4% at 3.9% risk in both orders
  with the gate; without it 4.5% original but 11.9% reversed. At α = 20%: 42.4% at 9.5% in both, against
  20.2% reversed without it.
- **Prompt wording:** a first second-prompt run was unusable (the prompt did not make the models answer
  with a letter: letter mass 0.000); see `scripts/03_score.py`, which now refuses such runs. With the
  fixed prompt (Qwen, bf16 on CPU), 75.5% of answers stay the same and accuracy goes from 63.2% to
  60.2%; at α = 10% the kept answers stay within α under the new wording for every router and gate
  (7.2–8.7%), but at α = 20% the gated ones reach 20.3–21.0% (CIs include 20%): the order gate does not
  protect against a change of wording. MedGemma (fixed prompt, float32 on Kaggle T4s) is steadier: 85.7%
  of its answers stay the same (accuracy 54.7% → 54.4%), and its kept answers stay within α under the
  new wording at both targets (α = 10%: 6.6–7.8% for learned + second, with or without the gate; α = 20%:
  10.6–16.8%).

### 4.12 Thinking mode (`notes/thinking.md`)

Qwen reasons first (vLLM on one H100, temperature 0.6, top-p 0.95, top-k 20, budget 4,096 tokens),
then its option probabilities are read right after `</think>`, as in the direct runs (letter mass
0.98–0.99). Same splits, routers and certificate.

| Qwen3.5-4B (cal + test) | accuracy | mean confidence | ECE | errors at conf. ≥ 0.9 | AUROC | same answer, reversed |
|---|---|---|---|---|---|---|
| direct | 63.2% | 0.72 | 0.084 | 7.2% | 0.778 | 70.1% |
| thinking | 74.7% | 0.97 | 0.227 | 84.1% | 0.722 | 81.4% |

- **Certified at α = 10% (test):** own confidence keeps nothing (direct: 24.9% at 7.4%); learned 37.2%
  at 8.1%; learned + second 38.6% at 8.5% (direct 24.2% at 7.5%).
- **Order gate** (a second reasoning run with the options reversed must agree): confidence 34.6% at
  7.4% in both orders; learned + second 48.9% at 8.1% in both orders. Held-out: 35.5% at 3.9% and 63.0%
  at 4.6%. Every held-out risk stayed within α.
- **Budget:** 32.3% of questions hit 4,096 tokens; they are the hard ones (56.1% accuracy with thinking,
  44.7% without; finished: 83.7% and 72.1%).
- **MedGemma with thinking Qwen as its second model:** 29.7% at 7.0% (direct Qwen: 22.5% at 6.6%).
- **Cost:** median 2,824 generated tokens per question against a single forward pass; the gate doubles it.

## 5. Limitations

- **Exam questions are not patients.** Multiple-choice benchmarks with a single correct option, shown
  in one option order; the guarantee holds for new questions drawn like these, not for free-text
  clinical questions or real records.
- **Possible contamination.** These benchmarks are public; on MedQA, accuracy without the question is
  about 5 points above simple answer-pattern baselines.
- **Shift.** The guarantee held across datasets at α = 10% but not at α = 20% from MedQA/PubMedQA to
  MedMCQA: recalibrate for a new population.
- **One presentation.** Without the order gate a certificate holds only for the option order it was
  certified on (MedGemma's does not survive reversal); with the gate it holds for the tested orders, but
  other permutations were not tested. Under a second prompt wording both models stayed within α = 10%,
  but Qwen's gated thresholds slightly exceeded α = 20% (20.3–21.0%).
- **Thinking budget.** With thinking on, a third of Qwen's reasoning hit the 4,096-token budget and was
  cut; a larger budget might raise accuracy further but costs more.
- **Only two small models and no large model.** The other side of routing, what escalation costs and
  how often a large model fixes the error, is not measured here.
- **Task tags are rule-based.** Two people labelled 150 random questions from the wording, rule tags
  hidden. The rules agree with a doctor on 50.7% (Cohen's κ = 0.41) and with a non-clinician on 60.4%
  (κ = 0.48); the two people agree with each other on only 51.7% (κ = 0.43), so one task per question is
  itself ambiguous. Against the doctor the rules are precise for management and diagnosis (90% and 84%)
  but miss many (recall 31% and 62%), and over-use "recall" (75 vs 31) (`notes/tag_agreement_doctor.md`,
  `notes/tag_agreement.md`). No finding depends on them: removing the tag features changes certified
  coverage by at most 2 points (MedGemma 22.5% → 20.4% at α = 10%, within the router-retrain spread).

## 6. Next steps

- Add a frontier model to measure how much of the escalated work it gets right and at what cost.
- More calibration data per specialty (e.g. MedMCQA train held out for calibration) to make
  group-conditional guarantees and α = 5% useful.
- Certify under option permutation (e.g. average over orders) so the guarantee does not depend on one
  presentation.
- Free-text clinical questions, where the "letter probability" signal is not available.

## Reproducing

```bash
python3 scripts/01_download.py && python3 scripts/02_build_table.py
bash gpu/run.sh                       # scoring on an NVIDIA GPU (or scripts/03_score.py on a Mac)
python3 scripts/04_analyse.py         # notes/risk_report.md, notes/results.json, notes/figs/
python3 scripts/05_precision.py       # notes/precision.md
python3 scripts/06_robustness.py      # notes/robustness.md
bash gpu/robustness.sh                # GPU: option order and no-question runs (gpu/KAGGLE.md)
python3 scripts/07_variants.py        # notes/variants.md
```

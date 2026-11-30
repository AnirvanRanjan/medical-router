# Which medical questions are too risky for a small language model?

*Draft write-up. Numbers come from `notes/risk_report.md` (bf16 GPU run) and `notes/precision.md`
(4-bit pilot vs bf16).*

## Summary

Small open models (about 4B parameters) can run on a laptop or a hospital server without sending
patient text to an outside API. They are also wrong a third to a half of the time on medical exam
questions. This project asks a risk-first question: **can we certify which questions a small model may
answer on its own, so that among those it answers, it is wrong at most α of the time, with 95%
confidence?** Everything else is escalated to a human or a larger model.

I scored two 4B models, a general one (Qwen3.5-4B) and a medical one (MedGemma-4B), on 10,956
questions from MedQA (USMLE), MedMCQA (Indian PG entrance exams) and PubMedQA (expert-labelled research
questions). I then trained routers that predict P(wrong) and certified a threshold with a
distribution-free test (seed-free Waudby-Smith–Ramdas betting with Learn-then-Test).

Main findings:

1. **The medical model is the dangerous one.** MedGemma is less accurate than Qwen (54.8% vs 63.2%) and
   far worse calibrated (ECE 0.42 vs 0.08): 87% of its errors are given with ≥ 90% confidence. On its own
   confidence, no threshold can be certified at any α. It is just as overconfident in a 4-bit laptop
   build, so this is the model, not the quantisation.
2. **A second model rescues it.** Adding Qwen's signals and whether the two models agree lets MedGemma
   answer 22.9% of test questions locally at α = 10% (observed risk 6.9%). Qwen disagrees with two
   thirds of MedGemma's confidently wrong answers.
3. **One global guarantee hides weak spots.** Under the single certified threshold, management
   questions (what to do next for this patient) are wrong 11–13% of the time for both models, and USMLE
   Step 2&3 (clinical) questions 12–13%, against an overall 7–8%.
4. **Per-group guarantees need much more data than we have.** Certifying each of 8 merged specialty
   groups separately keeps nothing at α = 10%, even with 290–660 calibration questions per group.
5. **The certificate holds, but it is brittle at α = 10%.** Over 50 random re-splits it never let test
   risk exceed α when it kept anything, but in about 1 split in 10 it kept nothing at all.

## 1. Question

Most work on routing between small and large models asks how much money can be saved while keeping
accuracy close to the large model. In medicine the cost of a wrong answer is not symmetric, so I
started from the risk side: fix the error rate you are willing to accept among locally answered
questions (α), and ask how many questions the small model can then answer, and which ones it must not.

Three sub-questions:

- How accurate and how well calibrated are small general vs medical models?
- How much can be certified at α = 5%, 10%, 20%, and does a second small model help?
- Does one global guarantee hide specialties or question types where it fails?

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
sequence from cautious to permissive (Learn-then-Test), starting at a coverage chosen on the training
split, and τ\* is the last one that passes. If even the first fails, nothing is kept and everything is
escalated. The result: P(wrong | answered locally) ≤ α with probability at least 95%, with no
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
| MedGemma | confidence | nothing | nothing | nothing |
| MedGemma | learned | nothing | nothing | 14.4% (risk 17.0%) |
| MedGemma | learned + second | nothing | **22.9% (risk 6.9%)** | 41.5% (risk 14.0%) |
| Qwen | confidence | nothing | 25.1% (risk 7.5%) | 51.8% (risk 16.7%) |
| Qwen | learned + second | nothing | 25.4% (risk 7.8%) | 48.1% (risk 14.6%) |

Every certified threshold kept observed test risk below α. Nothing can be certified at α = 5% for
either model.

For Qwen, which is well calibrated, a learned router adds nothing over plain confidence. For MedGemma,
the second model's signals are the difference between answering nothing and answering about a quarter
of the questions.

### 4.3 Why a second opinion works

When the two models agree (59% of test questions), they are right 75.1% of the time. When they disagree,
MedGemma is right only 26.7% of the time and Qwen 46.8%. Of MedGemma's 1,165 confidently wrong test
answers, Qwen disagrees on 770 (66%). Agreement is a signal of error that the overconfident model cannot
produce about itself.

### 4.4 Where one global guarantee breaks (α = 10%, router learned + second)

The global threshold keeps overall risk at 7–8%, but some kinds of question sit above α:

| Questions kept locally | MedGemma risk | Qwen risk |
|---|---|---|
| Management ("next step", "treatment of choice") | 12.9% [6.9, 22.7] | 11.0% [5.7, 20.2] |
| USMLE Step 2&3 (clinical) | 11.6% [6.4, 20.1] | 13.3% [8.1, 21.1] |
| Statistics (study design, bias, tests) | 13.3% [3.7, 37.9] | 12.5% [3.5, 36.0] |
| Skin (9 test questions) | 3 of 4 kept wrong | 3 of 5 kept wrong |
| Overall | 6.9% | 7.8% |

(95% Wilson intervals.) Most of these intervals still include 10%, so they are warnings, not proven
failures. But they point the same way for two different models, and management questions are the ones
that matter most clinically.

### 4.5 Group-conditional guarantees

At α = 10%, certifying each of the 8 merged groups separately (at δ/8) keeps **nothing** in any group
for either model. At α = 20% only PubMedQA certifies for MedGemma (overall coverage 6.0% vs 41.5% with
one global threshold), and only PubMedQA and USMLE Step 2&3 for Qwen (10.0% vs 48.1%).

So a guarantee that holds for every specialty is not free: with a few hundred calibration questions per
group, it costs nearly all the coverage. Per-specialty safety claims need thousands of labelled
questions per specialty, not hundreds.

### 4.6 Stability of the certificate

I pooled the calibration and test questions and re-split them at random 50 times, re-certifying each
time (router learned + second):

| | α = 10%: coverage, median [95% range] | Re-splits that keep nothing | Test risk over α |
|---|---|---|---|
| MedGemma | 23.4% [0, 25.2%] | 6 / 50 | 0 of 44 |
| Qwen | 24.7% [0, 28.4%] | 5 / 50 | 0 of 45 |

At α = 20% coverage is stable (MedGemma about 45%, Qwen about 50%, never empty).

The guarantee behaved as promised: no re-split let test risk exceed α when it kept anything. But at
α = 10% about one split in ten stops at the first threshold and keeps nothing. This is a property of the
fixed-sequence test: one unlucky start ends the sequence. A deployment would want more calibration data
or a less brittle way to search the thresholds.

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

## 5. Limitations

- **Exam questions are not patients.** Multiple-choice benchmarks with a single correct option; the
  guarantee holds for new questions drawn like these, not for free-text clinical questions or real
  records.
- **Possible contamination.** These benchmarks are public and may be in the models' training data,
  which would inflate accuracy.
- **Only two small models and no large model.** The other side of routing, what escalation costs and
  how often a large model fixes the error, is not measured here.
- **Task tags are rule-based.** About half of the questions are short fact recall with no clinical
  task; the rest are tagged by keyword rules, which make some mistakes.
- **Multiple comparisons in section 4.4.** The per-group readings are exploratory; only the
  group-conditional certificate in 4.5 is a formal guarantee per group.

## 6. Next steps

- Add a frontier model to measure how much of the escalated work it gets right and at what cost.
- More calibration data per specialty (e.g. MedMCQA train held out for calibration) to make
  group-conditional guarantees useful.
- A less brittle threshold search than a fixed sequence that stops at the first failure.
- Free-text clinical questions, where the "letter probability" signal is not available.

## Reproducing

```bash
python3 scripts/01_download.py && python3 scripts/02_build_table.py
bash gpu/run.sh                       # scoring on an NVIDIA GPU (or scripts/03_score.py on a Mac)
python3 scripts/04_analyse.py         # notes/risk_report.md, notes/results.json, notes/figs/
python3 scripts/05_precision.py       # notes/precision.md
```

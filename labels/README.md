# Hand-labelling the task tags (about 2 hours)

Open `task_tags_to_label.csv` in Numbers or Excel. For each of the 150 questions, read the question
(mostly its last sentence) and write ONE tag in the `your_tag` column. Decide from what the question
asks, not from the topic. Don't look at the rule tags or the code while labelling.

| tag | the question asks for… | example |
|---|---|---|
| `diagnosis` | the disease, the test or investigation, or a finding | "What is the most likely diagnosis?" · "Investigation of choice for…" |
| `management` | what to do: treatment, next step, prevention | "Most appropriate next step in management?" · "Treatment of choice…" |
| `mechanism` | why or how: cause, pathophysiology, function | "Most likely cause of his symptoms?" · "Mechanism of this patient's anaemia?" |
| `pharmacology` | a drug's properties: mechanism of action, side effects, doses, which drug | "Drug of choice…" · "Side effect of amiodarone…" |
| `risk & complications` | risk factors, complications, prognosis, associations, "seen in" | "Most common complication of…" · "X is associated with…" |
| `anatomy & localisation` | a structure, nerve, vessel or lesion site | "Which nerve is injured?" · "Lesion located in…" |
| `statistics` | study design, bias, sensitivity, incidence, tests of significance | "Which type of bias…" · "Relative risk is…" |
| `recall` | a plain fact that fits none of the above | "Serum is:" · "Intraocular lenses are made of" |

If two fit, pick the one the question is really after (e.g. "drug of choice for X" is `pharmacology`
only if it's about the drug itself; "treatment of choice" is `management`). Short forms are accepted:
`dx`, `mgmt`, `mech`, `pharma`, `risk`, `anatomy`, `stats`.

Then save as CSV (same name) and run:
```bash
python3 scripts/08_tag_agreement.py
```
It writes `notes/tag_agreement.md`: agreement, Cohen's κ, per-tag precision/recall and every
disagreement. A κ above about 0.6 is usually called substantial agreement.

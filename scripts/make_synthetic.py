#!/usr/bin/env python3
"""Write small fake raw files in the real schemas (data/raw_synth/), to test the pipeline anywhere.

    python3 scripts/make_synthetic.py && python3 scripts/02_build_table.py --raw data/raw_synth --out data/questions_synth.parquet
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw_synth")
rng = np.random.default_rng(0)
SUBJ = ["Anatomy", "Pharmacology", "Medicine", "Surgery", "Pathology", "Pediatrics"]
STEMS = ["What is the most likely diagnosis?", "What is the most appropriate next step in management?",
         "Which of the following is the mechanism of action of this drug?", "All of the following are true EXCEPT:",
         "What is the most likely cause of these findings?", "A 45-year-old man is given 500 mg of a drug. Which is correct?"]


def q(i):
    return f"Case {i}: a patient presents with finding {rng.integers(1000)}. " + STEMS[i % len(STEMS)]


(out / "medqa").mkdir(parents=True, exist_ok=True)
for split, n in (("train", 400), ("test", 300)):
    with open(out / "medqa" / f"phrases_no_exclude_{split}.jsonl", "w") as f:
        for i in range(n):
            ans = "ABCD"[rng.integers(4)]
            f.write(json.dumps({"question": q(i), "answer": "x", "answer_idx": ans,
                                "options": {k: f"option {k}{i}" for k in "ABCD"},
                                "meta_info": "step1" if i % 2 else "step2&3"}) + "\n")
(out / "medmcqa" / "data").mkdir(parents=True, exist_ok=True)
for split, n in (("train", 1200), ("validation", 900)):
    pd.DataFrame([{"id": f"{split}{i}", "question": q(i), "opa": f"a{i}", "opb": f"b{i}", "opc": f"c{i}",
                   "opd": f"d{i}", "cop": int(rng.integers(4)), "choice_type": "multi" if i % 7 == 0 else "single",
                   "exp": "", "subject_name": SUBJ[i % len(SUBJ)], "topic_name": "t"} for i in range(n)]
                 ).to_parquet(out / "medmcqa" / "data" / f"{split}-00000-of-00001.parquet")
(out / "pubmedqa" / "pqa_labeled").mkdir(parents=True, exist_ok=True)
pd.DataFrame([{"pubid": 1000 + i, "question": f"Does treatment {i} reduce mortality?",
               "context": {"contexts": [f"Background {i}.", f"Results {i}."], "labels": ["B", "R"], "meshes": ["m"]},
               "long_answer": "…", "final_decision": ["yes", "no", "maybe"][i % 3]} for i in range(300)]
             ).to_parquet(out / "pubmedqa" / "pqa_labeled" / "train-00000-of-00001.parquet")
print(f"wrote synthetic raw data to {out}")

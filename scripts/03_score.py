#!/usr/bin/env python3
"""Score every question with one model (option-letter probabilities, one forward pass each).

    python3 scripts/03_score.py --model qwen3.5-4b                 # all ~11k questions (~2-3 h on an M1)
    python3 scripts/03_score.py --model medgemma-4b --limit 50     # pilot
    python3 scripts/03_score.py --model fake --table data/questions_synth.parquet

Resumable: answers are cached in data/cache/scores.sqlite; stop with Ctrl-C and run again.
Writes data/scores/<model>.parquet.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medrouter.data import load_table  # noqa: E402
from medrouter.prompts import build_prompt  # noqa: E402
from medrouter.scoring import MODELS, FakeScorer, MLXScorer, ScoreCache, score_table  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help=f"one of {list(MODELS)} or 'fake' / 'fake2'")
ap.add_argument("--path", default=None, help="override the Hugging Face / local model path")
ap.add_argument("--table", type=Path, default=Path("data/questions.parquet"))
ap.add_argument("--cache", type=Path, default=None)
ap.add_argument("--out-dir", type=Path, default=Path("data/scores"))
ap.add_argument("--limit", type=int, default=None, help="score only the first N questions of each split (pilot)")
a = ap.parse_args()

df = load_table(a.table)
if a.limit:
    df = df.groupby(["dataset", "split"], group_keys=False).head(a.limit)
fake = a.model.startswith("fake")
if fake:
    truth = dict(zip(df["id"], df["answer"]))
    scorer = FakeScorer(a.model, truth, skill=0.72 if a.model == "fake" else 0.66, seed=len(a.model))
else:
    scorer = MLXScorer(a.model, a.path)
cache = ScoreCache(a.cache or (Path("data/cache") / ("scores_fake.sqlite" if fake else "scores.sqlite")))
print(f"scoring {len(df)} questions with {a.model}")
rows = score_table(df, scorer, cache, build_prompt)
a.out_dir.mkdir(parents=True, exist_ok=True)
out = a.out_dir / f"{a.model}{'_pilot' if a.limit else ''}.parquet"
pd.DataFrame([{**r, "logprobs": json.dumps(r["logprobs"])} for r in rows]).to_parquet(out, index=False)
full = load_table(a.table)
print(f"wrote {out} ({len(rows)} rows, backend {scorer.backend})")

# sanity check: accuracy per dataset and how often each letter is chosen (a model that always says
# "A" means the prompt or the letter tokens are wrong, not that the model is bad)
from medrouter.signals import model_signals  # noqa: E402
sig = model_signals(rows, df).merge(df[["id", "dataset", "answer"]], on="id")
sig["sec"] = [(r["ms"] or 0) / 1000 for r in rows]
eta = 0.0
for ds, g in sig.groupby("dataset"):
    share = g["choice"].value_counts(normalize=True).round(2).to_dict()
    key = g["answer"].value_counts(normalize=True).round(2).to_dict()
    n_full = int((full["dataset"] == ds).sum())
    sec = g["sec"].median()       # median: the first question of a fresh run also pays for loading
    eta += sec * n_full
    print(f"  {ds:9s} n={len(g):5d}  accuracy {g['correct'].mean():.1%}  mean p_chosen {g['p_chosen'].mean():.2f}"
          f"  letter mass {g['letter_mass'].median():.2f}  {sec:.1f} s/question\n            model picks {share}\n            answer key  {key}")
if a.limit:
    print(f"projected full run ({len(full)} questions): ~{eta / 3600:.1f} h (resumable)")

#!/usr/bin/env python3
"""Score every question with one model (option-letter probabilities, one forward pass each).

    python3 scripts/03_score.py --model qwen3.5-4b                 # all ~11k questions (~2-3 h on an M1)
    python3 scripts/03_score.py --model medgemma-4b --limit 50     # pilot
    python3 scripts/03_score.py --model fake --table data/questions_synth.parquet
    python3 scripts/03_score.py --model qwen3.5-4b --backend hf     # NVIDIA GPU, bf16 (see gpu/README.md)

Robustness variants (scored on the eval questions only, written to <model>_<dtype>_<variant>.parquet):
    python3 scripts/03_score.py --model qwen3.5-4b --backend hf --variant reversed --eval-only
      original     the questions as they are
      reversed     options in reverse order (answer moves from A to D etc.); probabilities are mapped
                   back to the original letters, so `correct` is read against the original key
      no_question  options only, no question (MedQA and MedMCQA): above-chance accuracy points to
                   memorised items or answer artefacts
      cyclic       options shifted by one place (B's text shown as A, ..., A's text shown last);
                   probabilities mapped back to the original letters
      prompt2      a differently worded prompt (medrouter.prompts.build_prompt_alt), same options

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
from medrouter.prompts import build_prompt, build_prompt_alt  # noqa: E402
from medrouter.scoring import MODELS, FakeScorer, HFScorer, MLXScorer, ScoreCache, score_table  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help=f"one of {list(MODELS)} or 'fake' / 'fake2'")
ap.add_argument("--path", default=None, help="override the Hugging Face / local model path")
ap.add_argument("--table", type=Path, default=Path("data/questions.parquet"))
ap.add_argument("--cache", type=Path, default=None)
ap.add_argument("--out-dir", type=Path, default=Path("data/scores"))
ap.add_argument("--limit", type=int, default=None, help="score only the first N questions of each split (pilot)")
ap.add_argument("--backend", choices=("auto", "mlx", "hf"), default="auto",
                help="mlx = 4-bit on Apple Silicon; hf = bf16 transformers (GPU); auto = mlx on a Mac, else hf")
ap.add_argument("--variant", choices=("original", "reversed", "no_question", "cyclic", "prompt2"), default=None,
                help="robustness variant (see above); output gets a _<dtype>_<variant> suffix")
ap.add_argument("--eval-only", action="store_true", help="score only the cal and test questions")
ap.add_argument("--dtype", default="bfloat16", help="hf backend: bfloat16 (H100) or float32 (T4)")
ap.add_argument("--device", default=None, help="hf backend: cuda, cpu, or auto (split over all GPUs)")
ap.add_argument("--suffix", default="", help="appended to the output name, e.g. _bfloat16_holdout for the "
                "held-out table (python3 scripts/03_score.py --table data/questions_holdout.parquet --suffix ...)")
a = ap.parse_args()

df = load_table(a.table)
if a.eval_only:
    df = df[df["split"].isin(["cal", "test"])].reset_index(drop=True)
back = None                                       # question id -> {new letter: original letter}
if a.variant in ("reversed", "cyclic"):
    back, new_opts = {}, []
    for qid, o in zip(df["id"], df["options"]):
        letters, texts = list(o), list(o.values())
        order = letters[::-1] if a.variant == "reversed" else letters[1:] + letters[:1]
        new_opts.append(dict(zip(letters, [o[x] for x in order])))
        back[qid] = dict(zip(letters, order))           # shown letter -> original letter
    df = df.assign(options=new_opts)
elif a.variant == "no_question":
    df = df[df["dataset"] != "pubmedqa"].reset_index(drop=True)
    df = df.assign(question="", context="")
if a.limit:
    df = df.groupby(["dataset", "split"], group_keys=False).head(a.limit)
fake = a.model.startswith("fake")
if fake:
    truth = dict(zip(df["id"], df["answer"]))
    scorer = FakeScorer(a.model, truth, skill=0.72 if a.model == "fake" else 0.66, seed=len(a.model))
else:
    import platform
    backend = a.backend if a.backend != "auto" else ("mlx" if platform.system() == "Darwin" and platform.machine() == "arm64" else "hf")
    scorer = MLXScorer(a.model, a.path) if backend == "mlx" else HFScorer(a.model, a.path, a.device, a.dtype)
# one cache file per backend: 4-bit MLX and bf16 transformers answers must never mix
cache_file = "scores_fake.sqlite" if fake else ("scores.sqlite" if isinstance(scorer, MLXScorer) else
                                                 "scores_hf.sqlite" if a.dtype == "bfloat16" else f"scores_hf_{a.dtype}.sqlite")
cache = ScoreCache(a.cache or (Path("data/cache") / cache_file))
print(f"scoring {len(df)} questions with {a.model}")
rows = score_table(df, scorer, cache, build_prompt_alt if a.variant == "prompt2" else build_prompt)
if back is not None:                              # report probabilities under the ORIGINAL letters
    for r in rows:
        r["logprobs"] = {back[r["id"]][k]: v for k, v in r["logprobs"].items()}
if a.variant:
    df = load_table(a.table).set_index("id").loc[df["id"]].reset_index()   # original options and key
a.out_dir.mkdir(parents=True, exist_ok=True)
suffix = "_pilot" if a.limit else ""
if a.variant:
    suffix += f"_{a.dtype}_{a.variant}"
suffix += a.suffix
out = a.out_dir / f"{a.model}{suffix}.parquet"
pd.DataFrame([{**r, "logprobs": json.dumps(r["logprobs"])} for r in rows]).to_parquet(out, index=False)
out.with_suffix(".json").write_text(json.dumps({"model": a.model, "path": getattr(scorer, "path", None),
                                                "backend": scorer.backend, "questions": len(rows),
                                                "table": str(a.table), "variant": a.variant,
                                                "eval_only": a.eval_only}, indent=1))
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
if not fake and sig["letter_mass"].median() < 0.5:
    sys.exit(f"WARNING: median letter mass {sig['letter_mass'].median():.3f} < 0.5: the model is not answering with "
             "a letter, so these probabilities are not its answer. Do not use this run; fix the prompt.")
if a.limit:
    print(f"projected full run ({len(full)} questions): ~{eta / 3600:.1f} h (resumable)")

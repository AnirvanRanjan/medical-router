#!/usr/bin/env python3
"""The risk report: certified coverage, where a global guarantee breaks, confident-wrong answers.

    python3 scripts/04_analyse.py                                   # every model in data/scores/
    python3 scripts/04_analyse.py --models qwen3.5-4b medgemma-4b
    python3 scripts/04_analyse.py --table data/questions_synth.parquet --models fake fake2 --out notes/synthetic

Writes <out>/risk_report.md, <out>/results.json and <out>/figs/*.png.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medrouter.analysis import run  # noqa: E402
from medrouter.data import load_table  # noqa: E402
from medrouter.signals import model_signals  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--table", type=Path, default=Path("data/questions.parquet"))
ap.add_argument("--scores", type=Path, default=Path("data/scores"))
ap.add_argument("--models", nargs="*", default=None)
ap.add_argument("--suffix", default="", help="'_pilot' to analyse pilot scores")
ap.add_argument("--out", type=Path, default=Path("notes"))
ap.add_argument("--M", type=int, default=50, help="orderings averaged in the seed-free bound")
ap.add_argument("--R", type=int, default=50, help="random cal/test re-splits for the stability check")
a = ap.parse_args()

table = load_table(a.table)
# only the main runs: <model>.parquet (or <model>_pilot.parquet with --suffix _pilot); robustness
# variants (<model>_<dtype>_<variant>.parquet) are read by scripts/07_variants.py
def main_run(stem: str) -> bool:
    return stem.endswith(a.suffix) and stem.count("_") == 1 if a.suffix else "_" not in stem


models = a.models or sorted(p.stem for p in a.scores.glob("*.parquet") if main_run(p.stem))
sigs = {}
for m in models:
    f = a.scores / f"{m}{a.suffix}.parquet" if not m.endswith(a.suffix) else a.scores / f"{m}.parquet"
    rows = pd.read_parquet(f).to_dict("records")
    for r in rows:
        r["logprobs"] = json.loads(r["logprobs"])
    sigs[m.removesuffix(a.suffix) if a.suffix else m] = model_signals(rows, table)
    print(f"{m}: {len(rows)} scored")
res = run(table[table["id"].isin(set.intersection(*[set(s["id"]) for s in sigs.values()]))], sigs, a.out, M=a.M, R=a.R)
for m, r in res["by_model"].items():
    b = r["best_router"]
    x = r["routers"][b]["0.1"]
    print(f"{m}: router {b}, alpha 10% -> test coverage {x['coverage']:.1%}, risk {x['risk']:.1%}")
print(f"wrote {a.out / 'risk_report.md'}")

#!/usr/bin/env python3
"""Build the question table: router-train pool + eval pool split into cal / test, tagged.

    python3 scripts/02_build_table.py                    # -> data/questions.parquet
    python3 scripts/02_build_table.py --raw data/raw_synth --out data/questions_synth.parquet

Also writes data/questions_holdout.parquet: 5,000 unused MedQA / MedMCQA train questions for a single,
final test after every method choice is frozen (--no-holdout to skip). Deterministic: the printed
fingerprint must match on every machine.
"""
import hashlib
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medrouter.data import build_holdout, build_table, load_raw, save_table  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--raw", type=Path, default=Path("data/raw"))
ap.add_argument("--out", type=Path, default=Path("data/questions.parquet"))
ap.add_argument("--n-medqa-train", type=int, default=1500)
ap.add_argument("--n-medmcqa-train", type=int, default=3000)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--holdout", type=Path, default=Path("data/questions_holdout.parquet"))
ap.add_argument("--no-holdout", action="store_true")
a = ap.parse_args()

src = load_raw(a.raw)
print("loaded: " + ", ".join(f"{k} {len(v)}" for k, v in src.items()))
df = build_table(src, n_medqa_train=a.n_medqa_train, n_medmcqa_train=a.n_medmcqa_train, seed=a.seed)
save_table(df, a.out)
print(df.groupby(["dataset", "split"]).size().unstack(fill_value=0).to_string())
print("\ntasks:", df["task"].value_counts().to_dict())
print("negated:", int(df["negated"].sum()), " numeric:", int(df["numeric"].sum()), " multi:", int(df["multi"].sum()))
print(f"wrote {a.out} ({len(df)} questions)")

ho = None if a.no_holdout else build_holdout(src, df)
if ho is not None and len(ho):
    save_table(ho, a.holdout)
    fp = hashlib.sha256("\n".join(sorted(ho["id"])).encode()).hexdigest()[:12]
    print(f"wrote {a.holdout} ({len(ho)} questions: {ho['dataset'].value_counts().to_dict()}); fingerprint {fp}")

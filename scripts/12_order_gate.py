#!/usr/bin/env python3
"""Order-consistency gate: answer locally only if the router keeps the question AND the model picks the
same option when the options are presented in other orders. notes/order_gate.md.

    python3 scripts/12_order_gate.py

Needs the main runs and the robustness runs (data/scores/<model>_float32_<variant>.parquet: original,
reversed; optionally cyclic, prompt2, and the held-out pair holdout / reversed_holdout from
gpu/robustness2.sh).

The gate is part of the rule that is certified: questions whose answer changes with the order are never
kept, the threshold is certified on the calibration split (three starting points), and the result is read
on the test split under every presentation available. A kept answer is the same option in every order
used by the gate, so it is right or wrong in all of them. Each order in the gate costs one extra forward
pass per question.

  * gate "reversed": the original order and the reversed order must agree
  * gate "reversed + cyclic": also the order shifted by one place (if that run exists)
  * presentations read: original, reversed, cyclic (an order the reversed-only gate never saw), prompt2
    (a differently worded prompt)
  * held-out: the reversed-order gate, certified on the calibration split, read once on the 5,000 held-out
    questions in both orders (if gpu/robustness2.sh was run)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medrouter import risk  # noqa: E402
from medrouter.analysis import _md, _pct, prepare  # noqa: E402
from medrouter.data import load_table  # noqa: E402
from medrouter.router import RiskRouter  # noqa: E402
from medrouter.signals import model_signals  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--table", type=Path, default=Path("data/questions.parquet"))
ap.add_argument("--holdout", type=Path, default=Path("data/questions_holdout.parquet"))
ap.add_argument("--scores", type=Path, default=Path("data/scores"))
ap.add_argument("--models", nargs="*", default=["medgemma-4b", "qwen3.5-4b"])
ap.add_argument("--dtype", default="float32")
ap.add_argument("--out", type=Path, default=Path("notes/order_gate.md"))
a = ap.parse_args()

main_table = load_table(a.table)
has_ho = a.holdout.exists() and all((a.scores / f"{m}_{a.dtype}_{v}.parquet").exists()
                                    for m in a.models for v in ("holdout", "reversed_holdout"))
table = pd.concat([main_table, load_table(a.holdout)], ignore_index=True) if has_ho else main_table


def load(path: Path) -> pd.DataFrame:
    rows = pd.read_parquet(path).to_dict("records")
    for r in rows:
        r["logprobs"] = json.loads(r["logprobs"])
    return model_signals(rows, table)


def variant(m: str, v: str) -> pd.DataFrame | None:
    cands = [a.scores / f"{m}_{a.dtype}_{v}.parquet"]
    if v == "prompt2":                 # the second prompt may have been scored in bf16 (CPU)
        cands.append(a.scores / f"{m}_bfloat16_{v}.parquet")
    for f in cands:
        if not f.exists():
            continue
        s = load(f)
        lm = float(s["letter_mass"].median())
        if lm < 0.5:                   # the model is not answering with a letter: not a usable run
            print(f"skipping {f.stem}: median letter mass {lm:.3f}")
            continue
        break
    else:
        return None
    return s[["id", "choice", "correct"]].rename(columns={"choice": f"choice_{v}", "correct": f"correct_{v}"})


sigs = {}
for m in a.models:
    s = load(a.scores / f"{m}.parquet")
    if has_ho:
        s = pd.concat([s, load(a.scores / f"{m}_{a.dtype}_holdout.parquet")], ignore_index=True)
    sigs[m] = s

out, ho_rows, res = [], [], {}
for m in a.models:
    pres = {v: variant(m, v) for v in ("original", "reversed", "cyclic", "prompt2")}
    pres = {v: d for v, d in pres.items() if d is not None}
    pair = pres["original"]
    for v, d in pres.items():
        if v != "original":
            pair = pair.merge(d, on="id")
    gates = {"none": None, "reversed": ["reversed"]}
    if "cyclic" in pres:
        gates["reversed + cyclic"] = ["reversed", "cyclic"]
    d_all = prepare(table, sigs, m)
    tr = d_all[d_all["split"] == "train"].reset_index(drop=True)
    cal, te = (d_all[d_all["split"] == s].merge(pair, on="id").reset_index(drop=True) for s in ("cal", "test"))
    w_tr = 1 - tr["correct"].to_numpy()
    for kind in ("confidence", "learned+second"):
        rt = RiskRouter(kind).fit(tr)
        s_cal, s_te = rt.score(cal), rt.score(te)
        for al in (0.10, 0.20):
            for gname, orders in gates.items():
                ok_c = np.ones(len(cal), bool) if orders is None else \
                    np.all([cal["choice_original"] == cal[f"choice_{o}"] for o in orders], axis=0)
                ok_t = np.ones(len(te), bool) if orders is None else \
                    np.all([te["choice_original"] == te[f"choice_{o}"] for o in orders], axis=0)
                c = risk.certify_from_train(rt.oof, w_tr, np.where(ok_c, s_cal, np.inf), 1 - cal["correct"].to_numpy(), al)
                kept = np.where(ok_t, s_te, np.inf) <= c.tau
                row = {"model": m, "router": kind, "α": _pct(al, 0), "gate": gname, "test coverage": _pct(kept.mean())}
                for v in ["main"] + [x for x in ("reversed", "cyclic", "prompt2") if x in pres]:
                    w = 1 - (te["correct"] if v == "main" else te[f"correct_{v}"]).to_numpy()
                    lab = "risk, original" if v == "main" else f"risk, {v}"
                    if kept.any():
                        lo, hi = risk.wilson(int(w[kept].sum()), int(kept.sum()))
                        row[lab] = f"{_pct(w[kept].mean())} [{_pct(lo)}, {_pct(hi)}]" if v != "main" else _pct(w[kept].mean())
                        res[f"{m}/{kind}/{al}/{gname}/{v}"] = float(w[kept].mean())
                    else:
                        row[lab] = "–"
                res[f"{m}/{kind}/{al}/{gname}/coverage"] = float(kept.mean())
                out.append(row)

            # held-out: reversed-order gate, certified on cal, read once on the held-out questions
            if has_ho and kind == "learned+second" or (has_ho and kind == "confidence" and m == "qwen3.5-4b"):
                ho = d_all[d_all["split"] == "holdout"].reset_index(drop=True)
                ho = ho.merge(variant(m, "holdout").rename(columns={"choice_holdout": "choice_o", "correct_holdout": "correct_o"}), on="id")
                ho = ho.merge(variant(m, "reversed_holdout").rename(columns={"choice_reversed_holdout": "choice_r",
                                                                             "correct_reversed_holdout": "correct_r"}), on="id")
                s_ho = rt.score(ho)
                for gname in ("none", "reversed"):
                    ok_c = np.ones(len(cal), bool) if gname == "none" else (cal["choice_original"] == cal["choice_reversed"]).to_numpy()
                    ok_h = np.ones(len(ho), bool) if gname == "none" else (ho["choice_o"] == ho["choice_r"]).to_numpy()
                    c = risk.certify_from_train(rt.oof, w_tr, np.where(ok_c, s_cal, np.inf), 1 - cal["correct"].to_numpy(), al)
                    kept = np.where(ok_h, s_ho, np.inf) <= c.tau
                    r_ = {"model": m, "router": kind, "α": _pct(al, 0), "gate": gname, "held-out coverage": _pct(kept.mean())}
                    for lab, col in (("risk, original", "correct_o"), ("risk, reversed", "correct_r")):
                        w = 1 - ho[col].to_numpy()
                        if kept.any():
                            lo, hi = risk.wilson(int(w[kept].sum()), int(kept.sum()))
                            r_[f"held-out {lab} [95% CI]"] = f"{_pct(w[kept].mean())} [{_pct(lo)}, {_pct(hi)}]"
                        else:
                            r_[f"held-out {lab} [95% CI]"] = "–"
                    r_["within α in both"] = ("yes" if max((1 - ho["correct_o"].to_numpy())[kept].mean(),
                                                          (1 - ho["correct_r"].to_numpy())[kept].mean()) <= al else "**no**") \
                        if kept.any() else "–"
                    ho_rows.append(r_)
    print(f"{m}: presentations {sorted(pres)}; same option in original and reversed order on "
          f"{(pair['choice_original'] == pair['choice_reversed']).mean():.1%} of cal + test questions")

md = ["# Order-consistency gate", "",
      "*Generated by `scripts/12_order_gate.py`. Keep a question only if the router keeps it and the model "
      "picks the same option in the orders named under *gate*; certified on the calibration split (three "
      "starting points, δ = 0.05), read on the test split under every presentation available. Original-order "
      f"risk from the main bf16 run, the others from the {a.dtype} runs. *cyclic* = options shifted by one "
      "place; *prompt2* = a differently worded prompt.*", "", _md(pd.DataFrame(out).fillna("–")), ""]
if ho_rows:
    md += ["## Held-out questions (read once)", "",
           "The reversed-order gate certified on the calibration split, read on the 5,000 held-out questions "
           "in original and reversed order.", "", _md(pd.DataFrame(ho_rows)), ""]
a.out.parent.mkdir(parents=True, exist_ok=True)
a.out.write_text("\n".join(md) + "\n")
a.out.with_suffix(".json").write_text(json.dumps(res))
print(f"wrote {a.out}")

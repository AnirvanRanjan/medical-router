"""Turn option log-probabilities into per-question signals, for one model and across two."""
from __future__ import annotations

import numpy as np
import pandas as pd


def option_probs(logprobs: dict[str, float]) -> dict[str, float]:
    """Softmax over the offered options only."""
    k = list(logprobs)
    v = np.array([logprobs[x] for x in k], dtype=float)
    p = np.exp(v - v.max())
    p /= p.sum()
    return dict(zip(k, p.tolist()))


def model_signals(scored: list[dict], table: pd.DataFrame) -> pd.DataFrame:
    """One row per question for one model: choice, correctness and confidence signals."""
    gold = table.set_index("id")["answer"]
    rows = []
    for s in scored:
        p = option_probs(s["logprobs"])
        order = sorted(p, key=p.get, reverse=True)
        pv = np.array(list(p.values()))
        rows.append({
            "id": s["id"], "model": s["model"], "choice": order[0],
            "p_chosen": p[order[0]], "margin": p[order[0]] - (p[order[1]] if len(order) > 1 else 0.0),
            "entropy": float(-(pv * np.log(np.clip(pv, 1e-12, 1))).sum() / np.log(len(pv))),
            "probs": p,
            # share of the model's whole next-token distribution that falls on the option letters:
            # near 1 = it is answering with a letter; low = it wanted to say something else first
            # ("The", "**", ...), so the letter probabilities are less meaningful
            "letter_mass": float(sum(np.exp(v) for v in s["logprobs"].values())),
        })
    df = pd.DataFrame(rows)
    df["correct"] = (df["choice"] == df["id"].map(gold)).astype(int)
    return df


def paired(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Signals of model `a` (the one answering) plus model `b` as a second opinion."""
    m = a.merge(b[["id", "choice", "p_chosen", "margin", "entropy", "probs", "correct"]], on="id",
                suffixes=("", "_2nd"), how="inner")
    m["agree"] = (m["choice"] == m["choice_2nd"]).astype(int)
    m["p_2nd_on_choice"] = [pb.get(c, 0.0) for pb, c in zip(m["probs_2nd"], m["choice"])]
    return m


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error with equal-mass bins."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    if len(conf) == 0:
        return float("nan")
    order = np.argsort(conf)
    out = 0.0
    for chunk in np.array_split(order, min(bins, len(conf))):
        if len(chunk):
            out += len(chunk) / len(conf) * abs(conf[chunk].mean() - correct[chunk].mean())
    return float(out)

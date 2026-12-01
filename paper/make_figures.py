#!/usr/bin/env python3
"""Figures and numbers for the paper, from the same code path as scripts/04_analyse.py.

    python3 paper/make_figures.py          # run from the repository root; writes paper/figs/*.pdf

Needs data/questions.parquet and data/scores/{qwen3.5-4b,medgemma-4b}.parquet.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from medrouter import risk  # noqa: E402
from medrouter.analysis import prepare  # noqa: E402
from medrouter.data import load_table  # noqa: E402
from medrouter.router import RiskRouter  # noqa: E402
from medrouter.signals import model_signals  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODELS = {"medgemma-4b": "MedGemma-4B", "qwen3.5-4b": "Qwen3.5-4B"}
ROUTER_NAMES = {"confidence": "confidence", "learned": "learned", "learned+second": "learned + second model"}
# validated categorical slots 1-3 (dataviz reference palette, light surface); lines carry direct labels
COLORS = {"confidence": "#257de0", "learned": "#f47230", "learned+second": "#00b894"}
MODEL_COLORS = {"qwen3.5-4b": "#257de0", "medgemma-4b": "#f47230"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ALPHAS = (0.10, 0.20)
OUT = ROOT / "paper" / "figs"

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times", "Times New Roman", "DejaVu Serif"],
                     "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.linewidth": 0.6, "pdf.fonttype": 42})

table = load_table(ROOT / "data/questions.parquet")
sigs = {}
for m in MODELS:
    rows = pd.read_parquet(ROOT / f"data/scores/{m}.parquet").to_dict("records")
    for r in rows:
        r["logprobs"] = json.loads(r["logprobs"])
    sigs[m] = model_signals(rows, table)

curves, points, tasks = {}, {}, {}
for m in MODELS:
    d = prepare(table, sigs, m)
    tr, cal, te = (d[d["split"] == s].reset_index(drop=True) for s in ("train", "cal", "test"))
    w_tr, w_cal, w_te = (1 - x["correct"].to_numpy() for x in (tr, cal, te))
    for kind in ROUTER_NAMES:
        r = RiskRouter(kind).fit(tr)
        s_tr, s_cal, s_te = r.oof, r.score(cal), r.score(te)
        curves[m, kind] = risk.risk_coverage(s_te, w_te)
        for a in ALPHAS:
            c = risk.certify_from_train(s_tr, w_tr, s_cal, w_cal, a, 0.05, 50)
            points[m, kind, a] = risk.evaluate(s_te, w_te, c.tau)
        if kind == "learned+second":
            tau = risk.certify_from_train(s_tr, w_tr, s_cal, w_cal, 0.10, 0.05, 50).tau
            tasks[m] = {t: risk.evaluate(s_te[(te["task"] == t).to_numpy()], w_te[(te["task"] == t).to_numpy()], tau)
                        for t in sorted(te["task"].unique())}

OUT.mkdir(parents=True, exist_ok=True)

# Figure 1: risk-coverage on test, one panel per answering model, certified operating points marked
fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.3), sharey=True)
for ax, m in zip(axes, MODELS):
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for a in ALPHAS:
        ax.axhline(a, color=INK2, lw=0.7, ls=(0, (3, 2)))
        ax.text(1.0, a + 0.006, f"α = {a:.0%}", ha="right", va="bottom", fontsize=6.5, color=INK2)
    for kind, name in ROUTER_NAMES.items():
        cov, rk = curves[m, kind]
        k = cov >= 0.02                                     # the first few questions are pure noise
        ax.plot(cov[k], rk[k], color=COLORS[kind], lw=1.2, label=name)
        for a in ALPHAS:
            e = points[m, kind, a]
            if e["kept"]:
                ax.plot(e["coverage"], e["risk"], "o", ms=4.5, color=COLORS[kind], mec="white", mew=1.0, zorder=5)
    ax.set_title(f"answering model: {MODELS[m]}", fontsize=8, color=INK)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.5)
    ax.set_xlabel("coverage (share answered locally)")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("risk (share of local answers wrong)")
axes[0].legend(frameon=False, fontsize=6.5, loc="upper left", handlelength=1.5)
fig.tight_layout(pad=0.3, w_pad=1.0)
fig.savefig(OUT / "risk_coverage.pdf")
fig.savefig(OUT / "risk_coverage.png", dpi=200)
plt.close(fig)

# Figure 2: risk on locally answered test questions by task, under the one global certified threshold
order = sorted(tasks["qwen3.5-4b"], key=lambda t: -np.nan_to_num(tasks["qwen3.5-4b"][t]["risk"]))
fig, ax = plt.subplots(figsize=(2.6, 2.4))
ax.grid(axis="x", color=GRID, lw=0.5)
ax.set_axisbelow(True)
for j, m in enumerate(MODELS):
    off = -0.17 if j == 0 else 0.17
    for i, t in enumerate(order):
        e = tasks[m][t]
        if not e["kept"]:
            continue
        ax.plot([e["risk_lo"], e["risk_hi"]], [i + off] * 2, color=MODEL_COLORS[m], lw=1.0, alpha=0.6)
        ax.plot(e["risk"], i + off, "o", ms=4, color=MODEL_COLORS[m], mec="white", mew=0.8,
                label=MODELS[m] if i == 0 else None)
ax.axvline(0.10, color=INK, lw=0.8, ls=(0, (3, 2)))
ax.text(0.105, -0.75, "α = 10%", fontsize=6.5, color=INK, va="bottom")
labels = [f"{t} (n={tasks['qwen3.5-4b'][t]['n']})" for t in order]
ax.set_yticks(range(len(order)), labels, fontsize=6.5)
ax.set_xlim(0, 0.4)
ax.set_xlabel("risk among questions kept local (95% CI)")
ax.spines[["top", "right"]].set_visible(False)
ax.set_ylim(len(order) - 0.5, -1.0)
ax.legend(frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "by_task.pdf", bbox_inches="tight")
fig.savefig(OUT / "by_task.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# Figure 3 (main text): stated confidence vs accuracy and vs answer stability under reversed options
# (float32 re-run of the 6,056 cal + test questions; equal-count confidence bins)
var = {}
for m in MODELS:
    pair = []
    for v in ("original", "reversed"):
        f = ROOT / f"data/scores/{m}_float32_{v}.parquet"
        if not f.exists():
            break
        rows = pd.read_parquet(f).to_dict("records")
        for r in rows:
            r["logprobs"] = json.loads(r["logprobs"])
        pair.append(model_signals(rows, table))
    if len(pair) == 2:
        var[m] = pair[0].merge(pair[1][["id", "choice"]], on="id", suffixes=("", "_rev"))
if var:
    edges, labels = [0, 0.6, 0.8, 0.9, 0.99, 1.0001], ["<.6", ".6–.8", ".8–.9", ".9–.99", "≥.99"]
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.05), sharey=True)
    for ax, m in zip(axes, MODELS):
        d = var[m]
        band = pd.cut(d["p_chosen"], edges, right=False, labels=labels)
        xs = np.arange(len(labels))
        share = band.value_counts(normalize=True).reindex(labels).fillna(0).to_numpy()
        acc = d.groupby(band, observed=False)["correct"].mean().reindex(labels).to_numpy()
        same = (d["choice"] == d["choice_rev"]).groupby(band, observed=False).mean().reindex(labels).to_numpy()
        ax.bar(xs, share, width=0.7, color=MODEL_COLORS[m], alpha=0.22, label="share of answers")
        ax.plot(xs, acc, "o", color=MODEL_COLORS[m], ms=4, mec="white", mew=0.6, label="accuracy")
        ax.plot(xs, same, "s", mfc="white", mec=MODEL_COLORS[m], mew=1.0, ms=3.6, label="same answer, options reversed")
        ax.set_xticks(xs, labels, fontsize=6)
        ax.set_title(MODELS[m], fontsize=7.5, color=INK)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("stated confidence", fontsize=7)
    axes[0].set_ylabel("share", fontsize=7)
    axes[0].legend(frameon=False, fontsize=5.4, loc="upper left", handlelength=1.2, borderaxespad=0.1)
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(OUT / "confidence_stability.pdf", bbox_inches="tight")
    fig.savefig(OUT / "confidence_stability.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

for (m, kind, a), e in sorted(points.items()):
    print(f"{m:12s} {kind:15s} α={a:.2f}: coverage {e['coverage']:.3f} risk {e['risk']:.3f}")
print(f"wrote {OUT}")

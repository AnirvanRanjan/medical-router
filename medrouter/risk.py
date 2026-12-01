"""Selective risk control: certify that questions answered locally are wrong at most alpha of the time.

Keep question i local iff score_i <= tau (score = how risky; higher = escalate). For a threshold tau
fixed in advance, the calibration questions it keeps are an i.i.d. sample from "questions this router
keeps", so

    H0(tau):  P(wrong | kept) > alpha

can be tested on the kept questions alone. We use the Waudby-Smith--Ramdas betting martingale on the
0/1 error indicators, K_t = prod (1 - nu_t (w_t - alpha)): wealth grows on correct answers and shrinks
on wrong ones. As in the major project (T60), the terminal wealth over each of M fixed orderings is an
e-value, their mean is an e-value, and p = min(1, 1/mean) is valid with no seed to choose.

Thresholds are tested in a fixed sequence (Learn-then-Test) from the most cautious to the most
permissive, and tau* is the last one rejected. The sequence starts at a threshold that keeps a small
share of questions (`start`, 5% by default on the router-train scores): thresholds that keep a
handful of questions can never gather enough evidence, and a fixed sequence that opened with them
would stop at once. If even the first is not rejected, nothing is kept: when the evidence is too
thin, every question is escalated.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


NU_MAX = 0.5   # cap on the bet size: one wrong answer then costs at most ~45% of the wealth (1.0 made
               # a single early error wipe out 90% of it and cost a lot of power in simulation)


def threshold_grid(reference_scores, n: int = 400, start: float = 0.05) -> np.ndarray:
    """Candidate taus fixed in advance from other data (the router-train split), ascending:
    the `start` .. 100% quantiles of the reference scores."""
    r = np.asarray(reference_scores, float)
    return np.unique(np.quantile(r, np.linspace(start, 1.0, n + 1)))


def start_from_train(train_scores, train_wrong, alpha: float, floor: float = 0.05) -> float:
    """Where the fixed sequence should start, chosen on the ROUTER-TRAIN split (never on cal): the
    largest coverage at which the train risk is still at most alpha / 2, and at least `floor`.
    Starting where there is already plenty of evidence is what gives the sequence its power; doing
    it on independent data keeps the guarantee intact. Use out-of-fold scores for learned routers."""
    cov, r = risk_coverage(train_scores, train_wrong)
    ok = np.flatnonzero(r <= alpha / 2)
    return float(max(floor, cov[ok.max()] if len(ok) else floor))


def wsr_avg_pvalue(wrong, alpha: float, delta: float = 0.05, M: int = 50) -> float:
    """Seed-free WSR p-value for H0: mean(wrong) > alpha, from the 0/1 errors of the kept questions."""
    w = np.asarray(wrong, float)
    n = len(w)
    if n == 0:
        return 1.0
    perms = np.stack([np.random.default_rng(m).permutation(n) for m in range(M)])
    x = w[perms]                                                   # M x n
    t = np.arange(1, n + 1, dtype=float)
    mu = (np.cumsum(x, axis=1) + alpha) / (1 + t)
    s2 = (np.cumsum((x - mu) ** 2, axis=1) + 0.25) / (1 + t)
    s2 = np.concatenate([np.full((M, 1), 0.25), s2[:, :-1]], axis=1)   # predictable: uses data before t
    nu = np.minimum(np.sqrt(2 * np.log(1 / delta) / (n * s2)), NU_MAX)
    log_k = np.sum(np.log1p(-nu * (x - alpha)), axis=1)            # factor >= alpha > 0
    return float(min(1.0, 1.0 / max(np.exp(log_k).mean(), 1e-300)))


def wsr_avg_pvalues(scores, wrong, taus, alpha: float, delta: float = 0.05, M: int = 50) -> np.ndarray:
    """One p-value per tau for H0(tau): P(wrong | score <= tau) > alpha."""
    scores, wrong = np.asarray(scores, float), np.asarray(wrong, float)
    return np.array([wsr_avg_pvalue(wrong[scores <= t], alpha, delta, M) for t in np.asarray(taus, float)])


@dataclass
class Certificate:
    tau: float            # keep local iff score <= tau  (-inf: keep nothing)
    alpha: float
    delta: float
    n_cal: int
    cal_coverage: float   # share kept on cal
    cal_risk: float       # P(wrong | kept) on cal (nan if nothing kept)
    n_tested: int         # thresholds rejected before the first failure


def certify(scores, wrong, taus, alpha: float = 0.10, delta: float = 0.05, M: int = 50) -> Certificate:
    """Learn-then-Test on the calibration split: the most permissive tau with a valid guarantee."""
    scores, wrong = np.asarray(scores, float), np.asarray(wrong, float)
    taus = np.sort(np.asarray(taus, float))
    n_ok = 0                                                   # fixed sequence: stop at the first failure
    for t in taus:
        if wsr_avg_pvalue(wrong[scores <= t], alpha, delta, M) > delta:
            break
        n_ok += 1
    tau = float(taus[n_ok - 1]) if n_ok > 0 else -np.inf
    kept = scores <= tau
    return Certificate(tau=tau, alpha=alpha, delta=delta, n_cal=len(scores),
                       cal_coverage=float(kept.mean()) if len(kept) else 0.0,
                       cal_risk=float(wrong[kept].mean()) if kept.any() else float("nan"), n_tested=n_ok)


def certify_multistart(scores, wrong, grids, alpha: float = 0.10, delta: float = 0.05, M: int = 50) -> Certificate:
    """Several fixed sequences, each with its own starting threshold, each run at delta / K
    (Bonferroni over the K sequences); keep the most permissive tau any of them reaches. One unlucky
    first test then no longer forfeits everything: a more cautious start can still certify."""
    grids = [np.asarray(g, float) for g in grids]
    certs = [certify(scores, wrong, g, alpha, delta / len(grids), M) for g in grids]
    return max(certs, key=lambda c: c.tau)


STARTS = 3   # fixed sequences per certificate, each at delta / STARTS (see certify_multistart)


def start_grids(train_scores, train_wrong, alpha: float, n: int = 400, starts: int = STARTS) -> list[np.ndarray]:
    """Threshold grids for `starts` fixed sequences, all set from the ROUTER-TRAIN split: the first
    starts where `start_from_train` says, the others at 2/3 and 1/3 of that coverage (at least 5%)."""
    c0 = start_from_train(train_scores, train_wrong, alpha)
    fracs = [1.0, 2 / 3, 1 / 3][:starts] if starts <= 3 else list(np.linspace(1.0, 1 / starts, starts))
    cov = sorted({max(0.05, round(c0 * f, 4)) for f in fracs}, reverse=True)
    return [threshold_grid(train_scores, n, c) for c in cov]


def certify_from_train(train_scores, train_wrong, cal_scores, cal_wrong, alpha: float = 0.10, delta: float = 0.05,
                       M: int = 50, starts: int = STARTS, n: int = 400) -> Certificate:
    """The certificate used throughout: grids from the router-train split, multi-start Learn-then-Test
    on the calibration split (starts = 1 is the plain single fixed sequence)."""
    return certify_multistart(cal_scores, cal_wrong, start_grids(train_scores, train_wrong, alpha, n, starts),
                              alpha, delta, M)


def certify_by_group(scores, wrong, groups, taus, alpha=0.10, delta=0.05, M=50,
                     simultaneous: bool = True) -> dict[str, Certificate]:
    """One certificate per group; with `simultaneous`, each at delta / G so all hold at once."""
    """`taus` is one grid for all groups, or a dict group -> grid (e.g. each started from that group's
    router-train questions)."""
    groups = np.asarray(groups)
    names = sorted(set(groups.tolist()))
    d = delta / len(names) if simultaneous else delta
    grid = (lambda g: taus.get(g, taus.get("*"))) if isinstance(taus, dict) else (lambda g: taus)
    def one(g):
        sc, wr, gr = np.asarray(scores)[groups == g], np.asarray(wrong)[groups == g], grid(g)
        if isinstance(gr, list):                   # several grids: multi-start within the group
            return certify_multistart(sc, wr, gr, alpha, d, M)
        return certify(sc, wr, gr, alpha, d, M)
    return {g: one(g) for g in names}


def wilson(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def evaluate(scores, wrong, tau) -> dict:
    """Coverage and selective risk at a frozen tau (read the test split once)."""
    scores, wrong = np.asarray(scores, float), np.asarray(wrong, float)
    kept = scores <= tau
    k, n = int(kept.sum()), len(scores)
    errs = int(wrong[kept].sum())
    lo, hi = wilson(errs, k)
    return {"n": n, "kept": k, "coverage": k / n if n else float("nan"),
            "risk": errs / k if k else float("nan"), "risk_lo": lo, "risk_hi": hi, "errors_kept": errs}


def risk_coverage(scores, wrong) -> tuple[np.ndarray, np.ndarray]:
    """Selective risk at every coverage level (keep the k least risky), k = 1..n."""
    order = np.argsort(np.asarray(scores, float), kind="stable")
    w = np.asarray(wrong, float)[order]
    k = np.arange(1, len(w) + 1)
    return k / len(w), np.cumsum(w) / k

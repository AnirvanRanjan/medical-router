"""Risk scores: how likely is the answering model to be wrong on this question? Higher = escalate."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from medrouter.data import TASKS

DATASETS = ("medqa", "medmcqa", "pubmedqa")
OWN = ("p_chosen", "margin", "entropy")
SECOND = ("p_chosen_2nd", "margin_2nd", "entropy_2nd", "agree", "p_2nd_on_choice")
ROUTERS = ("confidence", "learned", "learned+second")
# a rule anyone could write down: questions where the two models agree come first, by confidence;
# every disagreement ranks after every agreement. Needs no training.
BASELINES = ("agree+confidence",)


def features(df: pd.DataFrame, second: bool) -> np.ndarray:
    """Model signals + what kind of question it is. `df` = signals joined with the question table."""
    cols = [df[c].to_numpy(float) for c in OWN]
    cols.append(np.log1p(df["question"].str.len().to_numpy(float) + df["context"].str.len().to_numpy(float)))
    cols += [(df["dataset"] == d).to_numpy(float) for d in DATASETS]
    cols += [(df["task"] == t).to_numpy(float) for t in TASKS]
    cols += [df[c].astype(float).to_numpy() for c in ("negated", "numeric", "multi")]
    if second:
        cols += [df[c].to_numpy(float) for c in SECOND]
    return np.column_stack(cols)


class RiskRouter:
    """Score = P(wrong). `confidence` needs no training; the learned ones fit on the router-train split."""

    def __init__(self, kind: str, seed: int = 0):
        if kind not in ROUTERS + BASELINES:
            raise ValueError(f"kind must be one of {ROUTERS + BASELINES}")
        self.kind = kind
        self.model = None if kind in ("confidence",) + BASELINES else HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=seed)

    def fit(self, df: pd.DataFrame) -> "RiskRouter":
        """Fit on the router-train split, and keep out-of-fold scores for it (`self.oof`), so the
        threshold grid and the start of the test sequence are set from honest scores."""
        if self.model is None:
            self.oof = self.score(df)
            return self
        X, y = features(df, self.kind == "learned+second"), 1 - df["correct"].to_numpy(int)
        folds = min(5, max(2, int(min(np.bincount(y, minlength=2)))))
        self.oof = cross_val_predict(clone(self.model), X, y, cv=StratifiedKFold(folds, shuffle=True, random_state=0),
                                     method="predict_proba")[:, 1]
        self.model.fit(X, y)
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        if self.kind == "agree+confidence":
            return (1.0 - df["p_chosen"].to_numpy(float)) + (1.0 - df["agree"].to_numpy(float))
        if self.model is None:
            return 1.0 - df["p_chosen"].to_numpy(float)
        return self.model.predict_proba(features(df, self.kind == "learned+second"))[:, 1]

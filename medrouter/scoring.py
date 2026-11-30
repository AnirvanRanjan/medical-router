"""Score every question with a small model: next-token log-probabilities of the option letters.

One forward pass per question, no sampling, so results are deterministic and cheap (~1 s per
question on an M1/M2). Results are cached in SQLite keyed by (model, prompt), so a run can be
stopped and resumed, and re-running with the same prompt costs nothing.

Backends:
    MLXScorer   Apple Silicon. Loads with mlx-lm; falls back to mlx-vlm for multimodal checkpoints
                such as MedGemma (`mlx-community/medgemma-4b-it-4bit` was converted with mlx-vlm).
    FakeScorer  No model; for tests and for checking the pipeline anywhere.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

MODELS = {
    "qwen3.5-4b": "mlx-community/Qwen3.5-4B-MLX-4bit",
    "medgemma-4b": "mlx-community/medgemma-4b-it-4bit",
}


class ScoreCache:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.execute("CREATE TABLE IF NOT EXISTS scores (key TEXT PRIMARY KEY, model TEXT, logprobs TEXT, ms REAL)")
        self.db.commit()

    @staticmethod
    def key(model: str, prompt: str) -> str:
        return hashlib.sha256(f"{model}\x00{prompt}".encode()).hexdigest()

    def get(self, model: str, prompt: str) -> dict[str, float] | None:
        row = self.db.execute("SELECT logprobs FROM scores WHERE key = ?", (self.key(model, prompt),)).fetchone()
        return json.loads(row[0]) if row else None

    def ms(self, model: str, prompt: str) -> float | None:
        row = self.db.execute("SELECT ms FROM scores WHERE key = ?", (self.key(model, prompt),)).fetchone()
        return float(row[0]) if row and row[0] is not None else None

    def put(self, model: str, prompt: str, logprobs: dict[str, float], ms: float) -> None:
        self.db.execute("INSERT OR REPLACE INTO scores VALUES (?, ?, ?, ?)",
                        (self.key(model, prompt), model, json.dumps(logprobs), ms))
        self.db.commit()


class MLXScorer:
    """Option-letter log-probabilities from an MLX model (chat template applied, thinking off)."""

    def __init__(self, name: str, path: str | None = None):
        self.name = name
        self.path = path or MODELS[name]
        self._model = None
        self._tok = None
        self.backend = None

    def _load(self):
        if self._model is not None:
            return
        try:
            import mlx.core as mx
            limit = int(2 * 1024**3)            # cap MLX's buffer cache (the major project's T47 lesson)
            setter = getattr(mx, "set_cache_limit", None) or getattr(getattr(mx, "metal", None), "set_cache_limit", None)
            if setter:
                setter(limit)
        except ImportError as e:
            raise ImportError("MLX is needed (Apple Silicon): pip3 install mlx-lm mlx-vlm") from e
        errors = []
        try:
            from mlx_lm import load
            self._model, self._tok = load(self.path)
            self.backend = "mlx-lm"
            return
        except Exception as e:                    # noqa: BLE001  multimodal checkpoints fail here
            errors.append(f"mlx-lm: {type(e).__name__}: {e}")
        try:
            from mlx_vlm import load
            model, processor = load(self.path)
            self._model = model
            self._tok = getattr(processor, "tokenizer", processor)
            self.backend = "mlx-vlm"
        except Exception as e:                    # noqa: BLE001
            errors.append(f"mlx-vlm: {type(e).__name__}: {e}")
            raise RuntimeError(f"could not load {self.path}:\n  " + "\n  ".join(errors)) from e

    def _format(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        try:
            return self._tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False)
        except TypeError:
            return self._tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    def _ids(self, text: str, special: bool) -> list[int]:
        try:
            ids = self._tok.encode(text, add_special_tokens=special)
        except TypeError:
            ids = self._tok.encode(text)
        return list(ids.tolist() if hasattr(ids, "tolist") else ids)

    def _last_logits(self, ids: list[int]) -> np.ndarray:
        import mlx.core as mx

        x = mx.array([ids])
        if self.backend == "mlx-vlm":
            lm = getattr(self._model, "language_model", self._model)
            out = lm(x)
        else:
            out = self._model(x)
        out = getattr(out, "logits", out)
        last = out[0, -1] if out.ndim == 3 else out[-1]
        last = last.astype(mx.float32)
        mx.eval(last)
        return np.array(last, dtype=np.float64)

    def option_logprobs(self, prompt: str, letters: Iterable[str]) -> dict[str, float]:
        self._load()
        text = self._format(prompt)
        # the chat template already contains the BOS token; do not add a second one
        logits = self._last_logits(self._ids(text, special=False))
        m = logits.max()
        logp = logits - m - np.log(np.exp(logits - m).sum())
        out = {}
        for L in letters:
            cands = [self._ids(L, False), self._ids(" " + L, False)]
            out[L] = float(max(logp[c[-1]] for c in cands if c))
        return out


class FakeScorer:
    """Deterministic stand-in. With `truth` (id -> answer letter) it is right with probability
    `skill` and more confident when right, so the pipeline has realistic signals to work on."""

    def __init__(self, name: str = "fake", truth: dict[str, str] | None = None, skill: float = 0.7, seed: int = 0):
        self.name = name
        self.truth = truth or {}
        self.skill = skill
        self.seed = seed
        self.backend = "fake"

    def option_logprobs(self, prompt: str, letters: Iterable[str], qid: str | None = None) -> dict[str, float]:
        letters = list(letters)
        h = int(hashlib.sha256(f"{self.name}{self.seed}{qid or prompt}".encode()).hexdigest()[:12], 16)
        rng = np.random.default_rng(h)
        gold = self.truth.get(qid or "", letters[h % len(letters)])
        right = rng.random() < self.skill
        pick = gold if right else rng.choice([x for x in letters if x != gold])
        conf = rng.uniform(0.55, 0.99) if right else rng.uniform(0.3, 0.95)
        rest = (1 - conf) * rng.dirichlet(np.ones(len(letters) - 1))
        probs = dict(zip([x for x in letters if x != pick], rest))
        probs[pick] = conf
        return {k: float(np.log(max(probs[k], 1e-9))) for k in letters}


def score_table(df, scorer, cache: ScoreCache, prompt_fn: Callable, *, limit: int | None = None,
                progress_every: int = 50, log=print) -> list[dict]:
    """Score every row of `df` (resumable). Returns [{id, model, logprobs, ms}] in row order
    (`ms`: how long the forward pass took when it was computed, cached or not)."""
    rows = df if limit is None else df.head(limit)
    if hasattr(scorer, "_load"):
        scorer._load()            # load (and download) the model before any timing starts
    out, done, t_start = [], 0, time.perf_counter()
    for r in rows.itertuples(index=False):
        prompt = prompt_fn(r.question, r.options, r.context)
        lp = cache.get(scorer.name, prompt)
        if lp is None:
            t0 = time.perf_counter()
            if isinstance(scorer, FakeScorer):
                lp = scorer.option_logprobs(prompt, list(r.options), qid=r.id)
            else:
                lp = scorer.option_logprobs(prompt, list(r.options))
            cache.put(scorer.name, prompt, lp, (time.perf_counter() - t0) * 1000)
            done += 1
            if done % progress_every == 0:
                rate = done / (time.perf_counter() - t_start)
                left = (len(rows) - len(out) - 1) / max(rate, 1e-9)
                log(f"  {scorer.name}: {len(out) + 1}/{len(rows)}  ({rate:.2f} q/s, ~{left / 60:.0f} min left)")
        out.append({"id": r.id, "model": scorer.name, "logprobs": lp, "ms": cache.ms(scorer.name, prompt)})
    return out

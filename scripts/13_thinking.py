#!/usr/bin/env python3
"""Thinking mode: let Qwen3.5-4B reason first, then read its answer exactly as in the main runs.

Two steps, run as separate processes so the generator's GPU memory is free for the scorer:

    python3 scripts/13_thinking.py generate --model qwen3.5-4b            # reasoning traces (vLLM, or --engine hf)
    python3 scripts/13_thinking.py score    --model qwen3.5-4b            # option-letter probabilities after them

1. generate: the chat template with thinking ON; the model writes its reasoning until it closes it with
   </think> or reaches --max-tokens (then the reasoning is cut there and closed for it; `truncated`).
   Sampling as Qwen recommends for thinking mode (temperature 0.6, top-p 0.95, top-k 20), one sample per
   question with a fixed per-question seed. Traces are cached (data/cache/thinking.sqlite), so a stopped
   run resumes.
2. score: one forward pass over  prompt + reasoning + "</think>\\n\\n"  and the option letters' next-token
   log-probabilities, the same read-out position as the main (thinking off) runs, whose template inserts
   an empty "<think>\\n\\n</think>\\n\\n"; and once more after an extra "Answer:", in case the model starts
   its reply with words after reasoning. The read-out with the higher letter mass is used (both kept).

Variants: original and reversed option order (for the order gate); tables: the main table (all splits:
the routers train on the train split) and the held-out table. Outputs, in data/scores/:
    <model>_<dtype>_thinking[_reversed][_holdout].parquet   same columns as 03_score.py + think_tokens,
                                                            truncated, gen_sec
    <model>_<dtype>_thinking[...]_traces.parquet            the reasoning text itself
"""
import argparse
import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from medrouter.data import load_table  # noqa: E402
from medrouter.prompts import build_prompt  # noqa: E402
from medrouter.scoring import HF_MODELS, HFScorer, letter_logprobs  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("step", choices=("generate", "score"))
ap.add_argument("--model", default="qwen3.5-4b", choices=("qwen3.5-4b",),
                help="only Qwen has a thinking mode (MedGemma does not)")
ap.add_argument("--path", default=None)
ap.add_argument("--table", type=Path, default=Path("data/questions.parquet"))
ap.add_argument("--suffix", default="", help="e.g. _holdout with --table data/questions_holdout.parquet")
ap.add_argument("--variant", choices=("original", "reversed"), default="original")
ap.add_argument("--eval-only", action="store_true", help="only the cal and test questions")
ap.add_argument("--limit", type=int, default=None, help="first N questions per dataset and split (pilot)")
ap.add_argument("--engine", choices=("vllm", "hf"), default="vllm", help="generate: vllm (fast) or hf (fallback)")
ap.add_argument("--max-tokens", type=int, default=4096, help="reasoning budget per question")
ap.add_argument("--greedy", action="store_true", help="greedy decoding instead of Qwen's thinking-mode sampling")
ap.add_argument("--batch", type=int, default=512, help="questions per generation batch (progress is saved per batch)")
ap.add_argument("--dtype", default="bfloat16")
ap.add_argument("--device", default=None)
ap.add_argument("--cache", type=Path, default=Path("data/cache/thinking.sqlite"))
ap.add_argument("--out-dir", type=Path, default=Path("data/scores"))
a = ap.parse_args()

SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
SETTINGS = f"max{a.max_tokens}-{'greedy' if a.greedy else 't0.6p0.95k20'}"
CLOSE = "</think>"

# ---- the questions (same variant handling as 03_score.py) -------------------------------------------
df = load_table(a.table)
if a.eval_only:
    df = df[df["split"].isin(["cal", "test"])].reset_index(drop=True)
back = None
if a.variant == "reversed":
    back, new_opts = {}, []
    for qid, o in zip(df["id"], df["options"]):
        letters = list(o)
        order = letters[::-1]
        new_opts.append(dict(zip(letters, [o[x] for x in order])))
        back[qid] = dict(zip(letters, order))            # shown letter -> original letter
    df = df.assign(options=new_opts)
if a.limit:
    df = df.groupby(["dataset", "split"], group_keys=False).head(a.limit).reset_index(drop=True)
prompts = [build_prompt(q, o, c) for q, o, c in zip(df["question"], df["options"], df["context"])]
path = a.path or HF_MODELS[a.model]

from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(path)


def head(prompt: str) -> str:
    """Chat template with thinking on: ends in '<|im_start|>assistant\\n<think>\\n'."""
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=True)


# ---- trace cache ---------------------------------------------------------------------------------------
a.cache.parent.mkdir(parents=True, exist_ok=True)
db = sqlite3.connect(a.cache)
db.execute("CREATE TABLE IF NOT EXISTS traces (key TEXT PRIMARY KEY, text TEXT, n_tokens INT, truncated INT, sec REAL)")


def key(prompt: str) -> str:
    return hashlib.sha256(f"{a.model}\x00{SETTINGS}\x00{prompt}".encode()).hexdigest()


def get(prompt: str):
    return db.execute("SELECT text, n_tokens, truncated, sec FROM traces WHERE key = ?", (key(prompt),)).fetchone()


def seed_of(prompt: str) -> int:
    return int(hashlib.sha256(prompt.encode()).hexdigest()[:8], 16)


tag = f"{a.model}{'_pilot' if a.limit else ''}_{a.dtype}_thinking{'_reversed' if a.variant == 'reversed' else ''}{a.suffix}"

if a.step == "generate":
    todo = [p for p in dict.fromkeys(prompts) if get(p) is None]
    print(f"{len(prompts)} questions, {len(todo)} still to generate ({a.engine}, {SETTINGS})", flush=True)
    if todo:
        if a.engine == "vllm":
            from vllm import LLM, SamplingParams
            n_max = max(len(tok.encode(head(p))) for p in todo) + a.max_tokens + 16
            kw = dict(model=path, dtype=a.dtype, max_model_len=n_max, gpu_memory_utilization=0.88, seed=0)
            try:
                llm = LLM(**kw, limit_mm_per_prompt={"image": 0, "video": 0})   # text only: skip vision memory
            except Exception as e:                                               # noqa: BLE001
                print(f"(text-only vLLM option refused: {type(e).__name__}; loading normally)")
                llm = LLM(**kw)

            def run(batch):
                sps = [SamplingParams(max_tokens=a.max_tokens, stop=[CLOSE], seed=seed_of(p),
                                      **({"temperature": 0.0} if a.greedy else SAMPLING)) for p in batch]
                t0 = time.perf_counter()
                outs = llm.generate([head(p) for p in batch], sps, use_tqdm=False)
                sec = (time.perf_counter() - t0) / len(batch)
                return [(o.outputs[0].text, len(o.outputs[0].token_ids), int(o.outputs[0].finish_reason == "length"), sec)
                        for o in outs]
        else:                                          # plain transformers generate, left-padded batches
            import torch
            sc = HFScorer(a.model, path, a.device, a.dtype)
            sc._load()
            model, dev = sc._model, sc._model.device
            tok.padding_side = "left"
            stop_id = tok.convert_tokens_to_ids(CLOSE)

            def run(batch):
                enc = tok([head(p) for p in batch], return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
                torch.manual_seed(seed_of(batch[0]))
                gen_kw = {"do_sample": False} if a.greedy else {"do_sample": True, **SAMPLING}
                t0 = time.perf_counter()
                with torch.inference_mode():
                    out = model.generate(**enc, max_new_tokens=a.max_tokens, eos_token_id=[stop_id, tok.eos_token_id],
                                         pad_token_id=tok.pad_token_id or tok.eos_token_id, **gen_kw)
                sec = (time.perf_counter() - t0) / len(batch)
                res = []
                for row in out[:, enc["input_ids"].shape[1]:].tolist():
                    ids = [t for t in row if t != (tok.pad_token_id or tok.eos_token_id)]
                    closed = stop_id in ids
                    ids = ids[:ids.index(stop_id)] if closed else ids
                    res.append((tok.decode(ids, skip_special_tokens=False), len(ids), int(not closed), sec))
                return res

        t_start, done = time.perf_counter(), 0
        for i in range(0, len(todo), a.batch):
            batch = todo[i:i + a.batch]
            for p, (text, n, trunc, sec) in zip(batch, run(batch)):
                db.execute("INSERT OR REPLACE INTO traces VALUES (?, ?, ?, ?, ?)", (key(p), text, n, trunc, sec))
            db.commit()
            done += len(batch)
            rate = done / (time.perf_counter() - t_start)
            print(f"  {done}/{len(todo)}  ({rate:.2f} q/s, ~{(len(todo) - done) / max(rate, 1e-9) / 60:.0f} min left)", flush=True)
    rows = [get(p) for p in prompts]
    n_tok = pd.Series([r[1] for r in rows])
    print(f"reasoning tokens: median {n_tok.median():.0f}, 90th percentile {n_tok.quantile(.9):.0f}, "
          f"cut at the budget {sum(r[2] for r in rows) / len(rows):.1%}")
    sys.exit(0)

# ---- score: option-letter log-probabilities after the reasoning --------------------------------------
missing = sum(get(p) is None for p in prompts)
if missing:
    sys.exit(f"{missing} questions have no reasoning trace yet: run the generate step first")
sc = HFScorer(a.model, path, a.device, a.dtype)
sc._load()
import torch  # noqa: E402

dev = sc._model.device if sc.device == "auto" else sc.device
# two read-outs: right after </think> (as in the main runs), and after an extra "Answer:" in case the model,
# having reasoned, starts its reply with words instead of the letter. The one with the higher letter mass
# is used (logprobs); both are kept.
READOUTS = {"plain": "", "cued": "Answer:"}
out, traces = [], []
t_start = time.perf_counter()
for i, (qid, o, p) in enumerate(zip(df["id"], df["options"], prompts)):
    text, n, trunc, gsec = get(p)
    full = head(p) + text.rstrip() + "\n" + CLOSE + "\n\n"      # cut traces are closed here too
    t0 = time.perf_counter()
    lps = {}
    for name, cue in READOUTS.items():
        ids = torch.tensor([sc._encode(full + cue)], device=dev)
        with torch.inference_mode():
            try:
                logits = sc._model(input_ids=ids, logits_to_keep=1).logits
            except TypeError:
                logits = sc._model(input_ids=ids).logits
            logp = torch.log_softmax(logits[0, -1].float(), dim=-1).cpu().numpy()
        lp = letter_logprobs(logp, sc._encode, list(o))
        if back is not None:
            lp = {back[qid][k]: v for k, v in lp.items()}
        lps[name] = lp
    out.append({"id": qid, "model": a.model, "logprobs": json.dumps(lps["plain"]),
                "logprobs_cued": json.dumps(lps["cued"]), "ms": (time.perf_counter() - t0) * 1000 / len(READOUTS),
                "think_tokens": n, "truncated": bool(trunc), "gen_sec": gsec})
    traces.append({"id": qid, "trace": text})
    if (i + 1) % 500 == 0:
        print(f"  scored {i + 1}/{len(df)} ({(i + 1) / (time.perf_counter() - t_start):.1f} q/s)", flush=True)

from medrouter.signals import model_signals  # noqa: E402

orig = load_table(a.table).set_index("id").loc[df["id"]].reset_index()      # original options and key


def signals(col):
    return model_signals([{"id": r["id"], "model": r["model"], "logprobs": json.loads(r[col])} for r in out], orig)


mass = {c: float(signals(c)["letter_mass"].median()) for c in ("logprobs", "logprobs_cued")}
readout = "plain"
if mass["logprobs_cued"] > mass["logprobs"] + 0.02 and mass["logprobs"] < 0.95:
    readout = "cued"
    for r in out:
        r["logprobs"], r["logprobs_cued"] = r["logprobs_cued"], r["logprobs"]
    print("note: the model reasons, then starts with words: using the read-out after 'Answer:'")
print(f"letter mass, median: right after </think> {mass['logprobs']:.3f}; after 'Answer:' {mass['logprobs_cued']:.3f}"
      f" -> using {readout}")
a.out_dir.mkdir(parents=True, exist_ok=True)
res = pd.DataFrame(out).rename(columns={"logprobs_cued": "logprobs_other"})
res.to_parquet(a.out_dir / f"{tag}.parquet", index=False)
pd.DataFrame(traces).to_parquet(a.out_dir / f"{tag}_traces.parquet", index=False)
(a.out_dir / f"{tag}.json").write_text(json.dumps({
    "model": a.model, "path": path, "backend": f"{sc.backend} (read-out)", "engine": a.engine,
    "settings": SETTINGS, "readout": readout, "letter_mass_median": mass, "questions": len(res), "table": str(a.table), "variant": a.variant,
    "eval_only": a.eval_only, "think_tokens_median": float(res["think_tokens"].median()),
    "truncated_share": float(res["truncated"].mean()), "gen_sec_mean": float(res["gen_sec"].mean())}, indent=1))
print(f"wrote {a.out_dir / tag}.parquet ({len(res)} rows) and the traces")

sig = model_signals([{**r, "logprobs": json.loads(r["logprobs"])} for r in out], orig).merge(
    orig[["id", "dataset"]], on="id").merge(res[["id", "think_tokens", "truncated"]], on="id")
for ds, g in sig.groupby("dataset"):
    print(f"  {ds:9s} n={len(g):5d}  accuracy {g['correct'].mean():.1%}  mean p_chosen {g['p_chosen'].mean():.2f}  "
          f"letter mass {g['letter_mass'].median():.2f}  reasoning {g['think_tokens'].median():.0f} tokens  "
          f"cut {g['truncated'].mean():.1%}")
if sig["letter_mass"].median() < 0.5:
    sys.exit(f"WARNING: median letter mass {sig['letter_mass'].median():.3f} < 0.5: after its reasoning the model "
             "does not answer with a letter at the read-out position. Do not use this run.")

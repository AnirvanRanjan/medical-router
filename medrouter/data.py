"""Load MedQA, MedMCQA and PubMedQA into one table, tag each question, and make the splits.

One row per question:
    id, dataset, pool ("router_train" | "eval"), split ("train" | "cal" | "test"),
    question, context, options (dict letter -> text), answer (letter), group, task,
    negated, multi, numeric

`group` is the unit the group-conditional guarantee is checked on: the MedMCQA subject, the MedQA
USMLE step, or "PubMedQA". `task` says what the question asks (diagnosis, management, ...), tagged
from the stem with transparent rules (`tag_task`).
"""
from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

LETTERS = "ABCDEFGHIJ"
DATASETS = ("medqa", "medmcqa", "pubmedqa")
RAW = Path("data/raw")


# ------------------------------------------------------------------------------------------------
# tagging
# ------------------------------------------------------------------------------------------------

# Order matters: the first matching rule wins. Patterns are matched on the lower-cased stem, mostly
# on its last sentence, which is where exam questions say what they want.
TASK_RULES: list[tuple[str, str]] = [
    ("management", r"(next (best )?step|most appropriate (next step|management|treatment|therapy|pharmacotherapy|intervention|action)"
                   r"|treatment of choice|best (initial )?(treatment|management)|should be (given|administered|started)"
                   r"|management of|treated with|first[- ]line|initial (treatment|management))"),
    ("pharmacology", r"(drug of choice|mechanism of action|adverse (effect|event)|side effect|dose|dosage|toxicity of"
                     r"|contraindicated|drug interaction|which (of the following )?(drug|medication|agent))"),
    ("diagnosis", r"(most likely diagnosis|diagnosis is|diagnosed|which (of the following )?(condition|disease|disorder)"
                  r"|investigation of choice|best (initial )?(test|investigation)|most (appropriate|likely) (test|investigation)"
                  r"|confirm the diagnosis|diagnostic)"),
    ("mechanism", r"(most likely (cause|explanation|mechanism|underlying)|pathophysiology|pathogenesis|caused by"
                  r"|due to|mechanism|responsible for|etiology|aetiology)"),
]

NEGATION_UPPER = re.compile(r"\bNOT\b")
NEGATION_ANY = re.compile(r"\b(except|least (likely|common|appropriate)|false|incorrect|not true|not seen|not a feature)\b", re.I)
NUMERIC = re.compile(r"\b\d+(\.\d+)?\s?(mg|mcg|µg|g/dl|mg/dl|mmol|meq|iu|units?|ml|mm ?hg|%|/min|/mm3|bpm)\b", re.I)


def tag_task(question: str) -> str:
    q = " ".join(str(question).split()).lower()
    tail = q[-300:]
    for name, pat in TASK_RULES:
        if re.search(pat, tail):
            return name
    return "other"


def flags(question: str) -> dict:
    q = str(question)
    return {"negated": bool(NEGATION_UPPER.search(q) or NEGATION_ANY.search(q)),
            "numeric": bool(NUMERIC.search(q))}


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(text).lower()).split())


# ------------------------------------------------------------------------------------------------
# loaders: raw files -> list of dicts (dataset, source_split, id, question, context, options, answer, group, multi)
# ------------------------------------------------------------------------------------------------

def _read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def medqa_records(rows: Iterable[dict], source_split: str) -> list[dict]:
    """MedQA US 4-option rows. Accepts the original jsonl schema
    {question, options{A..D}, answer_idx, meta_info} and the HF '-hf' schema {sent1, ending0..3, label}."""
    out = []
    for i, r in enumerate(rows):
        if "options" in r:
            opts = {k: str(v) for k, v in sorted(r["options"].items())}
            ans = str(r.get("answer_idx") or "").strip()
            if ans not in opts:                       # fall back to matching the answer text
                ans = next((k for k, v in opts.items() if v.strip() == str(r.get("answer", "")).strip()), "")
            step = str(r.get("meta_info", "")).lower()
            q = r["question"]
            rid = r.get("id") or f"{source_split}-{i:05d}"
        else:
            opts = {LETTERS[j]: str(r[f"ending{j}"]) for j in range(4)}
            ans = LETTERS[int(r["label"])]
            step = ""
            q = (str(r.get("sent1", "")) + " " + str(r.get("sent2", ""))).strip()
            rid = r.get("id") or f"{source_split}-{i:05d}"
        group = "USMLE Step 1" if "1" in step else ("USMLE Step 2&3" if step else "USMLE")
        if ans not in opts:
            continue
        out.append({"dataset": "medqa", "source_split": source_split, "id": f"medqa/{rid}", "question": q,
                    "context": "", "options": opts, "answer": ans, "group": group, "multi": False})
    return out


def medmcqa_cop_base(cops: Iterable[int]) -> int:
    """MedMCQA's card disagrees with itself on whether `cop` is 0- or 1-based; read it off the data."""
    vals = set(int(c) for c in cops if c is not None and int(c) >= 0)
    if 4 in vals and 0 not in vals:
        return 1
    if 0 in vals and 4 not in vals:
        return 0
    raise ValueError(f"cannot tell whether MedMCQA cop is 0- or 1-based from values {sorted(vals)}")


def medmcqa_records(df: pd.DataFrame, source_split: str, base: int | None = None) -> list[dict]:
    df = df[df["cop"].notna() & (df["cop"].astype(int) >= 0)]
    base = medmcqa_cop_base(df["cop"]) if base is None else base
    out = []
    for r in df.itertuples(index=False):
        opts = {"A": r.opa, "B": r.opb, "C": r.opc, "D": r.opd}
        if any(v is None or str(v).strip() == "" for v in opts.values()):
            continue
        out.append({"dataset": "medmcqa", "source_split": source_split, "id": f"medmcqa/{r.id}",
                    "question": r.question, "context": "", "options": {k: str(v) for k, v in opts.items()},
                    "answer": LETTERS[int(r.cop) - base], "group": str(r.subject_name or "Unknown"),
                    "multi": str(getattr(r, "choice_type", "single")) == "multi"})
    return out


def pubmedqa_records(df: pd.DataFrame) -> list[dict]:
    """Expert-labelled PubMedQA, reasoning-required setting: the abstract (without its conclusion) is given."""
    out = []
    for r in df.itertuples(index=False):
        ctx = r.context
        parts = ctx.get("contexts") if isinstance(ctx, dict) else None
        context = " ".join(str(p) for p in (list(parts) if parts is not None else []))
        ans = {"yes": "A", "no": "B", "maybe": "C"}.get(str(r.final_decision).strip().lower())
        if ans is None:
            continue
        out.append({"dataset": "pubmedqa", "source_split": "labeled", "id": f"pubmedqa/{r.pubid}",
                    "question": r.question, "context": context,
                    "options": {"A": "yes", "B": "no", "C": "maybe"}, "answer": ans,
                    "group": "PubMedQA", "multi": False})
    return out


def load_raw(raw: Path = RAW) -> dict[str, list[dict]]:
    """Read what scripts/01_download.py saved. Returns {"medqa_train", "medqa_test", "medmcqa_train",
    "medmcqa_validation", "pubmedqa"}."""
    raw = Path(raw)

    def one(pattern: str) -> Path:
        hits = sorted(raw.glob(pattern))
        if not hits:
            raise FileNotFoundError(f"no file matching {raw / pattern}: run scripts/01_download.py")
        return hits[0]

    def parquet(pattern: str) -> pd.DataFrame:
        hits = sorted(raw.glob(pattern))
        if not hits:
            raise FileNotFoundError(f"no file matching {raw / pattern}: run scripts/01_download.py")
        return pd.concat([pd.read_parquet(h) for h in hits], ignore_index=True)

    mm_train, mm_val = parquet("medmcqa/**/train-*.parquet"), parquet("medmcqa/**/validation-*.parquet")
    base = medmcqa_cop_base(pd.concat([mm_train["cop"], mm_val["cop"]]))
    return {
        "medqa_train": medqa_records(_read_jsonl(one("medqa/**/*train*.jsonl")), "train"),
        "medqa_test": medqa_records(_read_jsonl(one("medqa/**/*test*.jsonl")), "test"),
        "medmcqa_train": medmcqa_records(mm_train, "train", base),
        "medmcqa_validation": medmcqa_records(mm_val, "validation", base),
        "pubmedqa": pubmedqa_records(parquet("pubmedqa/**/pqa_labeled/train-*.parquet")),
    }


# ------------------------------------------------------------------------------------------------
# splits
# ------------------------------------------------------------------------------------------------

def _stratified_half(df: pd.DataFrame, rng: np.random.Generator, frac: float = 0.5) -> np.ndarray:
    """Boolean mask: `frac` of each (dataset, group) stratum goes to the first part."""
    first = np.zeros(len(df), dtype=bool)
    for _, idx in df.groupby(["dataset", "group"], sort=True).indices.items():
        idx = np.array(sorted(idx))
        rng.shuffle(idx)
        first[idx[: int(round(frac * len(idx)))]] = True
    return first


def build_table(sources: dict[str, list[dict]], *, n_medqa_train: int = 1500, n_medmcqa_train: int = 3000,
                pubmedqa_train_frac: float = 0.4, seed: int = 7) -> pd.DataFrame:
    """Router-train pool + eval pool (split 50/50 into cal and test), tagged.

    * router_train: a sample of MedQA train and MedMCQA train (MedMCQA de-duplicated against its
      validation set by normalised question + options), and `pubmedqa_train_frac` of PubMedQA.
    * eval: MedQA test, MedMCQA validation, the rest of PubMedQA; then cal / test stratified by
      (dataset, group).
    """
    rng = np.random.default_rng(seed)

    def sample(rows: list[dict], n: int) -> list[dict]:
        if n >= len(rows):
            return list(rows)
        idx = rng.choice(len(rows), size=n, replace=False)
        return [rows[i] for i in sorted(idx)]

    val_keys = {_norm(r["question"]) + "|" + _norm(" ".join(r["options"].values()))
                for r in sources["medmcqa_validation"]}
    mm_train = [r for r in sources["medmcqa_train"]
                if _norm(r["question"]) + "|" + _norm(" ".join(r["options"].values())) not in val_keys]
    pub = list(sources["pubmedqa"])
    order = rng.permutation(len(pub))
    n_pub_train = int(round(pubmedqa_train_frac * len(pub)))
    pub_train = [pub[i] for i in sorted(order[:n_pub_train])]
    pub_eval = [pub[i] for i in sorted(order[n_pub_train:])]

    train = sample(sources["medqa_train"], n_medqa_train) + sample(mm_train, n_medmcqa_train) + pub_train
    evals = sources["medqa_test"] + sources["medmcqa_validation"] + pub_eval
    df = pd.DataFrame([{**r, "pool": "router_train"} for r in train] + [{**r, "pool": "eval"} for r in evals])
    df = df.drop_duplicates("id", keep="first").reset_index(drop=True)

    df["split"] = "train"
    ev = df.index[df["pool"] == "eval"]
    cal = _stratified_half(df.loc[ev].reset_index(drop=True), rng)
    df.loc[ev, "split"] = np.where(cal, "cal", "test")

    df["task"] = df["question"].map(tag_task)
    fl = df["question"].map(flags)
    df["negated"] = fl.map(lambda f: f["negated"])
    df["numeric"] = fl.map(lambda f: f["numeric"])
    df["n_options"] = df["options"].map(len)
    return df[["id", "dataset", "pool", "split", "group", "task", "negated", "numeric", "multi", "n_options",
               "question", "context", "options", "answer"]]


def save_table(df: pd.DataFrame, path: Path) -> None:
    out = df.copy()
    out["options"] = out["options"].map(json.dumps)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)


def load_table(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["options"] = df["options"].map(json.loads)
    return df

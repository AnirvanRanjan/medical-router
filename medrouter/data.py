"""Load MedQA, MedMCQA and PubMedQA into one table, tag each question, and make the splits.

One row per question:
    id, dataset, pool ("router_train" | "eval"), split ("train" | "cal" | "test"),
    question, context, options (dict letter -> text), answer (letter), group, domain, task,
    negated, multi, numeric

`group` is the MedMCQA subject, the MedQA USMLE step, or "PubMedQA". `domain` merges the groups into
8 larger ones (`DOMAINS`), the unit the group-conditional guarantee is certified on. `task` says what
the question asks (diagnosis, management, statistics, ..., "recall" for plain fact recall,
"research" for PubMedQA), tagged from the question sentence with transparent rules (`tag_task`).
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

# Order matters: the first matching rule wins. Patterns are matched on the lower-cased LAST SENTENCE
# of the stem, which is where exam questions say what they want (matching the whole vignette tagged
# questions by words in the case history). Specific phrasings come first, broad keywords last.
_MECH_STRICT = (r"most likely (underlying )?(cause|explanation|mechanism|etiology|aetiology)|underlying (cause|mechanism)"
                r"|pathophysiology|pathogenesis|best explains"
                r"|mechanism\b(?! of action)")
TASK_RULES: list[tuple[str, str]] = [
    ("statistics", r"(sensitivity|specificity|predictive value|odds ratio|relative risk|risk ratio|hazard ratio"
                   r"|confidence interval|p[- ]value|incidence|prevalence|study (design|model)|type of (study|bias)|\bbias\b"
                   r"|number needed to|mortality rate|standardi[sz]ed (mortality|rate)|probability|null hypothesis|statistic"
                   r"|cohort|case[- ]control|randomi[sz]ed|screening test|attributable risk|epidemic|endemic|herd immunity"
                   r"|sample size|study best|best study|this study)"),
    ("diagnosis", r"(most likely diagnosis|diagnosis is|next step in (the )?diagnosis|confirm (the )?diagnosis"
                  r"|investigation of choice|best (initial )?(test|investigation)|most (appropriate|likely|accurate|sensitive|specific)"
                  r" (diagnostic )?(test|investigation|study)|diagnostic|ruling out|rule out|the patient most likely has"
                  r"|which (of the following )?(condition|disease|disorder)|diagnos)"),
    ("management", r"(next (best )?step|step in (the )?management|most appropriate (next step|management|treatment|therapy"
                   r"|pharmacotherapy|intervention|action|response)|treatment of choice|best (initial )?(treatment|management)"
                   r"|should be (given|administered|started|treated|managed|added)|management of|managed (by|with)|treated (with|by)"
                   r"|first[- ]line|initial (treatment|management)|can be administered|is indicated|are indicated|indicated in"
                   r"|recommended|most likely to (prevent|improve|benefit)|prevent (further|recurrence)|survival benefit"
                   r"|surgery of choice|procedure of choice|appropriate (therapy|treatment)|treatment (for|of)|treat )"),
    ("mechanism", "(" + _MECH_STRICT + ")"),
    ("pharmacology", r"(drug of choice|mechanism of action|adverse (effect|event)|side effect|\bdose|dosage|toxicity"
                     r"|contraindicated|drug interaction|\b(drug|medication|agent|antibiotic|inhibitor|agonist|antagonist)s?\b"
                     r"|pharmacokinetic|half[- ]life|metaboli[sz]ed by)"),
    ("risk & complications", r"(risk factor|(at|greatest|highest|increased) risk|predispos|complication|prognos|associated with"
                             r"|seen in|most common(ly)?|commonest|occurs? in|sequela|predicts?\b|likely to develop)"),
    ("anatomy & localisation", r"(nerve|artery|arteries|vein\b|ligament|muscle|structure|lesion in|location|located"
                               r"|supplied by|innervat|drain(s|ed|age)\b|articulat|foramen|\bbone|injured|damaged|lobe\b)"),
    ("diagnosis", r"((finding|findings|feature|features|sign|signs) (is|are|would|will|most|of)"
                  r"|most likely (be )?(found|seen|present|observed)|characteristic of|pathognomonic|investigation)"),
    ("mechanism", r"(caused by|due to|responsible for|etiology|aetiology|explains|effects? (on|of)|downstream|function of"
                  r"|enzyme|deficien|secret|mediated|role of|how does|because)"),
]

TASKS: tuple[str, ...] = tuple(dict.fromkeys(name for name, _ in TASK_RULES)) + ("recall", "research")

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def _question_sentence(question: str) -> str:
    """The last sentence of the stem (two if the last is very short), lower-cased."""
    q = " ".join(str(question).split())
    parts = [p for p in _SENTENCE_END.split(q) if p.strip()]
    tail = parts[-1] if parts else q
    if len(tail) < 25 and len(parts) > 1:
        tail = parts[-2] + " " + tail
    return tail.lower()


# Coarse groups for the group-conditional guarantee: the 24 specialties are too small to certify on
# their own at delta / 24, so they are merged by where they sit in the curriculum (MBBS phases for
# MedMCQA, USMLE step for MedQA). The fine `group` is still reported.
DOMAINS: dict[str, str] = {
    **{g: "Basic sciences" for g in ("Anatomy", "Physiology", "Biochemistry")},
    **{g: "Para-clinical & public health" for g in ("Pathology", "Microbiology", "Pharmacology", "Forensic Medicine",
                                                     "Social & Preventive Medicine")},
    **{g: "Medicine & allied" for g in ("Medicine", "Pediatrics", "Psychiatry", "Skin", "Radiology", "Anaesthesia",
                                        "Unknown")},
    **{g: "Surgery, O&G & allied" for g in ("Surgery", "Orthopaedics", "ENT", "Ophthalmology", "Gynaecology & Obstetrics")},
    "Dental": "Dental", "USMLE Step 1": "USMLE Step 1", "USMLE Step 2&3": "USMLE Step 2&3", "USMLE": "USMLE",
    "PubMedQA": "PubMedQA",
}


def domain(group: str) -> str:
    return DOMAINS.get(str(group), "Medicine & allied")


NEGATION_UPPER = re.compile(r"\bNOT\b")
NEGATION_ANY = re.compile(r"\b(except|least (likely|common|appropriate)|false|incorrect|not true|not seen|not a feature)\b", re.I)
NUMERIC = re.compile(r"\b\d+(\.\d+)?\s?(mg|mcg|µg|g/dl|mg/dl|mmol|meq|iu|units?|ml|mm ?hg|%|/min|/mm3|bpm)\b", re.I)


def tag_task(question: str) -> str:
    tail = _question_sentence(question)
    for name, pat in TASK_RULES:
        if re.search(pat, tail):
            return name
    return "recall"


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

    return _tag(df)


COLUMNS = ["id", "dataset", "pool", "split", "group", "domain", "task", "negated", "numeric", "multi", "n_options",
           "question", "context", "options", "answer"]


def _tag(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["task"] = np.where(df["dataset"] == "pubmedqa", "research", df["question"].map(tag_task))
    df["domain"] = df["group"].map(domain)
    fl = df["question"].map(flags)
    df["negated"] = fl.map(lambda f: f["negated"])
    df["numeric"] = fl.map(lambda f: f["numeric"])
    df["n_options"] = df["options"].map(len)
    return df[COLUMNS]


def build_holdout(sources: dict[str, list[dict]], main: pd.DataFrame, *, n_medqa: int = 2500,
                  n_medmcqa: int = 2500, seed: int = 11) -> pd.DataFrame:
    """A fresh test set nobody has looked at: MedQA and MedMCQA TRAIN questions that are not in the main
    table (by id, and for MedMCQA also not duplicating any validation or main-table question by normalised
    text + options). Split "holdout"; scored once after every method choice is frozen. PubMedQA has no
    unused expert-labelled questions, so it is not included."""
    rng = np.random.default_rng(seed)
    key = lambda r: _norm(r["question"]) + "|" + _norm(" ".join(r["options"].values()))  # noqa: E731
    used_ids = set(main["id"])
    used_keys = {key(r) for r in main.to_dict("records")} | {key(r) for r in sources["medmcqa_validation"]}

    def pick(rows: list[dict], n: int) -> list[dict]:
        cand = [r for r in rows if r["id"] not in used_ids and key(r) not in used_keys]
        if not cand:
            return []
        idx = rng.choice(len(cand), size=min(n, len(cand)), replace=False)
        return [cand[i] for i in sorted(idx)]

    rows = pick(sources["medqa_train"], n_medqa) + pick(sources["medmcqa_train"], n_medmcqa)
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.DataFrame([{**r, "pool": "holdout", "split": "holdout"} for r in rows])
    return _tag(df.drop_duplicates("id").reset_index(drop=True))


def save_table(df: pd.DataFrame, path: Path) -> None:
    out = df.copy()
    out["options"] = out["options"].map(json.dumps)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)


def load_table(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["options"] = df["options"].map(json.loads)
    if "domain" not in df:                        # tables built before the merged groups existed
        df.insert(df.columns.get_loc("group") + 1, "domain", df["group"].map(domain))
    return df

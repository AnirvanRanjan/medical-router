#!/usr/bin/env python3
"""Download MedQA (US, 4 options), MedMCQA and expert-labelled PubMedQA into data/raw/.

    python3 scripts/01_download.py

Needs `huggingface_hub` and internet. Nothing downloaded here is committed (data/ is git-ignored).
Licences: MedQA CC BY 4.0 (GBaker mirror), MedMCQA Apache-2.0, PubMedQA MIT.
"""
from pathlib import Path

from huggingface_hub import snapshot_download

RAW = Path("data/raw")
SOURCES = {
    "medqa": ("GBaker/MedQA-USMLE-4-options", ["phrases_no_exclude_train.jsonl", "phrases_no_exclude_test.jsonl"]),
    "medmcqa": ("openlifescienceai/medmcqa", ["data/train-*", "data/validation-*"]),
    "pubmedqa": ("qiaojin/PubMedQA", ["pqa_labeled/*"]),
}

for name, (repo, patterns) in SOURCES.items():
    path = snapshot_download(repo_id=repo, repo_type="dataset", allow_patterns=patterns, local_dir=RAW / name)
    files = sorted(p for p in Path(path).rglob("*") if p.is_file() and not p.name.startswith("."))
    print(f"{name:9s} {repo}: " + ", ".join(f"{p.relative_to(path)} ({p.stat().st_size / 1e6:.1f} MB)" for p in files
                                            if p.suffix in (".jsonl", ".parquet")))

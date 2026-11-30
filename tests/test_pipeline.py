"""End to end on synthetic data in the real schemas: table -> fake scores -> report."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(*args, cwd):
    subprocess.run([sys.executable, *args], cwd=cwd, check=True, capture_output=True, text=True)


def test_end_to_end(tmp_path):
    run(str(ROOT / "scripts/make_synthetic.py"), str(tmp_path / "raw"), cwd=tmp_path)
    run(str(ROOT / "scripts/02_build_table.py"), "--raw", str(tmp_path / "raw"), "--out", str(tmp_path / "q.parquet"),
        cwd=tmp_path)
    for m in ("fake", "fake2"):
        run(str(ROOT / "scripts/03_score.py"), "--model", m, "--table", str(tmp_path / "q.parquet"),
            "--out-dir", str(tmp_path / "scores"), "--cache", str(tmp_path / "c.sqlite"), cwd=tmp_path)
    run(str(ROOT / "scripts/04_analyse.py"), "--table", str(tmp_path / "q.parquet"), "--scores", str(tmp_path / "scores"),
        "--out", str(tmp_path / "out"), "--M", "5", "--R", "3", cwd=tmp_path)
    rep = (tmp_path / "out/risk_report.md").read_text()
    res = json.loads((tmp_path / "out/results.json").read_text())
    assert "Confident-wrong answers" in rep and "Group-conditional guarantee" in rep
    assert set(res["by_model"]) == {"fake", "fake2"}
    assert (tmp_path / "out/figs/risk_coverage_fake.png").exists()


def test_scores_are_cached_and_resumable(tmp_path):
    from medrouter.data import build_table
    from medrouter.prompts import build_prompt
    from medrouter.scoring import FakeScorer, ScoreCache, score_table
    src = {k: [] for k in ("medqa_train", "medqa_test", "medmcqa_train", "medmcqa_validation", "pubmedqa")}
    src["medqa_test"] = [{"dataset": "medqa", "source_split": "test", "id": f"medqa/{i}", "question": f"q{i}",
                          "context": "", "options": {"A": "x", "B": "y"}, "answer": "A", "group": "g", "multi": False}
                         for i in range(10)]
    df = build_table(src)
    cache = ScoreCache(tmp_path / "c.sqlite")
    s = FakeScorer("f", dict(zip(df.id, df.answer)))
    first = score_table(df, s, cache, build_prompt)
    again = score_table(df, FakeScorer("f", {}, skill=0.0), cache, build_prompt)   # all from cache
    assert first == again

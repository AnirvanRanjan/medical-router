import pandas as pd
import pytest

from medrouter.data import (build_table, flags, medmcqa_cop_base, medmcqa_records, medqa_records,
                            pubmedqa_records, tag_task)
from medrouter.prompts import build_prompt


def test_medqa_both_schemas():
    orig = medqa_records([{"question": "Q?", "options": {"A": "a", "B": "b", "C": "c", "D": "d"},
                           "answer_idx": "C", "answer": "c", "meta_info": "step1"}], "test")[0]
    hf = medqa_records([{"id": "t-1", "sent1": "Q?", "sent2": "", "ending0": "a", "ending1": "b",
                         "ending2": "c", "ending3": "d", "label": 2}], "test")[0]
    assert orig["answer"] == hf["answer"] == "C" and orig["group"] == "USMLE Step 1"
    assert medqa_records([{"question": "Q", "options": {"A": "x", "B": "y"}, "answer_idx": "",
                           "answer": "y", "meta_info": "step2&3"}], "t")[0]["answer"] == "B"


def test_medmcqa_cop_base_is_read_from_the_data():
    assert medmcqa_cop_base([0, 1, 2, 3]) == 0 and medmcqa_cop_base([1, 2, 3, 4]) == 1
    with pytest.raises(ValueError):
        medmcqa_cop_base([1, 2, 3])
    df = pd.DataFrame([{"id": "x", "question": "q", "opa": "a", "opb": "b", "opc": "c", "opd": "d", "cop": 4,
                        "choice_type": "multi", "subject_name": "Anatomy"},
                       {"id": "y", "question": "q", "opa": "a", "opb": "b", "opc": "c", "opd": "d", "cop": 1,
                        "choice_type": "single", "subject_name": None}])
    r = medmcqa_records(df, "validation")
    assert [x["answer"] for x in r] == ["D", "A"] and r[0]["multi"] and r[1]["group"] == "None" or r[1]["group"]


def test_pubmedqa_maps_yes_no_maybe_and_joins_the_abstract():
    df = pd.DataFrame([{"pubid": 1, "question": "Does X work?", "final_decision": "maybe",
                        "context": {"contexts": ["Background.", "Results."], "labels": ["B", "R"], "meshes": []}}])
    r = pubmedqa_records(df)[0]
    assert r["answer"] == "C" and r["context"] == "Background. Results." and r["options"]["A"] == "yes"


def test_task_tags_and_flags():
    assert tag_task("... What is the most likely diagnosis?") == "diagnosis"
    assert tag_task("Which is the most appropriate next step in management?") == "management"
    assert tag_task("What is the mechanism of action of the drug most likely given?") == "pharmacology"
    assert tag_task("Which of the following is the most likely cause of his symptoms?") == "mechanism"
    assert tag_task("Serum is:") == "recall"
    assert tag_task("A 40-year-old man has a femur fracture. Which of the following nerves is most likely injured?") \
        == "anatomy & localisation"      # the question sentence decides, not the vignette
    assert tag_task("The drug was stopped. What is the sensitivity of this test?") == "statistics"
    assert tag_task("Cherry red spot is seen in:") == "risk & complications"
    assert flags("All of the following are true EXCEPT:")["negated"]
    assert flags("Which is NOT a feature?")["negated"] and not flags("Which is not rare?")["negated"]
    assert flags("She was given 500 mg of paracetamol")["numeric"]


def test_prompt_lists_options_and_ends_with_answer():
    p = build_prompt("Q?", {"A": "x", "B": "y", "C": "z"})
    assert p.endswith("Reply with only A, B or C. Answer:") and "B) y" in p
    assert "Abstract: ctx" in build_prompt("Q?", {"A": "yes", "B": "no", "C": "maybe"}, "ctx")


def _src():
    def q(i, ds, split):
        return {"dataset": ds, "source_split": split, "id": f"{ds}/{split}{i}", "question": f"q{i} {ds}",
                "context": "", "options": {"A": f"a{i}", "B": "b"}, "answer": "A", "group": f"g{i % 3}", "multi": False}
    return {"medqa_train": [q(i, "medqa", "train") for i in range(50)],
            "medqa_test": [q(i, "medqa", "test") for i in range(40)],
            "medmcqa_train": [q(i, "medmcqa", "train") for i in range(60)],
            "medmcqa_validation": [q(i, "medmcqa", "validation") for i in range(30)],
            "pubmedqa": [q(i, "pubmedqa", "labeled") for i in range(20)]}


def test_build_table_splits_and_dedup():
    df = build_table(_src(), n_medqa_train=20, n_medmcqa_train=1000, seed=1)
    # medmcqa train q0..q29 duplicate validation questions (same text + options) and are dropped
    assert (df[(df.dataset == "medmcqa") & (df.split == "train")]["question"].str.startswith("q") ).sum() == 30
    assert (df[df.dataset == "medqa"].split == "train").sum() == 20
    ev = df[df.pool == "eval"]
    assert set(ev.split) == {"cal", "test"} and abs((ev.split == "cal").mean() - 0.5) < 0.1
    assert (df[df.dataset == "pubmedqa"].split == "train").sum() == 8
    assert df.id.is_unique
    assert build_table(_src(), seed=1).equals(build_table(_src(), seed=1))

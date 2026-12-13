"""The one prompt every model sees. Kept deliberately plain and identical across models, so the only
thing that differs between Qwen and MedGemma is the model."""
from __future__ import annotations

INSTRUCTION = "Answer the following multiple-choice medical question with the letter of the correct option."
PUBMEDQA_INSTRUCTION = ("Answer the research question using the abstract. Reply with the letter of the correct "
                        "option.")


def build_prompt(question: str, options: dict[str, str], context: str = "") -> str:
    letters = list(options)
    lines = "\n".join(f"{k}) {v}" for k, v in options.items())
    choices = ", ".join(letters[:-1]) + f" or {letters[-1]}"
    if context:
        head = f"{PUBMEDQA_INSTRUCTION}\n\nAbstract: {context.strip()}\n\nQuestion: {question.strip()}"
    else:
        head = f"{INSTRUCTION}\n\n{question.strip()}"
    return f"{head}\n{lines}\n\nReply with only {choices}. Answer:"


def build_prompt_alt(question: str, options: dict[str, str], context: str = "") -> str:
    """A second, differently worded prompt (robustness check only): other instruction, "(A)" labels, no
    "Answer:" cue, but like the main prompt it asks for a single letter, so the model's reply starts with
    one (check: letter mass near 1; a first version that ended in "The correct option is (" did not)."""
    letters = list(options)
    choices = ", ".join(letters[:-1]) + f" or {letters[-1]}"
    lines = "\n".join(f"({k}) {v}" for k, v in options.items())
    if context:
        head = ("Below is a research abstract and a question about it. Choose the single best option.\n\n"
                f"Abstract: {context.strip()}\n\nQuestion: {question.strip()}")
    else:
        head = ("You are answering a question from a medical licensing exam. Read it carefully and choose "
                f"the single best option.\n\nQuestion: {question.strip()}")
    return f"{head}\n\n{lines}\n\nRespond with one letter only ({choices})."

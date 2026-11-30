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

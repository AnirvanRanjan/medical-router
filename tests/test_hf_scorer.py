"""HFScorer on a tiny random model built locally (no download): plumbing, not quality."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    d = tmp_path_factory.mktemp("tiny")
    words = ["<unk>", "<s>", "A", "B", "C", "D", "Answer:", "Q", "user", "assistant", ":", "x", "y", "?", ")", "."]
    tk = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="<unk>", bos_token="<s>")
    tok.chat_template = "{% for m in messages %}user : {{ m['content'] }} {% endfor %}assistant :"
    tok.save_pretrained(d)
    torch.manual_seed(0)
    LlamaForCausalLM(LlamaConfig(vocab_size=len(words), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                 num_attention_heads=4, num_key_value_heads=4)).save_pretrained(d)
    return str(d)


def test_hf_scorer_reads_letter_logprobs(tiny):
    from medrouter.scoring import HFScorer

    s = HFScorer("tiny", tiny, device="cpu", dtype="float32")
    lp = s.option_logprobs("Q x ? A ) x B ) y Answer:", ["A", "B", "C", "D"])
    assert set(lp) == {"A", "B", "C", "D"} and all(v < 0 for v in lp.values())
    assert 0 < sum(np.exp(list(lp.values()))) <= 1.0 + 1e-6
    assert s.backend == "transformers-float32-cpu"
    # deterministic: same prompt, same numbers
    assert lp == s.option_logprobs("Q x ? A ) x B ) y Answer:", ["A", "B", "C", "D"])

"""Tiny locally initialized Transformers model; no network or CUDA needed."""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from tree_of_reasoning import HuggingFaceBackend, TreeConfig, build_tree


@pytest.fixture
def local_backend(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    torch.manual_seed(7)
    vocabulary = {"<pad>": 0, "<eos>": 1, "<unk>": 2, "hello": 3, "world": 4, "!": 5}
    tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    fast = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>",
    )
    fast.save_pretrained(tmp_path)
    model = transformers.GPT2LMHeadModel(transformers.GPT2Config(
        vocab_size=6, n_positions=16, n_embd=8, n_layer=1, n_head=1,
        eos_token_id=1, pad_token_id=0, bos_token_id=1,
    ))
    model.save_pretrained(tmp_path)
    try:
        yield HuggingFaceBackend(str(tmp_path), device="cpu", local_files_only=True)
    finally:
        torch.set_num_threads(previous_threads)


def test_hf_batches_match_independent_full_prefixes(local_backend):
    backend = local_backend
    prefixes = [(3,), (3, 4, 5)]
    actual = backend.next_token_logprobs(prefixes)
    for prefix, row in zip(prefixes, actual):
        expected = backend.next_token_logprobs([prefix])[0]
        assert row == pytest.approx(expected, abs=1e-6)
    top = backend.next_token_logprobs(prefixes, top_k=2)
    for row, full in zip(top, actual):
        assert list(row) == sorted(full, key=lambda t: (-full[t], t))[:2]
        assert row == pytest.approx({t: full[t] for t in row})


@pytest.mark.parametrize("method", ["tau", "adaptive"])
def test_hf_end_to_end_local_model(local_backend, method):
    result = build_tree("hello", local_backend, TreeConfig(method=method, max_depth=2, max_nodes=100))
    assert result.tree["node_count"] > 1
    assert all(n["depth"] <= 2 for n in result.tree["nodes"])
    assert all(n["stop_reason"] in {"eos", "max_depth", "tau"} for n in result.leaves)


def test_hf_context_limit_and_missing_chat_template(local_backend):
    with pytest.raises(ValueError, match="context length"):
        local_backend.next_token_logprobs([(3,) * 17])
    local_backend.chat = True
    with pytest.raises(ValueError, match="chat template"):
        local_backend.prepare_prompt("hello")

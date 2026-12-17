from __future__ import annotations

import pytest

from sable.tokenizer import BPETokenizer, EOS_ID, SPECIAL_TOKEN


def test_roundtrip_and_compression(tiny_tokenizer):
    text = "To be, or not to be: that is the question.\nCafé naïve 日本語\t!"
    ids = tiny_tokenizer.encode(text)
    assert ids
    assert tiny_tokenizer.decode(ids) == text
    assert len(ids) < len(text.encode("utf-8"))
    assert all(0 <= token_id < tiny_tokenizer.vocab_size for token_id in ids)
    assert len(tiny_tokenizer) == tiny_tokenizer.vocab_size


def test_empty_text_and_eos_handling(tiny_tokenizer):
    assert tiny_tokenizer.encode("") == []
    assert tiny_tokenizer.decode([]) == ""
    ids = tiny_tokenizer.encode("To be " + SPECIAL_TOKEN + " or not", add_eos=True)
    assert ids.count(EOS_ID) == 2
    assert tiny_tokenizer.token_bytes(EOS_ID) == b""
    decoded = tiny_tokenizer.decode(tiny_tokenizer.encode("plain text only"))
    assert decoded == "plain text only"


def test_save_and_load(tmp_path, tiny_tokenizer):
    path = tmp_path / "tokenizer.json"
    tiny_tokenizer.save(path)
    loaded = BPETokenizer.load(path)
    assert loaded.vocab_size == tiny_tokenizer.vocab_size
    assert loaded.merges == tiny_tokenizer.merges
    sample = "Or to take arms against a sea of troubles."
    assert loaded.encode(sample) == tiny_tokenizer.encode(sample)
    assert loaded.decode(loaded.encode(sample)) == sample


def test_bpe_training_is_deterministic():
    text = "abababab cdcdcdcd efefefef abababab " * 20
    first = BPETokenizer.train(text, vocab_size=270, sample_chars=None)
    second = BPETokenizer.train(text, vocab_size=270, sample_chars=None)
    assert first.merges == second.merges
    assert first.vocab_size == 270 or first.vocab_size < 270


def test_validation_errors(tiny_tokenizer):
    with pytest.raises(ValueError):
        BPETokenizer.train("abc", vocab_size=10)
    with pytest.raises(ValueError):
        BPETokenizer([(0, 999)])
    with pytest.raises(ValueError):
        tiny_tokenizer.token_bytes(10**6)
    with pytest.raises(TypeError):
        tiny_tokenizer.encode(None)
    with pytest.raises(ValueError):
        BPETokenizer.from_dict({"version": 2, "base_vocab": 256, "eos_id": 256, "special_token": SPECIAL_TOKEN, "merges": []})

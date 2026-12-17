from __future__ import annotations

import numpy as np
import pytest

from sable.config import ModelConfig
from sable.model import GPT
from sable.tokenizer import BPETokenizer

TINY_TEXT = (
    "To be, or not to be: that is the question.\n"
    "Whether 'tis nobler in the mind to suffer\n"
    "The slings and arrows of outrageous fortune,\n"
    "Or to take arms against a sea of troubles.\n"
    "HAMLET. Speak, speak. Resolved, resolved.\n"
    "First Citizen: Before we proceed any further, hear me speak.\n"
    "Café naïve résumé. 日本語のテキスト。\n"
) * 12


@pytest.fixture(scope="session")
def tiny_tokenizer() -> BPETokenizer:
    return BPETokenizer.train(TINY_TEXT, vocab_size=300, sample_chars=None, min_frequency=2)


@pytest.fixture(scope="session")
def tiny_config(tiny_tokenizer) -> ModelConfig:
    return ModelConfig(
        vocab_size=tiny_tokenizer.vocab_size,
        d_model=32,
        n_layers=2,
        n_heads=4,
        max_seq_len=24,
        dropout=0.0,
    )


@pytest.fixture()
def tiny_model(tiny_config) -> GPT:
    return GPT(tiny_config, seed=123)


@pytest.fixture()
def grad_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=13,
        d_model=8,
        n_layers=2,
        n_heads=2,
        max_seq_len=8,
        dropout=0.0,
    )


@pytest.fixture()
def grad_model(grad_config) -> GPT:
    model = GPT(grad_config, seed=3)
    model.params = {name: value.astype(np.float64) for name, value in model.params.items()}
    return model

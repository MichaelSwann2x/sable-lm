from __future__ import annotations

import numpy as np
import pytest

from sable.sampling import sample_token


def test_greedy_returns_argmax():
    logits = np.array([0.1, 2.0, -1.0, 1.5])
    rng = np.random.default_rng(0)
    for _ in range(10):
        assert sample_token(logits, rng, temperature=0.0) == 1
        assert sample_token(logits, rng, temperature=0.0, top_k=2, top_p=0.1) == 1


def test_seeded_sampling_is_reproducible():
    logits = np.linspace(-1.0, 1.0, 50)
    a = [sample_token(logits, np.random.default_rng(42), temperature=0.9, top_k=10, top_p=0.9) for _ in range(5)]
    b = [sample_token(logits, np.random.default_rng(42), temperature=0.9, top_k=10, top_p=0.9) for _ in range(5)]
    assert a == b


def test_top_k_and_top_p_filters():
    logits = np.array([5.0, 4.0, 3.0, 0.0, -1.0])
    top_two = {0, 1}
    rng = np.random.default_rng(7)
    for _ in range(100):
        assert sample_token(logits, rng, temperature=1.0, top_k=2) in top_two
    for _ in range(50):
        assert sample_token(logits, rng, temperature=1.0, top_p=0.01) == 0


def test_tiny_positive_temperature_is_stable_and_greedy():
    logits = np.array([1.0, 3.0, 2.0, -5.0])
    rng = np.random.default_rng(0)
    for temperature in (1e-310, 1e-300, 1e-12, 5e-324):
        for _ in range(5):
            assert sample_token(logits, rng, temperature=temperature) == 1
            assert sample_token(logits, rng, temperature=temperature, top_p=0.9) == 1
            assert sample_token(logits, rng, temperature=temperature, top_k=2) == 1


def test_sampling_validation():
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        sample_token(np.array([]), rng)
    with pytest.raises(ValueError):
        sample_token(np.array([1.0, np.nan]), rng)
    with pytest.raises(ValueError):
        sample_token(np.array([1.0, 2.0]), rng, temperature=-1.0)
    with pytest.raises(ValueError):
        sample_token(np.array([1.0, 2.0]), rng, top_k=-1)
    with pytest.raises(ValueError):
        sample_token(np.array([1.0, 2.0]), rng, top_p=0.0)
    with pytest.raises(ValueError):
        sample_token(np.array([1.0, 2.0]), rng, top_p=1.5)

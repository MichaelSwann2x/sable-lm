"""Token sampling for generation."""

from __future__ import annotations

import numpy as np


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def sample_token(
    logits: np.ndarray,
    rng: np.random.Generator,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> int:
    """Pick one token id from a 1-D logit vector.

    temperature == 0 selects the most likely token without randomness.
    top_k == 0 disables the top-k filter.
    top_p == 1.0 disables nucleus filtering.
    """
    vector = np.asarray(logits, dtype=np.float64)
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError("logits must be a non-empty 1-D array")
    if not np.all(np.isfinite(vector)):
        raise ValueError("logits must be finite")
    if temperature < 0:
        raise ValueError("temperature must be non-negative")
    if top_k < 0:
        raise ValueError("top_k must be non-negative")
    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in (0, 1]")

    if temperature == 0.0:
        return int(np.argmax(vector))

    # Subtract the maximum before dividing so very small positive temperatures
    # saturate toward -inf instead of producing inf - inf = NaN.
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        scaled = (vector - np.max(vector)) / float(temperature)
    if top_k > 0:
        k = min(int(top_k), scaled.size)
        order = np.argsort(-scaled, kind="stable")
        keep = order[:k]
        filtered = np.full_like(scaled, -np.inf)
        filtered[keep] = scaled[keep]
        scaled = filtered

    if top_p < 1.0:
        order = np.argsort(-scaled, kind="stable")
        sorted_logits = scaled[order]
        probs = _softmax(sorted_logits)
        cumulative = np.cumsum(probs)
        keep_mask = cumulative - probs < top_p
        keep_mask[0] = True
        kept = order[keep_mask]
        filtered = np.full_like(scaled, -np.inf)
        filtered[kept] = scaled[kept]
        scaled = filtered

    if np.any(np.isneginf(scaled)):
        finite = np.isfinite(scaled)
        if not np.any(finite):
            raise ValueError("all logits were filtered out")
    probs = _softmax(scaled)
    return int(rng.choice(scaled.size, p=probs))

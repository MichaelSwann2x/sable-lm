from __future__ import annotations

import numpy as np
import pytest

from sable.config import ModelConfig
from sable.model import GPT, cross_entropy_loss


def test_config_validation():
    with pytest.raises(ValueError):
        ModelConfig(vocab_size=10, d_model=10, n_layers=1, n_heads=3)
    with pytest.raises(ValueError):
        ModelConfig(vocab_size=10, d_model=8, n_layers=1, n_heads=2, dropout=1.0)
    with pytest.raises(ValueError):
        ModelConfig.from_dict({"d_model": 8})


def test_parameter_shapes_and_roundtrip(tiny_model, tiny_config):
    expected_keys = {"wte", "wpe", "ln_f_g", "ln_f_b"}
    for layer in range(tiny_config.n_layers):
        for suffix in (
            "ln1_g",
            "ln1_b",
            "attn_qkv_w",
            "attn_qkv_b",
            "attn_out_w",
            "attn_out_b",
            "ln2_g",
            "ln2_b",
            "mlp_fc_w",
            "mlp_fc_b",
            "mlp_proj_w",
            "mlp_proj_b",
        ):
            expected_keys.add(f"layers.{layer}.{suffix}")
    assert set(tiny_model.params) == expected_keys
    assert tiny_model.parameter_count() == sum(v.size for v in tiny_model.params.values())
    clone = GPT.from_params(tiny_config, tiny_model.params)
    tokens = np.array([[1, 2, 3, 4]])
    assert np.allclose(tiny_model.forward_inference(tokens)[0], clone.forward_inference(tokens)[0])
    bad = dict(tiny_model.params)
    bad.pop("wte")
    with pytest.raises(ValueError):
        GPT.from_params(tiny_config, bad)


def test_forward_shapes_and_causal_property(tiny_model):
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, tiny_model.config.vocab_size, size=(2, 6))
    logits_train, _ = tiny_model.forward_train(tokens)
    logits_infer, _ = tiny_model.forward_inference(tokens)
    assert logits_train.shape == (2, 6, tiny_model.config.vocab_size)
    assert np.allclose(logits_train, logits_infer, atol=1e-6)

    altered = tokens.copy()
    altered[:, -1] = (altered[:, -1] + 1) % tiny_model.config.vocab_size
    altered_logits, _ = tiny_model.forward_inference(altered)
    assert np.allclose(logits_infer[:, :-1], altered_logits[:, :-1], atol=1e-6)
    assert not np.allclose(logits_infer[:, -1], altered_logits[:, -1])

    prefix = tiny_model.forward_inference(tokens[:, :4])[0]
    longer = tiny_model.forward_inference(tokens)[0][:, :4]
    assert np.allclose(prefix, longer, atol=1e-5)


def test_forward_validation(tiny_model):
    with pytest.raises(ValueError):
        tiny_model.forward_inference(np.zeros((1, 25), dtype=np.int64))
    with pytest.raises(ValueError):
        tiny_model.forward_inference(np.array([[tiny_model.config.vocab_size]]))
    with pytest.raises(ValueError):
        tiny_model.forward_inference(np.array([[-1]]))
    with pytest.raises(ValueError):
        tiny_model.forward_inference(np.array([[1, 2]], dtype=float))


def test_dropout_requires_rng_and_keeps_inference_deterministic(tiny_config, tiny_tokenizer):
    config = ModelConfig(
        vocab_size=tiny_config.vocab_size,
        d_model=tiny_config.d_model,
        n_layers=1,
        n_heads=tiny_config.n_heads,
        max_seq_len=tiny_config.max_seq_len,
        dropout=0.2,
    )
    model = GPT(config, seed=4)
    tokens = np.array([[1, 2, 3, 4]])
    with pytest.raises(ValueError):
        model.forward_train(tokens, rng=None)
    rng = np.random.default_rng(0)
    a, _ = model.forward_train(tokens, rng=rng)
    b, _ = model.forward_inference(tokens)
    c, _ = model.forward_inference(tokens)
    assert not np.allclose(a, b)
    assert np.array_equal(b, c)


def test_gradient_check_all_parameter_families(grad_model, grad_config):
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, grad_config.vocab_size, size=(2, 5))
    targets = rng.integers(0, grad_config.vocab_size, size=(2, 5))
    logits, cache = grad_model.forward_train(tokens)
    loss, dlogits = cross_entropy_loss(logits, targets)
    assert np.isfinite(loss)
    grads = grad_model.backward(dlogits, cache)
    assert set(grads) == set(grad_model.params)

    eps = 1e-6
    for name, param in grad_model.params.items():
        flat = param.reshape(-1)
        grad_flat = grads[name].reshape(-1)
        picks = rng.choice(flat.size, size=min(6, flat.size), replace=False)
        for index in picks:
            original = flat[index]
            flat[index] = original + eps
            plus, _ = cross_entropy_loss(grad_model.forward_train(tokens)[0], targets)
            flat[index] = original - eps
            minus, _ = cross_entropy_loss(grad_model.forward_train(tokens)[0], targets)
            flat[index] = original
            numeric = (plus - minus) / (2 * eps)
            analytic = float(grad_flat[index])
            error = abs(numeric - analytic)
            assert error <= 2e-5 + 5e-4 * abs(analytic), f"{name}[{index}]: {numeric} vs {analytic}"


def test_kv_cache_matches_full_forward(tiny_model):
    cfg = tiny_model.config
    rng = np.random.default_rng(1)
    seqs = [rng.integers(0, cfg.vocab_size, size=length).tolist() for length in (10, 7, 13)]
    full = [tiny_model.forward_inference(np.array([seq]))[0][0] for seq in seqs]
    past_lens = np.array([4, 2, 5])
    new_lens = [3, 2, 4]
    max_past = int(max(past_lens))
    max_new = max(new_lens)
    batch = len(seqs)

    layer_k = [[] for _ in range(cfg.n_layers)]
    layer_v = [[] for _ in range(cfg.n_layers)]
    for seq, past_len in zip(seqs, past_lens):
        _, kv = tiny_model.forward_inference(np.array([seq[:past_len]]), return_cache=True)
        for layer, (keys, values) in enumerate(kv):
            dense_k = np.zeros((1, cfg.n_heads, max_past, cfg.head_dim), dtype=tiny_model.dtype)
            dense_v = np.zeros_like(dense_k)
            dense_k[:, :, max_past - past_len :, :] = keys
            dense_v[:, :, max_past - past_len :, :] = values
            layer_k[layer].append(dense_k)
            layer_v[layer].append(dense_v)
    past_kv = [
        (np.concatenate(layer_k[layer], axis=0), np.concatenate(layer_v[layer], axis=0))
        for layer in range(cfg.n_layers)
    ]

    tokens = np.zeros((batch, max_new), dtype=np.int64)
    valid = np.zeros((batch, max_new), dtype=bool)
    for i, (seq, past_len, new_len) in enumerate(zip(seqs, past_lens, new_lens)):
        tokens[i, max_new - new_len :] = seq[past_len : past_len + new_len]
        valid[i, max_new - new_len :] = True

    logits, new_kv = tiny_model.forward_inference(
        tokens,
        past_kv=past_kv,
        past_lens=past_lens,
        valid_mask=valid,
        return_cache=True,
    )
    for i, (seq, past_len, new_len) in enumerate(zip(seqs, past_lens, new_lens)):
        got = logits[i, max_new - new_len :]
        assert np.allclose(got, full[i][past_len : past_len + new_len], atol=1e-4)
        _, full_kv = tiny_model.forward_inference(np.array([seq]), return_cache=True)
        for layer, (keys, values) in enumerate(new_kv):
            got_k = keys[i : i + 1, :, max_new - new_len :, :]
            got_v = values[i : i + 1, :, max_new - new_len :, :]
            assert np.allclose(got_k, full_kv[layer][0][:, :, past_len : past_len + new_len, :], atol=1e-4)
            assert np.allclose(got_v, full_kv[layer][1][:, :, past_len : past_len + new_len, :], atol=1e-4)


def test_stepwise_cache_matches_full_forward(tiny_model):
    seq = np.array([[1, 5, 7, 9, 11, 2, 4, 6]])
    full = tiny_model.forward_inference(seq)[0][0]
    prefix = 3
    logits, kv = tiny_model.forward_inference(seq[:, :prefix], return_cache=True)
    assert np.allclose(logits[0, -1], full[prefix - 1], atol=1e-4)
    for position in range(prefix, seq.shape[1]):
        logits, new_kv = tiny_model.forward_inference(
            seq[:, position : position + 1],
            past_kv=kv,
            past_lens=[position],
            return_cache=True,
        )
        assert np.allclose(logits[0, 0], full[position], atol=1e-4)
        kv = [
            (np.concatenate([keys, new_keys], axis=2), np.concatenate([values, new_values], axis=2))
            for (keys, values), (new_keys, new_values) in zip(kv, new_kv)
        ]


def test_cross_entropy_loss_properties():
    logits = np.zeros((2, 3, 5))
    targets = np.zeros((2, 3), dtype=np.int64)
    loss, grad = cross_entropy_loss(logits, targets)
    assert np.isclose(loss, np.log(5.0))
    assert grad.shape == logits.shape
    assert np.allclose(grad.sum(axis=-1), 0.0, atol=1e-6)
    with pytest.raises(ValueError):
        cross_entropy_loss(logits, np.full((2, 3), 9))
    with pytest.raises(ValueError):
        cross_entropy_loss(logits[0], targets)
    with pytest.raises(ValueError):
        cross_entropy_loss(logits, np.zeros((2, 2), dtype=np.int64))

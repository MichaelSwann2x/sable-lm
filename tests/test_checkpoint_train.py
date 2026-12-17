from __future__ import annotations

import json
import math

import numpy as np
import pytest

from conftest import TINY_TEXT
from sable.checkpoint import load_checkpoint, save_checkpoint
from sable.cli import main
from sable.config import ModelConfig
from sable.model import GPT
from sable.tokenizer import BPETokenizer
from sable.train import AdamW, clip_grad_norm, evaluate, get_batch, lr_at, train_model


def test_checkpoint_roundtrip(tmp_path, tiny_model, tiny_tokenizer):
    directory = tmp_path / "ckpt"
    save_checkpoint(
        directory,
        tiny_model,
        tiny_tokenizer,
        metrics={"note": "test", "value": 3},
        model_name="tiny-test",
    )
    assert (directory / "config.json").exists()
    assert (directory / "weights.npz").exists()
    assert (directory / "tokenizer.json").exists()
    assert (directory / "metrics.json").exists()
    model2, tokenizer2, name = load_checkpoint(directory)
    assert name == "tiny-test"
    assert model2.config == tiny_model.config
    assert tokenizer2.merges == tiny_tokenizer.merges
    for key, value in tiny_model.params.items():
        assert np.array_equal(model2.params[key], value)
    tokens = np.array([[1, 2, 3, 4, 5]])
    assert np.allclose(tiny_model.forward_inference(tokens)[0], model2.forward_inference(tokens)[0])
    assert json.loads((directory / "metrics.json").read_text())["value"] == 3


def test_optimizer_schedule_and_clipping():
    assert lr_at(0, 10, 1e-3, 4, 0.1) == pytest.approx(2.5e-4)
    assert lr_at(3, 10, 1e-3, 4, 0.1) == pytest.approx(1e-3)
    assert lr_at(4, 5, 1e-3, 0, 0.1) == pytest.approx(1e-4)
    assert lr_at(2, 4, 1e-3, 2, 0.1) == pytest.approx(1e-3)
    assert lr_at(3, 4, 1e-3, 2, 0.1) == pytest.approx(1e-4)

    grads = {"a": np.array([3.0, 4.0], dtype=np.float64)}
    norm = clip_grad_norm(grads, 1.0)
    assert norm == pytest.approx(5.0)
    assert np.linalg.norm(grads["a"]) == pytest.approx(1.0, rel=1e-5)
    grads_small = {"a": np.array([0.3, 0.4], dtype=np.float64)}
    clip_grad_norm(grads_small, 1.0)
    assert np.allclose(grads_small["a"], [0.3, 0.4])

    params = {
        "wte": np.ones((2, 2), dtype=np.float64),
        "layers.0.mlp_fc_w": np.ones((2, 2), dtype=np.float64),
        "bias": np.ones(2, dtype=np.float64),
    }
    grads = {key: np.ones_like(value) for key, value in params.items()}
    optimizer = AdamW(params)
    optimizer.step(params, grads, lr=0.1, weight_decay=0.5)
    assert np.allclose(params["wte"], 0.9)
    assert np.allclose(params["layers.0.mlp_fc_w"], 0.85)
    assert np.allclose(params["bias"], 0.9)

    data = np.arange(100, dtype=np.int64)
    rng = np.random.default_rng(0)
    x, y = get_batch(data, batch_size=4, block_size=8, rng=rng)
    assert x.shape == (4, 8) and y.shape == (4, 8)
    assert np.array_equal(x[:, 1:], y[:, :-1])
    with pytest.raises(ValueError):
        get_batch(np.arange(8, dtype=np.int64), 2, 8, rng)


def test_train_model_smoke(tiny_tokenizer):
    config = ModelConfig(
        vocab_size=tiny_tokenizer.vocab_size,
        d_model=32,
        n_layers=2,
        n_heads=4,
        max_seq_len=24,
        dropout=0.05,
    )
    model = GPT(config, seed=9)
    with pytest.raises(ValueError):
        train_model(model, tiny_tokenizer, TINY_TEXT, steps=2, warmup_steps=3)
    before = model.params["wte"].copy()
    messages = []
    metrics = train_model(
        model,
        tiny_tokenizer,
        TINY_TEXT,
        steps=4,
        batch_size=2,
        block_size=12,
        lr=2e-3,
        warmup_steps=2,
        eval_interval=2,
        eval_batches=1,
        log_interval=2,
        val_fraction=0.2,
        seed=5,
        progress=messages.append,
    )
    assert not np.array_equal(before, model.params["wte"])
    assert len(metrics["step_losses"]) == 4
    assert all(math.isfinite(loss) for loss in metrics["step_losses"])
    assert metrics["training"]["tokens_seen"] == 4 * 2 * 12
    assert [entry["step"] for entry in metrics["eval_history"]] == [0, 2, 4]
    assert math.isfinite(metrics["loss"]["final_val_loss"])
    assert metrics["loss"]["val_perplexity"] > 0
    assert metrics["model"]["parameters"] == model.parameter_count()
    all_ids = tiny_tokenizer.encode(TINY_TEXT)
    val_count = max(13, int(round(len(all_ids) * 0.2)))
    val_ids = all_ids[-val_count:]
    val_bytes_per_token = sum(len(tiny_tokenizer.token_bytes(i)) for i in val_ids) / len(val_ids)
    assert metrics["corpus"]["val_bytes_per_token"] == round(val_bytes_per_token, 4)
    assert metrics["loss"]["val_bytes_per_token"] == round(val_bytes_per_token, 4)
    expected_bpb = (metrics["loss"]["final_val_loss"] / math.log(2.0)) / val_bytes_per_token
    assert metrics["loss"]["val_bits_per_byte"] == round(expected_bpb, 4)
    assert messages[0].startswith("start:") and messages[-1].startswith("done:")

    val = np.array(tiny_tokenizer.encode(TINY_TEXT[:400]), dtype=np.int64)
    loss = evaluate(model, val, batch_size=2, block_size=8, batches=1, seed=1)
    assert math.isfinite(loss)


def test_cli_train_and_generate(tmp_path, capsys):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(TINY_TEXT * 2, encoding="utf-8")
    checkpoint = tmp_path / "ckpt"
    train_args = [
        "train",
        "--corpus",
        str(corpus),
        "--out",
        str(checkpoint),
        "--bpe-vocab-size",
        "280",
        "--bpe-sample-chars",
        "2000",
        "--steps",
        "2",
        "--batch-size",
        "2",
        "--block-size",
        "8",
        "--max-seq-len",
        "24",
        "--d-model",
        "16",
        "--n-layers",
        "1",
        "--n-heads",
        "2",
        "--dropout",
        "0.0",
        "--warmup-steps",
        "1",
        "--eval-interval",
        "1",
        "--eval-batches",
        "1",
        "--log-interval",
        "1",
        "--sample-prompt",
        "To be",
        "--sample-tokens",
        "4",
    ]
    assert main(train_args) == 0
    output = capsys.readouterr().out
    assert "checkpoint saved" in output
    for filename in ("config.json", "weights.npz", "tokenizer.json", "metrics.json", "sample.txt"):
        assert (checkpoint / filename).exists()
    metrics = json.loads((checkpoint / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["training"]["steps"] == 2

    rc = main(
        [
            "generate",
            "--checkpoint",
            str(checkpoint),
            "--prompt",
            "To be",
            "--max-tokens",
            "4",
            "--temperature",
            "0",
            "--seed",
            "1",
        ]
    )
    assert rc == 0
    generated = capsys.readouterr().out
    assert generated.endswith("\n")

    rc = main(
        [
            "generate",
            "--checkpoint",
            str(checkpoint),
            "--prompt",
            "To be",
            "--max-tokens",
            "4",
            "--temperature",
            "0",
            "--seed",
            "1",
            "--stream",
        ]
    )
    assert rc == 0
    streamed = capsys.readouterr().out
    assert streamed.endswith("\n")


def test_tokenizer_cli(tmp_path, capsys):
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("abababab cdcdcdcd efefefef " * 50, encoding="utf-8")
    out = tmp_path / "tokenizer.json"
    rc = main(["train-bpe", "--corpus", str(corpus), "--out", str(out), "--vocab-size", "265", "--sample-chars", "1000"])
    assert rc == 0
    assert "tokenizer saved" in capsys.readouterr().out
    tokenizer = BPETokenizer.load(out)
    assert tokenizer.vocab_size <= 265
    assert tokenizer.decode(tokenizer.encode("abab cdcd")) == "abab cdcd"

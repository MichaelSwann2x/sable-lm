"""Checkpoint save and load helpers."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import ModelConfig
from .model import GPT
from .tokenizer import BPETokenizer

FORMAT_VERSION = 1


def save_checkpoint(
    directory: str | Path,
    model: GPT,
    tokenizer: BPETokenizer,
    *,
    metrics: dict | None = None,
    model_name: str | None = None,
) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if tokenizer.vocab_size != model.config.vocab_size:
        raise ValueError("tokenizer and model vocab sizes do not match")
    meta = {
        "format_version": FORMAT_VERSION,
        "model_name": model_name or directory.name,
        "model": model.config.to_dict(),
    }
    (directory / "config.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    np.savez(directory / "weights.npz", **model.params)
    tokenizer.save(directory / "tokenizer.json")
    if metrics is not None:
        (directory / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return directory


def load_checkpoint(directory: str | Path, *, dtype=np.float32):
    directory = Path(directory)
    meta = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if meta.get("format_version") != FORMAT_VERSION:
        raise ValueError("unsupported checkpoint format version")
    config = ModelConfig.from_dict(meta["model"])
    with np.load(directory / "weights.npz", allow_pickle=False) as weights:
        params = {name: weights[name] for name in weights.files}
    model = GPT.from_params(config, params, dtype=dtype)
    tokenizer = BPETokenizer.load(directory / "tokenizer.json")
    if tokenizer.vocab_size != config.vocab_size:
        raise ValueError("tokenizer vocabulary size does not match the checkpoint")
    model_name = str(meta.get("model_name") or directory.name)
    return model, tokenizer, model_name

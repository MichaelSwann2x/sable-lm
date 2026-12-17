"""Training loop, AdamW, learning-rate schedule, and evaluation."""

from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np

from .model import GPT, cross_entropy_loss
from .tokenizer import BPETokenizer


class AdamW:
    """AdamW with decoupled weight decay and global gradient clipping."""

    def __init__(self, params: dict[str, np.ndarray], betas=(0.9, 0.95), eps: float = 1e-8):
        self.betas = (float(betas[0]), float(betas[1]))
        self.eps = float(eps)
        self.t = 0
        self.m = {name: np.zeros_like(value) for name, value in params.items()}
        self.v = {name: np.zeros_like(value) for name, value in params.items()}

    def step(
        self,
        params: dict[str, np.ndarray],
        grads: dict[str, np.ndarray],
        lr: float,
        weight_decay: float = 0.0,
        decay_exclude: tuple[str, ...] = ("wte",),
    ) -> None:
        self.t += 1
        beta1, beta2 = self.betas
        bias_correction1 = 1.0 - beta1**self.t
        bias_correction2 = 1.0 - beta2**self.t
        for name in sorted(params):
            param = params[name]
            grad = grads[name]
            m = self.m[name]
            v = self.v[name]
            m *= beta1
            m += (1.0 - beta1) * grad
            v *= beta2
            v += (1.0 - beta2) * (grad * grad)
            m_hat = m / bias_correction1
            v_hat = v / bias_correction2
            update = m_hat / (np.sqrt(v_hat) + self.eps)
            if weight_decay > 0.0 and param.ndim >= 2 and name not in decay_exclude:
                update = update + weight_decay * param
            param -= lr * update


def clip_grad_norm(grads: dict[str, np.ndarray], max_norm: float) -> float:
    total_sq = 0.0
    for grad in grads.values():
        total_sq += float(np.sum(grad * grad, dtype=np.float64))
    total_norm = math.sqrt(total_sq)
    if max_norm > 0.0 and total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        for grad in grads.values():
            grad *= scale
    return total_norm


def lr_at(
    step: int,
    total_steps: int,
    peak_lr: float,
    warmup_steps: int,
    min_lr_ratio: float,
) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)
    decay_steps = total_steps - warmup_steps
    if decay_steps <= 1:
        return peak_lr
    progress = (step - warmup_steps) / float(decay_steps - 1)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def get_batch(
    data: np.ndarray, batch_size: int, block_size: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    if len(data) <= block_size:
        raise ValueError("data split is too short for the requested block_size")
    starts = rng.integers(0, len(data) - block_size, size=batch_size)
    x = np.stack([data[start : start + block_size] for start in starts]).astype(np.int64)
    y = np.stack([data[start + 1 : start + block_size + 1] for start in starts]).astype(np.int64)
    return x, y


def evaluate(
    model: GPT,
    data: np.ndarray,
    *,
    batch_size: int,
    block_size: int,
    batches: int,
    seed: int,
) -> float:
    rng = np.random.default_rng(seed)
    losses = []
    for _ in range(batches):
        x, y = get_batch(data, batch_size, block_size, rng)
        logits, _ = model.forward_inference(x)
        loss, _ = cross_entropy_loss(logits, y)
        losses.append(loss)
    return float(sum(losses) / len(losses))


def train_model(
    model: GPT,
    tokenizer: BPETokenizer,
    text: str,
    *,
    steps: int = 600,
    batch_size: int = 16,
    block_size: int = 128,
    lr: float = 3e-3,
    min_lr_ratio: float = 0.1,
    warmup_steps: int = 60,
    weight_decay: float = 0.05,
    grad_clip: float = 1.0,
    seed: int = 1337,
    val_fraction: float = 0.08,
    eval_interval: int = 60,
    eval_batches: int = 8,
    log_interval: int = 20,
    progress: Callable[[str], None] | None = None,
) -> dict:
    if tokenizer.vocab_size != model.config.vocab_size:
        raise ValueError("tokenizer vocab size does not match the model")
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not isinstance(block_size, int) or not 1 <= block_size <= model.config.max_seq_len:
        raise ValueError("block_size must be between 1 and max_seq_len")
    if lr <= 0:
        raise ValueError("lr must be positive")
    if not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError("min_lr_ratio must be in [0, 1]")
    if not isinstance(warmup_steps, int) or warmup_steps < 0:
        raise ValueError("warmup_steps must be a non-negative integer")
    if warmup_steps > steps:
        raise ValueError("warmup_steps must not exceed steps")
    if weight_decay < 0:
        raise ValueError("weight_decay must be non-negative")
    if grad_clip < 0:
        raise ValueError("grad_clip must be non-negative")
    if not 0.0 < val_fraction < 0.5:
        raise ValueError("val_fraction must be in (0, 0.5)")
    if not isinstance(eval_batches, int) or eval_batches < 1:
        raise ValueError("eval_batches must be a positive integer")
    if not isinstance(eval_interval, int) or eval_interval < 0:
        raise ValueError("eval_interval must be a non-negative integer")
    if not isinstance(log_interval, int) or log_interval < 1:
        raise ValueError("log_interval must be a positive integer")

    emit = progress or (lambda message: None)
    encoded = tokenizer.encode(text)
    if len(encoded) <= block_size + 2:
        raise ValueError("corpus is too short to train")
    tokens = np.asarray(encoded, dtype=np.int64)
    val_count = max(block_size + 1, int(round(len(tokens) * val_fraction)))
    if len(tokens) - val_count <= block_size:
        raise ValueError("corpus is too short for the requested block_size and val_fraction")
    train_tokens = tokens[:-val_count]
    val_tokens = tokens[-val_count:]
    corpus_bytes = len(text.encode("utf-8"))
    bytes_per_token = corpus_bytes / float(len(tokens))
    val_bytes = sum(len(tokenizer.token_bytes(int(token_id))) for token_id in val_tokens)
    val_bytes_per_token = val_bytes / float(len(val_tokens))

    rng = np.random.default_rng(seed)
    optimizer = AdamW(model.params)
    started = time.perf_counter()
    initial_val = evaluate(
        model,
        val_tokens,
        batch_size=batch_size,
        block_size=block_size,
        batches=eval_batches,
        seed=seed + 101,
    )
    emit(
        f"start: params={model.parameter_count():,} tokens={len(tokens):,} "
        f"train_tokens={len(train_tokens):,} val_tokens={len(val_tokens):,} "
        f"initial_val_loss={initial_val:.4f}"
    )

    losses: list[float] = []
    eval_history: list[dict] = [{"step": 0, "val_loss": initial_val, "lr": 0.0}]
    final_val = initial_val
    last_logged_step = -1
    for step in range(steps):
        current_lr = lr_at(step, steps, lr, warmup_steps, min_lr_ratio)
        x, y = get_batch(train_tokens, batch_size, block_size, rng)
        logits, cache = model.forward_train(x, rng=rng)
        loss, dlogits = cross_entropy_loss(logits, y)
        grads = model.backward(dlogits, cache)
        grad_norm = clip_grad_norm(grads, grad_clip)
        optimizer.step(model.params, grads, current_lr, weight_decay=weight_decay)
        losses.append(float(loss))

        if step % log_interval == 0 or step == steps - 1:
            window = losses[-min(log_interval, len(losses)) :]
            print_loss = sum(window) / len(window)
            elapsed = time.perf_counter() - started
            tokens_seen_so_far = (step + 1) * batch_size * block_size
            emit(
                f"step {step + 1:4d}/{steps} loss={print_loss:.4f} "
                f"lr={current_lr:.5f} grad_norm={grad_norm:.3f} "
                f"tok/s={tokens_seen_so_far / max(elapsed, 1e-9):.0f}"
            )
            last_logged_step = step + 1

        if eval_interval > 0 and (step + 1) % eval_interval == 0:
            final_val = evaluate(
                model,
                val_tokens,
                batch_size=batch_size,
                block_size=block_size,
                batches=eval_batches,
                seed=seed + 101,
            )
            eval_history.append({"step": step + 1, "val_loss": final_val, "lr": current_lr})
            emit(f"eval step {step + 1:4d} val_loss={final_val:.4f} perplexity={math.exp(min(final_val, 100.0)):.2f}")

    final_val = evaluate(
        model,
        val_tokens,
        batch_size=batch_size,
        block_size=block_size,
        batches=eval_batches,
        seed=seed + 101,
    )
    if not eval_history or eval_history[-1]["step"] != steps:
        eval_history.append({"step": steps, "val_loss": final_val, "lr": lr_at(steps - 1, steps, lr, warmup_steps, min_lr_ratio)})

    elapsed = time.perf_counter() - started
    tokens_seen = steps * batch_size * block_size
    tail = losses[-min(20, len(losses)) :]
    final_train_loss = sum(tail) / len(tail)
    val_perplexity = math.exp(min(final_val, 100.0))
    val_bits_per_byte = (final_val / math.log(2.0)) / val_bytes_per_token
    metrics = {
        "corpus": {
            "characters": len(text),
            "bytes": corpus_bytes,
            "tokens": int(len(tokens)),
            "train_tokens": int(len(train_tokens)),
            "val_tokens": int(len(val_tokens)),
            "val_bytes": int(val_bytes),
            "bytes_per_token": round(bytes_per_token, 4),
            "val_bytes_per_token": round(val_bytes_per_token, 4),
        },
        "tokenizer": {
            "vocab_size": tokenizer.vocab_size,
            "merges": len(tokenizer.merges),
        },
        "model": {
            "parameters": model.parameter_count(),
            **model.config.to_dict(),
        },
        "training": {
            "steps": steps,
            "batch_size": batch_size,
            "block_size": block_size,
            "tokens_seen": tokens_seen,
            "epochs": round(tokens_seen / float(len(train_tokens)), 4),
            "lr": lr,
            "min_lr_ratio": min_lr_ratio,
            "warmup_steps": warmup_steps,
            "weight_decay": weight_decay,
            "grad_clip": grad_clip,
            "seed": seed,
            "elapsed_seconds": round(elapsed, 3),
            "seconds_per_step": round(elapsed / steps, 4),
            "tokens_per_second": round(tokens_seen / elapsed, 2),
            "log_interval": log_interval,
            "last_logged_step": last_logged_step,
        },
        "loss": {
            "initial_val_loss": initial_val,
            "final_train_loss_last20": final_train_loss,
            "final_val_loss": final_val,
            "val_perplexity": round(val_perplexity, 4),
            "val_bytes_per_token": round(val_bytes_per_token, 4),
            "val_bits_per_byte": round(val_bits_per_byte, 4),
            "first_step_loss": losses[0],
            "last_step_loss": losses[-1],
        },
        "eval_history": eval_history,
        "step_losses": losses,
    }
    emit(
        f"done: train_loss={final_train_loss:.4f} val_loss={final_val:.4f} "
        f"val_perplexity={val_perplexity:.2f} elapsed={elapsed:.1f}s"
    )
    return metrics

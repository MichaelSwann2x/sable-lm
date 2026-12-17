"""A NumPy decoder-only transformer with manual backprop and KV-cache inference."""

from __future__ import annotations

import math

import numpy as np

from .config import ModelConfig

LN_EPS = 1e-5
GELU_COEF = 0.044715
SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
NEG_MASK = -1e9


def _ln_forward(x: np.ndarray, g: np.ndarray, b: np.ndarray):
    mean = x.mean(axis=-1, keepdims=True)
    centered = x - mean
    var = (centered * centered).mean(axis=-1, keepdims=True)
    inv_std = 1.0 / np.sqrt(var + LN_EPS)
    xhat = centered * inv_std
    out = xhat * g + b
    return out, (xhat, inv_std)


def _ln_backward(dout: np.ndarray, cache, g: np.ndarray):
    xhat, inv_std = cache
    axes = tuple(range(dout.ndim - 1))
    dg = (dout * xhat).sum(axis=axes)
    db = dout.sum(axis=axes)
    dxhat = dout * g
    mean_dxhat = dxhat.mean(axis=-1, keepdims=True)
    mean_dxhat_xhat = (dxhat * xhat).mean(axis=-1, keepdims=True)
    dx = inv_std * (dxhat - mean_dxhat - xhat * mean_dxhat_xhat)
    return dx, dg, db


def _gelu_forward(x: np.ndarray):
    inner = SQRT_2_OVER_PI * (x + GELU_COEF * x * x * x)
    t = np.tanh(inner)
    out = 0.5 * x * (1.0 + t)
    return out, t


def _gelu_backward(x: np.ndarray, t: np.ndarray, dout: np.ndarray):
    du = SQRT_2_OVER_PI * (1.0 + 3.0 * GELU_COEF * x * x)
    dy = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * du
    return dout * dy


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def _dropout(x: np.ndarray, p: float, rng: np.random.Generator | None):
    if p <= 0.0:
        return x, None
    if rng is None:
        raise ValueError("an rng is required when dropout is greater than zero")
    keep = 1.0 - p
    mask = (rng.random(x.shape) < keep).astype(x.dtype) / keep
    return x * mask, mask


def _expected_shapes(config: ModelConfig) -> dict[str, tuple[int, ...]]:
    d = config.d_model
    m = config.mlp_dim
    shapes: dict[str, tuple[int, ...]] = {
        "wte": (config.vocab_size, d),
        "wpe": (config.max_seq_len, d),
        "ln_f_g": (d,),
        "ln_f_b": (d,),
    }
    for layer in range(config.n_layers):
        pre = f"layers.{layer}."
        shapes.update(
            {
                pre + "ln1_g": (d,),
                pre + "ln1_b": (d,),
                pre + "attn_qkv_w": (d, 3 * d),
                pre + "attn_qkv_b": (3 * d,),
                pre + "attn_out_w": (d, d),
                pre + "attn_out_b": (d,),
                pre + "ln2_g": (d,),
                pre + "ln2_b": (d,),
                pre + "mlp_fc_w": (d, m),
                pre + "mlp_fc_b": (m,),
                pre + "mlp_proj_w": (m, d),
                pre + "mlp_proj_b": (d,),
            }
        )
    return shapes


def cross_entropy_loss(logits: np.ndarray, targets: np.ndarray):
    """Mean next-token cross entropy and its gradient with respect to logits."""
    logits = np.asarray(logits)
    targets = np.asarray(targets, dtype=np.int64)
    if logits.ndim != 3:
        raise ValueError("logits must have shape [batch, steps, vocab]")
    batch, steps, vocab = logits.shape
    if targets.shape != (batch, steps):
        raise ValueError("targets must have shape [batch, steps]")
    if np.any(targets < 0) or np.any(targets >= vocab):
        raise ValueError("target id out of range")
    flat = logits.reshape(-1, vocab)
    maximum = np.max(flat, axis=1, keepdims=True)
    shifted = flat - maximum
    log_normalizer = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    log_probs = shifted - log_normalizer
    n = batch * steps
    rows = np.arange(n)
    target_flat = targets.reshape(-1)
    loss = -log_probs[rows, target_flat].mean()
    probs = np.exp(log_probs)
    probs[rows, target_flat] -= 1.0
    dlogits = (probs / n).reshape(batch, steps, vocab)
    return float(loss), dlogits.astype(logits.dtype, copy=False)


class GPT:
    """Decoder-only transformer with pre-norm blocks and tied input/output embeddings."""

    def __init__(self, config: ModelConfig, seed: int = 1337):
        self.config = config
        self.params = self._init_params(seed)

    def _init_params(self, seed: int) -> dict[str, np.ndarray]:
        cfg = self.config
        rng = np.random.default_rng(seed)
        d = cfg.d_model
        p: dict[str, np.ndarray] = {}
        p["wte"] = rng.normal(0.0, 0.02, (cfg.vocab_size, d)).astype(np.float32)
        p["wpe"] = rng.normal(0.0, 0.02, (cfg.max_seq_len, d)).astype(np.float32)
        residual_std = 0.02 / math.sqrt(2.0 * cfg.n_layers)
        for layer in range(cfg.n_layers):
            pre = f"layers.{layer}."
            p[pre + "ln1_g"] = np.ones(d, dtype=np.float32)
            p[pre + "ln1_b"] = np.zeros(d, dtype=np.float32)
            p[pre + "attn_qkv_w"] = rng.normal(0.0, 0.02, (d, 3 * d)).astype(np.float32)
            p[pre + "attn_qkv_b"] = np.zeros(3 * d, dtype=np.float32)
            p[pre + "attn_out_w"] = rng.normal(0.0, residual_std, (d, d)).astype(np.float32)
            p[pre + "attn_out_b"] = np.zeros(d, dtype=np.float32)
            p[pre + "ln2_g"] = np.ones(d, dtype=np.float32)
            p[pre + "ln2_b"] = np.zeros(d, dtype=np.float32)
            p[pre + "mlp_fc_w"] = rng.normal(0.0, 0.02, (d, cfg.mlp_dim)).astype(np.float32)
            p[pre + "mlp_fc_b"] = np.zeros(cfg.mlp_dim, dtype=np.float32)
            p[pre + "mlp_proj_w"] = rng.normal(0.0, residual_std, (cfg.mlp_dim, d)).astype(np.float32)
            p[pre + "mlp_proj_b"] = np.zeros(d, dtype=np.float32)
        p["ln_f_g"] = np.ones(d, dtype=np.float32)
        p["ln_f_b"] = np.zeros(d, dtype=np.float32)
        return p

    @classmethod
    def from_params(cls, config: ModelConfig, params: dict, dtype=None) -> "GPT":
        expected = _expected_shapes(config)
        provided = set(params)
        missing = sorted(set(expected) - provided)
        extra = sorted(provided - set(expected))
        if missing or extra:
            raise ValueError(f"parameter mismatch: missing={missing}, extra={extra}")
        obj = cls.__new__(cls)
        obj.config = config
        obj.params = {}
        for name, shape in expected.items():
            arr = np.asarray(params[name])
            if arr.shape != shape:
                raise ValueError(f"parameter {name} has shape {arr.shape}, expected {shape}")
            if arr.dtype.kind != "f":
                arr = arr.astype(np.float32)
            if dtype is not None:
                arr = arr.astype(dtype, copy=False)
            obj.params[name] = np.array(arr, copy=True)
        return obj

    @property
    def dtype(self):
        return self.params["wte"].dtype

    @property
    def attn_scale(self) -> float:
        return 1.0 / math.sqrt(self.config.head_dim)

    def parameter_count(self) -> int:
        return int(sum(arr.size for arr in self.params.values()))

    def forward_train(self, tokens: np.ndarray, rng: np.random.Generator | None = None):
        tokens = np.asarray(tokens, dtype=np.int64)
        if tokens.ndim != 2:
            raise ValueError("tokens must have shape [batch, steps]")
        batch, steps = tokens.shape
        if not 1 <= steps <= self.config.max_seq_len:
            raise ValueError("steps must be between 1 and max_seq_len")
        if np.any(tokens < 0) or np.any(tokens >= self.config.vocab_size):
            raise ValueError("token id out of range")
        cfg = self.config
        p = self.params
        d = cfg.d_model
        h = cfg.n_heads
        hd = cfg.head_dim
        x = p["wte"][tokens] + p["wpe"][np.arange(steps)]
        x, drop_emb = _dropout(x, cfg.dropout, rng)

        causal = np.triu(np.ones((steps, steps), dtype=bool), k=1)
        layers_cache = []
        for layer in range(cfg.n_layers):
            pre = f"layers.{layer}."
            h1, ln1 = _ln_forward(x, p[pre + "ln1_g"], p[pre + "ln1_b"])
            qkv = h1 @ p[pre + "attn_qkv_w"] + p[pre + "attn_qkv_b"]
            q_flat, k_flat, v_flat = np.split(qkv, 3, axis=-1)
            q = q_flat.reshape(batch, steps, h, hd).transpose(0, 2, 1, 3)
            k = k_flat.reshape(batch, steps, h, hd).transpose(0, 2, 1, 3)
            v = v_flat.reshape(batch, steps, h, hd).transpose(0, 2, 1, 3)
            scores = (q @ k.transpose(0, 1, 3, 2)) * self.attn_scale
            scores = np.where(causal[None, None, :, :], np.asarray(NEG_MASK, dtype=scores.dtype), scores)
            probs = _softmax(scores, axis=-1)
            context_heads = probs @ v
            context = context_heads.transpose(0, 2, 1, 3).reshape(batch, steps, d)
            attn_out = context @ p[pre + "attn_out_w"] + p[pre + "attn_out_b"]
            attn_drop, mask1 = _dropout(attn_out, cfg.dropout, rng)
            x1 = x + attn_drop
            h2, ln2 = _ln_forward(x1, p[pre + "ln2_g"], p[pre + "ln2_b"])
            m_pre = h2 @ p[pre + "mlp_fc_w"] + p[pre + "mlp_fc_b"]
            m_act, m_tanh = _gelu_forward(m_pre)
            m = m_act @ p[pre + "mlp_proj_w"] + p[pre + "mlp_proj_b"]
            m_drop, mask2 = _dropout(m, cfg.dropout, rng)
            x = x1 + m_drop
            layers_cache.append(
                {
                    "h1": h1,
                    "ln1": ln1,
                    "q": q,
                    "k": k,
                    "v": v,
                    "probs": probs,
                    "context": context,
                    "mask1": mask1,
                    "ln2": ln2,
                    "h2": h2,
                    "m_pre": m_pre,
                    "m_tanh": m_tanh,
                    "m_act": m_act,
                    "mask2": mask2,
                }
            )

        hf, lnf = _ln_forward(x, p["ln_f_g"], p["ln_f_b"])
        logits = hf @ p["wte"].T
        cache = {
            "layers": layers_cache,
            "hf": hf,
            "lnf": lnf,
            "tokens": tokens,
            "drop_emb": drop_emb,
        }
        return logits, cache

    def backward(self, dlogits: np.ndarray, cache: dict) -> dict[str, np.ndarray]:
        cfg = self.config
        p = self.params
        d = cfg.d_model
        m_dim = cfg.mlp_dim
        h = cfg.n_heads
        hd = cfg.head_dim
        tokens = cache["tokens"]
        batch, steps = tokens.shape
        dlogits = np.asarray(dlogits)
        if dlogits.shape != (batch, steps, cfg.vocab_size):
            raise ValueError("dlogits shape does not match logits")
        grads = {name: np.zeros_like(value) for name, value in p.items()}

        hf = cache["hf"]
        grads["wte"] += dlogits.reshape(-1, cfg.vocab_size).T @ hf.reshape(-1, d)
        dhf = dlogits @ p["wte"]
        dx, dg, db = _ln_backward(dhf, cache["lnf"], p["ln_f_g"])
        grads["ln_f_g"] += dg
        grads["ln_f_b"] += db

        for layer in range(cfg.n_layers - 1, -1, -1):
            pre = f"layers.{layer}."
            c = cache["layers"][layer]
            # MLP path with residual.
            dm = dx * c["mask2"] if c["mask2"] is not None else dx
            grads[pre + "mlp_proj_b"] += dm.sum(axis=(0, 1))
            grads[pre + "mlp_proj_w"] += c["m_act"].reshape(-1, m_dim).T @ dm.reshape(-1, d)
            dm_act = dm @ p[pre + "mlp_proj_w"].T
            dm_pre = _gelu_backward(c["m_pre"], c["m_tanh"], dm_act)
            grads[pre + "mlp_fc_b"] += dm_pre.sum(axis=(0, 1))
            grads[pre + "mlp_fc_w"] += c["h2"].reshape(-1, d).T @ dm_pre.reshape(-1, m_dim)
            dh2 = dm_pre @ p[pre + "mlp_fc_w"].T
            dx1_ln, dg2, db2 = _ln_backward(dh2, c["ln2"], p[pre + "ln2_g"])
            grads[pre + "ln2_g"] += dg2
            grads[pre + "ln2_b"] += db2
            dx1 = dx + dx1_ln

            # Attention path with residual.
            da = dx1 * c["mask1"] if c["mask1"] is not None else dx1
            grads[pre + "attn_out_b"] += da.sum(axis=(0, 1))
            grads[pre + "attn_out_w"] += c["context"].reshape(-1, d).T @ da.reshape(-1, d)
            dcontext_flat = da @ p[pre + "attn_out_w"].T
            dcontext = dcontext_flat.reshape(batch, steps, h, hd).transpose(0, 2, 1, 3)
            probs = c["probs"]
            q, k, v = c["q"], c["k"], c["v"]
            dprobs = dcontext @ v.transpose(0, 1, 3, 2)
            dv = probs.transpose(0, 1, 3, 2) @ dcontext
            dscores = probs * (dprobs - (dprobs * probs).sum(axis=-1, keepdims=True))
            dscores = dscores * self.attn_scale
            dq = dscores @ k
            dk = dscores.transpose(0, 1, 3, 2) @ q
            dq_flat = dq.transpose(0, 2, 1, 3).reshape(batch, steps, d)
            dk_flat = dk.transpose(0, 2, 1, 3).reshape(batch, steps, d)
            dv_flat = dv.transpose(0, 2, 1, 3).reshape(batch, steps, d)
            dqkv = np.concatenate([dq_flat, dk_flat, dv_flat], axis=-1)
            grads[pre + "attn_qkv_b"] += dqkv.sum(axis=(0, 1))
            grads[pre + "attn_qkv_w"] += c["h1"].reshape(-1, d).T @ dqkv.reshape(-1, 3 * d)
            dh1 = dqkv @ p[pre + "attn_qkv_w"].T
            dx_ln1, dg1, db1 = _ln_backward(dh1, c["ln1"], p[pre + "ln1_g"])
            grads[pre + "ln1_g"] += dg1
            grads[pre + "ln1_b"] += db1
            dx = dx1 + dx_ln1

        dx_emb = dx * cache["drop_emb"] if cache["drop_emb"] is not None else dx
        np.add.at(grads["wte"], tokens, dx_emb)
        grads["wpe"][:steps] += dx_emb.sum(axis=0)
        return grads

    def forward_inference(
        self,
        tokens: np.ndarray,
        *,
        past_kv: list[tuple[np.ndarray, np.ndarray]] | None = None,
        past_lens: np.ndarray | list[int] | None = None,
        valid_mask: np.ndarray | None = None,
        return_cache: bool = False,
    ):
        """Run inference on new tokens, optionally attending to a dense KV view.

        tokens: [batch, steps] token ids. Left-padded positions are allowed when
        valid_mask marks the real tokens. past_kv is a per-layer list of
        (keys, values) with shape [batch, heads, past_steps, head_dim], where
        each sequence's valid past occupies the rightmost past_lens[b] slots.
        Returns (logits, new_kv) where new_kv holds K/V for the new tokens only.
        """
        tokens = np.asarray(tokens)
        if tokens.ndim != 2:
            raise ValueError("tokens must have shape [batch, steps]")
        if tokens.dtype.kind not in "iu":
            raise ValueError("tokens must be an integer array")
        tokens = tokens.astype(np.int64, copy=False)
        batch, steps = tokens.shape
        if steps < 1:
            raise ValueError("steps must be at least 1")
        cfg = self.config
        p = self.params
        d = cfg.d_model
        h = cfg.n_heads
        hd = cfg.head_dim

        if valid_mask is None:
            valid = np.ones((batch, steps), dtype=bool)
        else:
            valid = np.asarray(valid_mask, dtype=bool)
            if valid.shape != (batch, steps):
                raise ValueError("valid_mask shape must match tokens")
        if not np.any(valid):
            raise ValueError("valid_mask must contain at least one real token")

        safe_tokens = np.where(valid, tokens, 0)
        if np.any(safe_tokens < 0) or np.any(safe_tokens >= cfg.vocab_size):
            raise ValueError("token id out of range")

        if past_lens is None:
            plens = np.zeros(batch, dtype=np.int64)
        else:
            plens = np.asarray(past_lens, dtype=np.int64)
            if plens.shape != (batch,):
                raise ValueError("past_lens must have shape [batch]")

        past_steps = 0
        if past_kv is not None:
            if len(past_kv) != cfg.n_layers:
                raise ValueError("past_kv must hold one entry per layer")
            first = past_kv[0][0]
            if first.ndim != 4:
                raise ValueError("past_kv entries must be rank 4")
            past_steps = first.shape[2]
            for layer_kv in past_kv:
                if len(layer_kv) != 2:
                    raise ValueError("each past_kv entry must be (keys, values)")
                for arr in layer_kv:
                    if arr.shape != (batch, h, past_steps, hd):
                        raise ValueError("past_kv has an unexpected shape")
            if np.any(plens < 0) or np.any(plens > past_steps):
                raise ValueError("past_lens must be between 0 and the cached length")
        else:
            if np.any(plens != 0):
                raise ValueError("past_lens must be zero when past_kv is absent")

        local_index = np.cumsum(valid.astype(np.int64), axis=1) - 1
        qpos = np.where(valid, local_index + plens[:, None], -1)
        max_position = int(np.max(qpos))
        if max_position >= cfg.max_seq_len:
            raise ValueError(f"sequence position {max_position} exceeds max_seq_len {cfg.max_seq_len}")

        pos_for_embed = np.where(valid, qpos, 0)
        x = p["wte"][safe_tokens] + p["wpe"][pos_for_embed]

        if past_steps > 0:
            columns = np.arange(past_steps)[None, :]
            past_valid = columns >= (past_steps - plens[:, None])
            past_key_pos = np.where(past_valid, columns - (past_steps - plens[:, None]), -1)
            key_pos = np.concatenate([past_key_pos, qpos], axis=1)
        else:
            key_pos = qpos
        allowed = (
            (key_pos[:, None, None, :] >= 0)
            & (qpos[:, None, :, None] >= 0)
            & (key_pos[:, None, None, :] <= qpos[:, None, :, None])
        )

        new_kv: list[tuple[np.ndarray, np.ndarray]] = []
        for layer in range(cfg.n_layers):
            pre = f"layers.{layer}."
            h1, _ = _ln_forward(x, p[pre + "ln1_g"], p[pre + "ln1_b"])
            qkv = h1 @ p[pre + "attn_qkv_w"] + p[pre + "attn_qkv_b"]
            q_flat, k_flat, v_flat = np.split(qkv, 3, axis=-1)
            q = q_flat.reshape(batch, steps, h, hd).transpose(0, 2, 1, 3)
            k_new = k_flat.reshape(batch, steps, h, hd).transpose(0, 2, 1, 3)
            v_new = v_flat.reshape(batch, steps, h, hd).transpose(0, 2, 1, 3)
            if past_kv is not None and past_steps > 0:
                k_past, v_past = past_kv[layer]
                k_all = np.concatenate([k_past, k_new], axis=2)
                v_all = np.concatenate([v_past, v_new], axis=2)
            else:
                k_all = k_new
                v_all = v_new
            scores = (q @ k_all.transpose(0, 1, 3, 2)) * self.attn_scale
            scores = np.where(allowed, scores, np.asarray(NEG_MASK, dtype=scores.dtype))
            probs = _softmax(scores, axis=-1)
            context_heads = probs @ v_all
            context = context_heads.transpose(0, 2, 1, 3).reshape(batch, steps, d)
            attn_out = context @ p[pre + "attn_out_w"] + p[pre + "attn_out_b"]
            x = x + attn_out
            h2, _ = _ln_forward(x, p[pre + "ln2_g"], p[pre + "ln2_b"])
            m_pre = h2 @ p[pre + "mlp_fc_w"] + p[pre + "mlp_fc_b"]
            m_act, _ = _gelu_forward(m_pre)
            x = x + m_act @ p[pre + "mlp_proj_w"] + p[pre + "mlp_proj_b"]
            if return_cache:
                new_kv.append((k_new, v_new))

        hf, _ = _ln_forward(x, p["ln_f_g"], p["ln_f_b"])
        logits = hf @ p["wte"].T
        return logits, (new_kv if return_cache else None)

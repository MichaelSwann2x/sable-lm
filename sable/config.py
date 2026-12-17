"""Configuration for the Sable decoder-only transformer."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ModelConfig:
    """Shape and dropout settings for the model."""

    vocab_size: int
    d_model: int = 128
    n_layers: int = 3
    n_heads: int = 4
    max_seq_len: int = 128
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.vocab_size, int) or self.vocab_size < 2:
            raise ValueError("vocab_size must be an integer of at least 2")
        if not isinstance(self.d_model, int) or self.d_model < 1:
            raise ValueError("d_model must be a positive integer")
        if not isinstance(self.n_layers, int) or self.n_layers < 1:
            raise ValueError("n_layers must be a positive integer")
        if not isinstance(self.n_heads, int) or self.n_heads < 1:
            raise ValueError("n_heads must be a positive integer")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if not isinstance(self.max_seq_len, int) or self.max_seq_len < 2:
            raise ValueError("max_seq_len must be an integer of at least 2")
        if not isinstance(self.dropout, (int, float)) or not 0.0 <= float(self.dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def mlp_dim(self) -> int:
        return 4 * self.d_model

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> "ModelConfig":
        allowed = {"vocab_size", "d_model", "n_layers", "n_heads", "max_seq_len", "dropout"}
        unknown = set(raw) - allowed
        if unknown:
            raise ValueError(f"unknown config fields: {sorted(unknown)}")
        if "vocab_size" not in raw:
            raise ValueError("config is missing vocab_size")
        return cls(**raw)

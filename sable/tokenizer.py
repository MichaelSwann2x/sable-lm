"""Byte-level BPE tokenizer trained on word-like chunks.

Text is split into chunks with a small regex, each chunk is encoded as UTF-8
bytes, and BPE merges are learned on those byte sequences. Decoding joins the
bytes of each token, so any UTF-8 input round-trips exactly.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

BASE_VOCAB = 256
EOS_ID = 256
SPECIAL_TOKEN = "<|endoftext|>"
TOKEN_PATTERN = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")


def _merge_pair(ids: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    out: list[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i + 1 < n and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return tuple(out)


class BPETokenizer:
    """Byte-level BPE with one end-of-text token at id 256."""

    def __init__(self, merges: list[tuple[int, int]] | list[list[int]]):
        base = BASE_VOCAB + 1
        self.eos_id = EOS_ID
        self.merges: list[tuple[int, int]] = []
        for idx, pair in enumerate(merges):
            if len(pair) != 2:
                raise ValueError(f"merge {idx} does not have two ids")
            a, b = int(pair[0]), int(pair[1])
            next_id = base + idx
            if not (0 <= a < next_id and 0 <= b < next_id):
                raise ValueError(f"merge {idx} references an id that does not exist yet")
            self.merges.append((a, b))
        self.ranks = {pair: idx for idx, pair in enumerate(self.merges)}
        self._token_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(BASE_VOCAB)}
        self._token_bytes[self.eos_id] = b""
        for idx, (a, b) in enumerate(self.merges):
            self._token_bytes[base + idx] = self._token_bytes[a] + self._token_bytes[b]
        self._cache: dict[str, tuple[int, ...]] = {}

    @property
    def vocab_size(self) -> int:
        return BASE_VOCAB + 1 + len(self.merges)

    def __len__(self) -> int:
        return self.vocab_size

    @classmethod
    def train(
        cls,
        text: str,
        vocab_size: int = 768,
        sample_chars: int | None = 300_000,
        min_frequency: int = 2,
    ) -> "BPETokenizer":
        if not isinstance(vocab_size, int) or vocab_size < BASE_VOCAB + 2:
            raise ValueError("vocab_size must be an integer of at least 258")
        sample = text[:sample_chars] if sample_chars is not None else text
        chunk_counts: Counter[str] = Counter()
        for part in sample.split(SPECIAL_TOKEN):
            chunk_counts.update(TOKEN_PATTERN.findall(part))

        words: dict[tuple[int, ...], int] = {}
        for chunk, freq in chunk_counts.items():
            ids = tuple(chunk.encode("utf-8"))
            words[ids] = words.get(ids, 0) + freq

        n_merges = vocab_size - (BASE_VOCAB + 1)
        merges: list[tuple[int, int]] = []
        for _ in range(n_merges):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for ids, freq in words.items():
                for a, b in zip(ids, ids[1:]):
                    pair_counts[(a, b)] += freq
            if not pair_counts:
                break
            best_pair, best_count = min(pair_counts.items(), key=lambda item: (-item[1], item[0]))
            if best_count < min_frequency:
                break
            new_id = BASE_VOCAB + 1 + len(merges)
            merges.append(best_pair)
            merged_words: dict[tuple[int, ...], int] = {}
            for ids, freq in words.items():
                merged = _merge_pair(ids, best_pair, new_id)
                merged_words[merged] = merged_words.get(merged, 0) + freq
            words = merged_words
        return cls(merges)

    def _encode_chunk(self, chunk: str) -> tuple[int, ...]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk.encode("utf-8"))
        if len(ids) > 1 and self.ranks:
            max_rank = len(self.merges)
            while len(ids) > 1:
                best_pos = -1
                best_rank = max_rank
                for i in range(len(ids) - 1):
                    rank = self.ranks.get((ids[i], ids[i + 1]))
                    if rank is not None and rank < best_rank:
                        best_rank = rank
                        best_pos = i
                if best_pos < 0:
                    break
                ids[best_pos : best_pos + 2] = [BASE_VOCAB + 1 + best_rank]
        result = tuple(ids)
        if len(self._cache) < 200_000:
            self._cache[chunk] = result
        return result

    def encode(self, text: str, add_eos: bool = False) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        ids: list[int] = []
        parts = text.split(SPECIAL_TOKEN)
        for index, part in enumerate(parts):
            if index > 0:
                ids.append(self.eos_id)
            for chunk in TOKEN_PATTERN.findall(part):
                ids.extend(self._encode_chunk(chunk))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def token_bytes(self, token_id: int) -> bytes:
        try:
            return self._token_bytes[int(token_id)]
        except (KeyError, ValueError) as exc:
            raise ValueError(f"unknown token id: {token_id}") from exc

    def decode(self, ids: list[int]) -> str:
        out = bytearray()
        for token_id in ids:
            if int(token_id) == self.eos_id:
                continue
            out.extend(self.token_bytes(token_id))
        return out.decode("utf-8", errors="replace")

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "base_vocab": BASE_VOCAB,
            "eos_id": self.eos_id,
            "special_token": SPECIAL_TOKEN,
            "merges": [list(pair) for pair in self.merges],
        }

    @classmethod
    def from_dict(cls, raw: dict) -> "BPETokenizer":
        if raw.get("version") != 1:
            raise ValueError("unsupported tokenizer version")
        if raw.get("base_vocab") != BASE_VOCAB or raw.get("eos_id") != EOS_ID:
            raise ValueError("tokenizer base vocabulary does not match this build")
        if raw.get("special_token") != SPECIAL_TOKEN:
            raise ValueError("tokenizer special token does not match this build")
        merges = raw.get("merges")
        if not isinstance(merges, list):
            raise ValueError("tokenizer file is missing a merges list")
        return cls(merges)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), separators=(",", ":")), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)

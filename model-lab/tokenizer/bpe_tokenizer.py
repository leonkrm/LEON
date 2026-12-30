from collections import Counter
import json
from pathlib import Path
import re

from lab_utils.resources import MemoryBudgetGuard
from tokenizer.base import (
    BaseTokenizer,
    DEFAULT_SPECIAL_TOKENS,
    TokenizerError,
)


# Mathematically complete Unicode partition: letters (optional leading space),
# digits, underscores, whitespace, and punctuation — zero dropped bytes.
_PRETOKEN_RE = re.compile(
    r" ?[^\W\d_]+|\d+|_+|\s+|[^\s\w]+",
    re.UNICODE,
)


def _merge_sequence(
    ids: tuple[int, ...],
    pair: tuple[int, int],
    new_id: int,
) -> tuple[int, ...]:
    a, b = pair
    out: list[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i + 1 < n and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return tuple(out)


class ByteBPETokenizer(BaseTokenizer):
    """Educational, deterministic Byte-Level BPE tokenizer (GPT-2 / Qwen family).

    Architecture:
    - Token IDs 0..255 represent raw UTF-8 bytes -> 0% OOV on any Unicode script
      (Russian, Kazakh, English, Korean, Chinese, source code, emojis).
    - Special tokens occupy IDs 256..(256 + len(special_tokens) - 1).
    - Learned BPE merge tokens occupy IDs >= 256 + len(special_tokens).
    - Deterministic tie-breaking on pair frequencies guarantees exact
      reproducibility across repeated runs.
    """

    def __init__(
        self,
        *,
        target_vocab_size: int = 512,
        min_pair_frequency: int = 2,
        special_tokens: tuple[str, ...] = DEFAULT_SPECIAL_TOKENS,
        memory_guard: MemoryBudgetGuard | None = None,
    ) -> None:
        if len(set(special_tokens)) != len(special_tokens):
            raise TokenizerError("special_tokens must be unique")
        for req in ("<pad>", "<unk>", "<bos>", "<eos>"):
            if req not in special_tokens:
                raise TokenizerError(f"Missing required special token '{req}'")

        self.special_tokens = tuple(special_tokens)
        self.base_vocab_size = 256 + len(self.special_tokens)
        if target_vocab_size < self.base_vocab_size:
            raise TokenizerError(
                f"target_vocab_size ({target_vocab_size}) must be at least "
                f"{self.base_vocab_size} (256 raw bytes + {len(self.special_tokens)} special tokens)"
            )
        if min_pair_frequency < 1:
            raise TokenizerError("min_pair_frequency must be at least 1")

        self.target_vocab_size = target_vocab_size
        self.min_pair_frequency = min_pair_frequency
        self._memory_guard = memory_guard or MemoryBudgetGuard()

        self._special_to_id: dict[str, int] = {
            tok: 256 + idx for idx, tok in enumerate(self.special_tokens)
        }
        self._id_to_special: dict[int, str] = {
            idx: tok for tok, idx in self._special_to_id.items()
        }
        # Byte representation for every non-special token ID
        self._vocab_bytes: dict[int, bytes] = {b: bytes([b]) for b in range(256)}
        # Ordered merge rules: (left_id, right_id) -> merged_id
        self.merges: list[tuple[int, int, int]] = []
        self._merge_rank: dict[tuple[int, int], tuple[int, int]] = {}

    @property
    def vocab_size(self) -> int:
        return self.base_vocab_size + len(self.merges)

    @property
    def pad_id(self) -> int:
        return self._special_to_id["<pad>"]

    @property
    def unk_id(self) -> int:
        return self._special_to_id["<unk>"]

    @property
    def bos_id(self) -> int:
        return self._special_to_id["<bos>"]

    @property
    def eos_id(self) -> int:
        return self._special_to_id["<eos>"]

    def train(self, texts: list[str]) -> None:
        if not isinstance(texts, list) or not texts:
            raise TokenizerError("Training corpus must be a non-empty list of strings")

        total_bytes = 0
        chunk_counts: Counter[tuple[int, ...]] = Counter()
        for item in texts:
            if not isinstance(item, str):
                raise TokenizerError("All training corpus items must be strings")
            encoded_len = len(item.encode("utf-8"))
            total_bytes += encoded_len
            for chunk in _PRETOKEN_RE.findall(item):
                byte_seq = tuple(chunk.encode("utf-8"))
                if byte_seq:
                    chunk_counts[byte_seq] += 1

        if total_bytes == 0:
            raise TokenizerError("Training corpus cannot contain only empty strings")
        self._memory_guard.check_corpus_size(total_bytes)
        self._memory_guard.check_system_memory()

        # Reset learned merges for clean training
        self._vocab_bytes = {b: bytes([b]) for b in range(256)}
        self.merges = []
        self._merge_rank = {}

        max_merges = self.target_vocab_size - self.base_vocab_size
        next_id = self.base_vocab_size

        for rank in range(max_merges):
            pair_freqs: Counter[tuple[int, int]] = Counter()
            for seq, freq in chunk_counts.items():
                if len(seq) < 2:
                    continue
                for i in range(len(seq) - 1):
                    pair_freqs[(seq[i], seq[i + 1])] += freq

            if not pair_freqs:
                break

            # Deterministic selection: highest frequency, tie-break by smallest pair tuple
            best_pair, best_freq = min(
                pair_freqs.items(),
                key=lambda kv: (-kv[1], kv[0]),
            )
            if best_freq < self.min_pair_frequency:
                break

            merged_bytes = (
                self._vocab_bytes[best_pair[0]] + self._vocab_bytes[best_pair[1]]
            )
            self._vocab_bytes[next_id] = merged_bytes
            self.merges.append((best_pair[0], best_pair[1], next_id))
            self._merge_rank[best_pair] = (rank, next_id)

            updated_chunks: Counter[tuple[int, ...]] = Counter()
            for seq, freq in chunk_counts.items():
                if len(seq) >= 2:
                    seq = _merge_sequence(seq, best_pair, next_id)
                updated_chunks[seq] += freq
            chunk_counts = updated_chunks
            next_id += 1

    def _encode_chunk(self, chunk: str) -> list[int]:
        ids = list(chunk.encode("utf-8"))
        if len(ids) < 2 or not self._merge_rank:
            return ids

        while len(ids) >= 2:
            best_rank: int | None = None
            best_pair: tuple[int, int] | None = None
            best_new_id: int = -1

            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rule = self._merge_rank.get(pair)
                if rule is not None:
                    rank, new_id = rule
                    if best_rank is None or rank < best_rank:
                        best_rank = rank
                        best_pair = pair
                        best_new_id = new_id

            if best_pair is None:
                break

            a, b = best_pair
            merged: list[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                    merged.append(best_new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged

        return ids

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
        max_length: int | None = None,
    ) -> list[int]:
        if not isinstance(text, str):
            raise TokenizerError("encode() input must be a string")
        if max_length is not None and max_length < 1:
            raise TokenizerError("max_length must be at least 1")

        ids: list[int] = []
        if add_bos:
            ids.append(self.bos_id)
        for chunk in _PRETOKEN_RE.findall(text):
            ids.extend(self._encode_chunk(chunk))
        if add_eos:
            ids.append(self.eos_id)
        if max_length is not None:
            ids = ids[:max_length]
        return ids

    def decode(
        self,
        token_ids: list[int],
        *,
        skip_special_tokens: bool = True,
    ) -> str:
        if not isinstance(token_ids, list):
            raise TokenizerError("decode() input must be a list of integers")

        out_parts: list[str] = []
        byte_buffer = bytearray()

        def _flush_bytes() -> None:
            if byte_buffer:
                out_parts.append(byte_buffer.decode("utf-8", errors="replace"))
                byte_buffer.clear()

        for tid in token_ids:
            if not isinstance(tid, int):
                raise TokenizerError(f"Token ID must be int, got {type(tid).__name__}")
            if tid in self._id_to_special:
                if not skip_special_tokens:
                    _flush_bytes()
                    out_parts.append(self._id_to_special[tid])
                continue
            token_bytes = self._vocab_bytes.get(tid)
            if token_bytes is None:
                raise TokenizerError(f"Unknown token ID: {tid}")
            byte_buffer.extend(token_bytes)

        _flush_bytes()
        return "".join(out_parts)

    def inspect_token_bytes(self, token_id: int) -> bytes:
        if token_id not in self._vocab_bytes:
            raise TokenizerError(f"Token ID {token_id} is not a byte/merged token")
        return self._vocab_bytes[token_id]

    def save(self, path: str | Path) -> None:
        payload = {
            "type": "ByteBPETokenizer",
            "target_vocab_size": self.target_vocab_size,
            "min_pair_frequency": self.min_pair_frequency,
            "special_tokens": list(self.special_tokens),
            "merges": [[a, b, new_id] for a, b, new_id in self.merges],
        }
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw.get("type") != "ByteBPETokenizer":
            raise TokenizerError("Invalid ByteBPETokenizer checkpoint format")
        tok = cls(
            target_vocab_size=int(raw["target_vocab_size"]),
            min_pair_frequency=int(raw["min_pair_frequency"]),
            special_tokens=tuple(raw["special_tokens"]),
        )
        for rank, triple in enumerate(raw["merges"]):
            a, b, new_id = int(triple[0]), int(triple[1]), int(triple[2])
            tok._vocab_bytes[new_id] = tok._vocab_bytes[a] + tok._vocab_bytes[b]
            tok.merges.append((a, b, new_id))
            tok._merge_rank[(a, b)] = (rank, new_id)
        return tok

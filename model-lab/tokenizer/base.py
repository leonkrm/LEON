from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


DEFAULT_SPECIAL_TOKENS: tuple[str, ...] = ("<pad>", "<unk>", "<bos>", "<eos>")


class TokenizerError(ValueError):
    """Raised on invalid tokenizer configuration, input, or state."""


@dataclass(frozen=True)
class EncodedBatch:
    """Rectangular batch output with explicit shape metadata for downstream models."""

    input_ids: list[list[int]]
    attention_mask: list[list[int]]

    @property
    def shape(self) -> tuple[int, int]:
        if not self.input_ids:
            return (0, 0)
        return (len(self.input_ids), len(self.input_ids[0]))


class BaseTokenizer(ABC):
    """Common research interface for all LEON Model Lab tokenizers."""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Total number of tokens in vocabulary."""

    @property
    @abstractmethod
    def pad_id(self) -> int:
        """Token ID used for right-padding sequences in batches."""

    @property
    @abstractmethod
    def unk_id(self) -> int:
        """Token ID for out-of-vocabulary tokens (unused by lossless byte BPE)."""

    @property
    @abstractmethod
    def bos_id(self) -> int:
        """Beginning-of-sequence special token ID."""

    @property
    @abstractmethod
    def eos_id(self) -> int:
        """End-of-sequence special token ID."""

    @abstractmethod
    def train(self, texts: list[str]) -> None:
        """Learn vocabulary / merges from a list of training texts."""

    @abstractmethod
    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
        max_length: int | None = None,
    ) -> list[int]:
        """Convert text into a list of integer token IDs."""

    @abstractmethod
    def decode(
        self,
        token_ids: list[int],
        *,
        skip_special_tokens: bool = True,
    ) -> str:
        """Reconstruct text from integer token IDs."""

    def encode_batch(
        self,
        texts: list[str],
        *,
        add_bos: bool = False,
        add_eos: bool = False,
        max_length: int | None = None,
        pad_to_max_length: bool = True,
    ) -> EncodedBatch:
        """Encode a list of texts into a padded rectangular (B, T) batch."""
        if not isinstance(texts, list):
            raise TokenizerError("texts must be a list of strings")
        if not texts:
            return EncodedBatch(input_ids=[], attention_mask=[])
        if max_length is not None and max_length < 1:
            raise TokenizerError("max_length must be at least 1")

        encoded = [
            self.encode(
                text,
                add_bos=add_bos,
                add_eos=add_eos,
                max_length=max_length,
            )
            for text in texts
        ]

        if not pad_to_max_length:
            masks = [[1] * len(seq) for seq in encoded]
            return EncodedBatch(input_ids=encoded, attention_mask=masks)

        target_len = (
            max_length
            if max_length is not None
            else max((len(seq) for seq in encoded), default=0)
        )
        padded_ids: list[list[int]] = []
        attention_masks: list[list[int]] = []
        for seq in encoded:
            trimmed = seq[:target_len]
            pad_count = target_len - len(trimmed)
            padded_ids.append(trimmed + [self.pad_id] * pad_count)
            attention_masks.append([1] * len(trimmed) + [0] * pad_count)

        return EncodedBatch(input_ids=padded_ids, attention_mask=attention_masks)

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Serialize tokenizer vocabulary and configuration to JSON."""

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path) -> "BaseTokenizer":
        """Restore a serialized tokenizer from JSON."""

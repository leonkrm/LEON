import json
from pathlib import Path

from lab_utils.resources import MemoryBudgetGuard
from tokenizer.base import (
    BaseTokenizer,
    DEFAULT_SPECIAL_TOKENS,
    TokenizerError,
)


class CharTokenizer(BaseTokenizer):
    """Deterministic character-level baseline tokenizer for comparison against BPE.

    Properties:
    - Simple 1-to-1 Unicode code point mapping.
    - Suffers from OOV (<unk>) on unseen characters outside training corpus.
    - Produces long sequence lengths (1 token per character).
    """

    def __init__(
        self,
        *,
        special_tokens: tuple[str, ...] = DEFAULT_SPECIAL_TOKENS,
        memory_guard: MemoryBudgetGuard | None = None,
    ) -> None:
        if len(set(special_tokens)) != len(special_tokens):
            raise TokenizerError("special_tokens must be unique")
        for req in ("<pad>", "<unk>", "<bos>", "<eos>"):
            if req not in special_tokens:
                raise TokenizerError(f"Missing required special token '{req}'")
        self.special_tokens = tuple(special_tokens)
        self._memory_guard = memory_guard or MemoryBudgetGuard()
        self._token_to_id: dict[str, int] = {
            tok: idx for idx, tok in enumerate(self.special_tokens)
        }
        self._id_to_token: dict[int, str] = {
            idx: tok for idx, tok in enumerate(self.special_tokens)
        }
        self._trained = False

    @property
    def vocab_size(self) -> int:
        return len(self._token_to_id)

    @property
    def pad_id(self) -> int:
        return self._token_to_id["<pad>"]

    @property
    def unk_id(self) -> int:
        return self._token_to_id["<unk>"]

    @property
    def bos_id(self) -> int:
        return self._token_to_id["<bos>"]

    @property
    def eos_id(self) -> int:
        return self._token_to_id["<eos>"]

    def train(self, texts: list[str]) -> None:
        if not isinstance(texts, list) or not texts:
            raise TokenizerError("Training corpus must be a non-empty list of strings")
        total_bytes = 0
        chars: set[str] = set()
        for item in texts:
            if not isinstance(item, str):
                raise TokenizerError("All training corpus items must be strings")
            total_bytes += len(item.encode("utf-8"))
            chars.update(item)

        if total_bytes == 0:
            raise TokenizerError("Training corpus cannot contain only empty strings")
        self._memory_guard.check_corpus_size(total_bytes)
        self._memory_guard.check_system_memory()

        self._token_to_id = {
            tok: idx for idx, tok in enumerate(self.special_tokens)
        }
        for ch in sorted(chars):
            if ch not in self._token_to_id:
                self._token_to_id[ch] = len(self._token_to_id)
        self._id_to_token = {idx: tok for tok, idx in self._token_to_id.items()}
        self._trained = True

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
        for ch in text:
            ids.append(self._token_to_id.get(ch, self.unk_id))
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
        special_set = set(self.special_tokens)
        pieces: list[str] = []
        for tid in token_ids:
            if not isinstance(tid, int) or tid not in self._id_to_token:
                raise TokenizerError(f"Unknown or invalid token ID: {tid!r}")
            token = self._id_to_token[tid]
            if skip_special_tokens and token in special_set:
                continue
            pieces.append(token)
        return "".join(pieces)

    def save(self, path: str | Path) -> None:
        payload = {
            "type": "CharTokenizer",
            "special_tokens": list(self.special_tokens),
            "token_to_id": self._token_to_id,
        }
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw.get("type") != "CharTokenizer":
            raise TokenizerError("Invalid CharTokenizer checkpoint format")
        tok = cls(special_tokens=tuple(raw["special_tokens"]))
        tok._token_to_id = {str(k): int(v) for k, v in raw["token_to_id"].items()}
        tok._id_to_token = {v: k for k, v in tok._token_to_id.items()}
        tok._trained = True
        return tok

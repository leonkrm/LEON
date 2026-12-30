from dataclasses import asdict, dataclass

from tokenizer.base import BaseTokenizer


@dataclass(frozen=True)
class LanguageTokenMetrics:
    language: str
    total_chars: int
    total_utf8_bytes: int
    total_words: int
    total_tokens: int
    bytes_per_token: float
    chars_per_token: float
    tokens_per_word: float
    oov_rate: float
    roundtrip_exact_rate: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def evaluate_tokenizer_on_samples(
    tokenizer: BaseTokenizer,
    samples_by_language: dict[str, list[str]],
) -> dict[str, object]:
    """Compute compression, fertility, OOV, and lossless roundtrip metrics."""
    per_language: dict[str, dict[str, object]] = {}

    agg_chars = 0
    agg_bytes = 0
    agg_words = 0
    agg_tokens = 0
    agg_unk = 0
    agg_exact = 0
    agg_samples = 0

    for lang, texts in samples_by_language.items():
        chars = 0
        utf8_bytes = 0
        words = 0
        tokens = 0
        unk_count = 0
        exact_matches = 0

        for text in texts:
            ids = tokenizer.encode(text)
            decoded = tokenizer.decode(ids, skip_special_tokens=True)
            chars += len(text)
            utf8_bytes += len(text.encode("utf-8"))
            words += max(1, len(text.split()))
            tokens += len(ids)
            unk_count += sum(1 for tid in ids if tid == tokenizer.unk_id)
            if decoded == text:
                exact_matches += 1

        safe_tokens = max(1, tokens)
        safe_words = max(1, words)
        safe_samples = max(1, len(texts))

        metrics = LanguageTokenMetrics(
            language=lang,
            total_chars=chars,
            total_utf8_bytes=utf8_bytes,
            total_words=words,
            total_tokens=tokens,
            bytes_per_token=round(utf8_bytes / safe_tokens, 3),
            chars_per_token=round(chars / safe_tokens, 3),
            tokens_per_word=round(tokens / safe_words, 3),
            oov_rate=round(unk_count / safe_tokens, 4),
            roundtrip_exact_rate=round(exact_matches / safe_samples, 4),
        )
        per_language[lang] = metrics.to_dict()

        agg_chars += chars
        agg_bytes += utf8_bytes
        agg_words += words
        agg_tokens += tokens
        agg_unk += unk_count
        agg_exact += exact_matches
        agg_samples += len(texts)

    safe_agg_tokens = max(1, agg_tokens)
    return {
        "vocab_size": tokenizer.vocab_size,
        "overall": {
            "total_chars": agg_chars,
            "total_utf8_bytes": agg_bytes,
            "total_tokens": agg_tokens,
            "bytes_per_token": round(agg_bytes / safe_agg_tokens, 3),
            "chars_per_token": round(agg_chars / safe_agg_tokens, 3),
            "tokens_per_word": round(agg_tokens / max(1, agg_words), 3),
            "oov_rate": round(agg_unk / safe_agg_tokens, 4),
            "roundtrip_exact_rate": round(agg_exact / max(1, agg_samples), 4),
        },
        "by_language": per_language,
    }

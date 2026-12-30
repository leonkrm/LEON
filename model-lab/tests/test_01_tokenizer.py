import ast
from pathlib import Path

import pytest

from lab_utils import (
    HardwareLimits,
    LabResourceLimitError,
    MemoryBudgetGuard,
    ResourceSnapshot,
    canonical_json_hash,
)
from tokenizer import (
    ByteBPETokenizer,
    CharTokenizer,
    TokenizerError,
)
from tokenizer.experiment_01 import (
    EVAL_SAMPLES,
    TRAIN_CORPUS,
    run_tokenizer_experiment,
)


def test_tokenizer_input_validation_and_resource_guard() -> None:
    # 1. Invalid vocab_size below 256 bytes + 4 special tokens = 260
    with pytest.raises(TokenizerError, match="at least 260"):
        ByteBPETokenizer(target_vocab_size=128)

    with pytest.raises(TokenizerError, match="min_pair_frequency"):
        ByteBPETokenizer(target_vocab_size=300, min_pair_frequency=0)

    # 2. Empty or non-string corpus rejected
    bpe = ByteBPETokenizer(target_vocab_size=300)
    char = CharTokenizer()
    for tok in (bpe, char):
        with pytest.raises(TokenizerError):
            tok.train([])
        with pytest.raises(TokenizerError):
            tok.train(["", ""])
        with pytest.raises(TokenizerError):
            tok.train([123])  # type: ignore[list-item]
        with pytest.raises(TokenizerError):
            tok.encode(123)  # type: ignore[arg-type]
        with pytest.raises(TokenizerError):
            tok.decode("not-a-list")  # type: ignore[arg-type]
        with pytest.raises(TokenizerError):
            tok.decode([999999])
        with pytest.raises(TokenizerError):
            tok.encode("hello", max_length=0)

    # 3. MemoryBudgetGuard rejects oversized corpus & low RAM/VRAM
    tiny_guard = MemoryBudgetGuard(HardwareLimits(max_corpus_bytes=32))
    guarded_bpe = ByteBPETokenizer(
        target_vocab_size=280,
        memory_guard=tiny_guard,
    )
    with pytest.raises(LabResourceLimitError, match="Corpus size"):
        guarded_bpe.train(["A" * 100])

    ram_guard = MemoryBudgetGuard(HardwareLimits(min_free_ram_mb=2048))
    with pytest.raises(LabResourceLimitError, match="Available RAM"):
        ram_guard.check_system_memory(
            snapshot=ResourceSnapshot(
                process_rss_mb=200.0,
                available_ram_mb=512,
                vram_used_mb=1000,
                vram_free_mb=5000,
                vram_total_mb=6144,
            )
        )

    vram_guard = MemoryBudgetGuard(HardwareLimits(max_vram_used_mb=4500))
    with pytest.raises(LabResourceLimitError, match="GPU VRAM"):
        vram_guard.check_system_memory(
            snapshot=ResourceSnapshot(
                process_rss_mb=200.0,
                available_ram_mb=8000,
                vram_used_mb=5400,
                vram_free_mb=700,
                vram_total_mb=6144,
            ),
            require_gpu=True,
        )


def test_byte_bpe_lossless_multilingual_roundtrip_and_output_bounds() -> None:
    bpe = ByteBPETokenizer(target_vocab_size=400, min_pair_frequency=2)
    bpe.train(TRAIN_CORPUS)

    assert 260 < bpe.vocab_size <= 400

    # Test all 5 LEON languages + unseen rare symbols + emojis + code + empty string
    probes = [
        "",
        "Привет, Леон! Это тест байтового BPE — 2026 🚀.",
        "Сәлем, Леон! Қазақ тіліндегі ә, і, ң, ғ, ү, ұ, қ, ө, һ әріптері.",
        "Hello LEON! Zero out-of-vocabulary tokens guaranteed.",
        "안녕하세요 레온! 한국어 유니코드 무손실 테스트.",
        "你好莱昂！中文多字节UTF-8无损编解码测试。",
        "def encode_batch(max_length: int = 64) -> int:\n    return max_length * 2  # snake_case\n",
    ]
    for text in probes:
        ids = bpe.encode(text, add_bos=True, add_eos=True)
        assert ids[0] == bpe.bos_id
        assert ids[-1] == bpe.eos_id
        assert all(isinstance(tid, int) and 0 <= tid < bpe.vocab_size for tid in ids)
        assert bpe.unk_id not in ids
        assert bpe.decode(ids, skip_special_tokens=True) == text

        with_special = bpe.decode(ids, skip_special_tokens=False)
        assert with_special.startswith("<bos>")
        assert with_special.endswith("<eos>")


def test_char_tokenizer_baseline_and_oov_behavior() -> None:
    char = CharTokenizer()
    char.train(["hello world", "привет мир"])

    # In-vocabulary roundtrip is exact
    ids = char.encode("hello привет")
    assert char.unk_id not in ids
    assert char.decode(ids) == "hello привет"

    # Unseen characters map to <unk> (demonstrating why Byte-BPE is superior)
    unseen_ids = char.encode("🚀中文")
    assert unseen_ids == [char.unk_id, char.unk_id, char.unk_id]


def test_batch_encoding_dimensions_padding_truncation_and_masks() -> None:
    bpe = ByteBPETokenizer(target_vocab_size=340)
    bpe.train(TRAIN_CORPUS)

    texts = [
        "Hi",
        "LEON Model Lab tokenizer batch dimension test!",
        "Леон",
    ]

    # 1. Dynamic padding to longest in batch -> rectangular (B, T)
    batch = bpe.encode_batch(texts, add_bos=True, add_eos=True, pad_to_max_length=True)
    bsz, seq_len = batch.shape
    assert bsz == 3
    assert seq_len >= 4
    assert all(len(row) == seq_len for row in batch.input_ids)
    assert all(len(mask) == seq_len for mask in batch.attention_mask)

    for row, mask in zip(batch.input_ids, batch.attention_mask):
        for tid, m in zip(row, mask):
            if m == 0:
                assert tid == bpe.pad_id
            else:
                assert tid != bpe.pad_id

    # 2. Fixed max_length enforces exact (B, max_length) truncation + padding
    fixed = bpe.encode_batch(
        texts,
        add_bos=True,
        add_eos=True,
        max_length=12,
        pad_to_max_length=True,
    )
    assert fixed.shape == (3, 12)
    assert all(len(row) == 12 for row in fixed.input_ids)
    assert all(len(mask) == 12 for mask in fixed.attention_mask)

    # Empty batch returns (0, 0)
    assert bpe.encode_batch([]).shape == (0, 0)


def test_reproducibility_and_serialization_roundtrip(tmp_path: Path) -> None:
    bpe_a = ByteBPETokenizer(target_vocab_size=360, min_pair_frequency=2)
    bpe_b = ByteBPETokenizer(target_vocab_size=360, min_pair_frequency=2)

    bpe_a.train(TRAIN_CORPUS)
    bpe_b.train(TRAIN_CORPUS)

    # Identical merges, vocab size, and token IDs across independent runs
    assert bpe_a.merges == bpe_b.merges
    assert bpe_a.vocab_size == bpe_b.vocab_size

    sample = "Леон — local AI platform 🚀 2026"
    assert bpe_a.encode(sample) == bpe_b.encode(sample)

    # Save & load preserves exact behavior and byte-for-byte checkpoint hash
    ckpt_a = tmp_path / "bpe_a.json"
    ckpt_b = tmp_path / "bpe_b.json"
    bpe_a.save(ckpt_a)
    bpe_b.save(ckpt_b)
    assert ckpt_a.read_text(encoding="utf-8") == ckpt_b.read_text(encoding="utf-8")

    restored = ByteBPETokenizer.load(ckpt_a)
    assert restored.merges == bpe_a.merges
    assert restored.encode(sample) == bpe_a.encode(sample)
    assert restored.decode(restored.encode(sample)) == sample

    # CharTokenizer save & load roundtrip
    char = CharTokenizer()
    char.train(TRAIN_CORPUS)
    char_ckpt = tmp_path / "char.json"
    char.save(char_ckpt)
    char_loaded = CharTokenizer.load(char_ckpt)
    assert char_loaded.encode("LEON") == char.encode("LEON")


def test_small_experiment_runs_and_bpe_compression_improves(tmp_path: Path) -> None:
    out_dir = tmp_path / "exp_01"
    run = run_tokenizer_experiment(
        output_dir=out_dir,
        bpe_vocab_sizes=(260, 340, 460),
        seed=42,
    )

    assert (out_dir / "config.json").exists()
    assert (out_dir / "results.json").exists()

    runs = {r["name"]: r for r in run["results"]["runs"]}
    assert "CharTokenizer" in runs
    assert "ByteBPE-260" in runs
    assert "ByteBPE-340" in runs
    assert "ByteBPE-460" in runs

    # Every Byte-BPE run must have 0% OOV and 100% lossless roundtrip across all 6 eval suites
    for name in ("ByteBPE-260", "ByteBPE-340", "ByteBPE-460"):
        ov = runs[name]["metrics"]["overall"]
        assert ov["oov_rate"] == 0.0
        assert ov["roundtrip_exact_rate"] == 1.0

    # Larger BPE vocabularies compress the evaluation set into strictly fewer tokens
    tok_260 = runs["ByteBPE-260"]["metrics"]["overall"]["total_tokens"]
    tok_340 = runs["ByteBPE-340"]["metrics"]["overall"]["total_tokens"]
    tok_460 = runs["ByteBPE-460"]["metrics"]["overall"]["total_tokens"]
    assert tok_460 < tok_340 < tok_260

    # Config hash is deterministic
    h1 = canonical_json_hash(run["config"])
    h2 = canonical_json_hash(run["config"])
    assert h1 == h2


def test_model_lab_is_completely_isolated_from_leon_core() -> None:
    """Architectural guard: model-lab/ must never import from LEON Core, modules, or apps."""
    lab_root = Path(__file__).resolve().parents[1]
    forbidden = {"core", "modules", "apps"}
    py_files = sorted(lab_root.rglob("*.py"))
    assert len(py_files) >= 6

    for path in py_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".", 1)[0] not in forbidden, (
                        f"{path} imports forbidden LEON Core module {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".", 1)[0] not in forbidden, (
                    f"{path} imports forbidden LEON Core module {node.module}"
                )

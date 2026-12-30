from pathlib import Path
from typing import Any

from lab_utils import (
    ResourceTracker,
    save_experiment_artifacts,
    set_global_seed,
)
from tokenizer.bpe_tokenizer import ByteBPETokenizer
from tokenizer.char_tokenizer import CharTokenizer
from tokenizer.metrics import evaluate_tokenizer_on_samples


# Compact, deterministic multilingual + code research corpus (zero external downloads)
TRAIN_CORPUS: list[str] = [
    # Russian
    "Леон — это локальная модульная платформа искусственного интеллекта для работы на ноутбуке.",
    "Токенизация преобразует текст в последовательность числовых идентификаторов для трансформера.",
    "Алгоритм байтового BPE объединяет наиболее частые пары символов и байтов без потери информации.",
    "Локальные модели помогают сохранять приватность данных и работают без облачных сервисов.",
    "Память, знания, агенты и речь взаимодействуют через единый программный интерфейс ядра.",
    "Контроль использования оперативной и видеопамяти критичен на ноутбуке с шестью гигабайтами VRAM.",
    # Kazakh
    "Леон — жергілікті жасанды интеллект көмекшісі және автономды агенттер платформасы.",
    "Токенизатор мәтінді сандық токендерге бөліп, тілдік модельге ыңғайлы түрде жеткізеді.",
    "Байт деңгейіндегі BPE әдісі қазақ, орыс, ағылшын, корей және қытай тілдерін бірдей қолдайды.",
    "Жүйелік ресурстарды үнемдеу және эксперименттердің қайталануын қамтамасыз ету өте маңызды.",
    # English
    "LEON is a local-first modular AI companion and autonomous agent platform built in Python.",
    "Byte-level BPE starts from 256 UTF-8 bytes and iteratively merges the most frequent adjacent pairs.",
    "Reproducible experiments record configuration hashes, random seeds, memory usage, and runtime.",
    "A smaller token sequence length reduces quadratic self-attention compute inside a Transformer.",
    "Compression ratio and token fertility vary significantly across scripts and vocabulary sizes.",
    # Korean
    "레온은 로컬 환경에서 동작하는 모듈형 인공지능 플랫폼입니다.",
    "바이트 수준 BPE 토크나이저는 알 수 없는 토큰 없이 모든 유니코드 문자를 처리합니다.",
    "재현 가능한 실험을 위해 설정과 메모리 사용량 및 실행 시간을 기록합니다.",
    # Chinese
    "莱昂是一个本地优先的模块化人工智能伴侣和自主代理平台。",
    "字节级BPE分词器从256个UTF-8字节出发，逐步合并高频相邻对，实现无损编码。",
    "记录实验配置、内存占用和运行时间有助于科学对比不同词表规模的效果。",
    # Python code
    "def merge_pair(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:\n    return ids\n",
    "for step in range(num_merges):\n    best_pair = max(pair_counts, key=pair_counts.get)\n",
    "class ByteBPETokenizer:\n    def encode(self, text: str) -> list[int]:\n        return list(text.encode('utf-8'))\n",
] * 4  # Repeat cleanly to provide realistic pair frequencies while staying tiny (<20 KB)


EVAL_SAMPLES: dict[str, list[str]] = {
    "ru": [
        "Леон обрабатывает текст и сохраняет воспроизводимые результаты экспериментов.",
        "Байтовый BPE не теряет редкие символы: №, ё, — и эмодзи 🚀.",
    ],
    "kk": [
        "Леон қазақ тіліндегі мәтіндерді дәл өңдейді және деректерді сақтайды.",
        "Эксперимент нәтижелері қайталануы тиіс: 2026 жыл, ә, і, ң, ғ, ү, ұ, қ, ө, һ.",
    ],
    "en": [
        "Byte-level BPE compresses repeated subwords while avoiding out-of-vocabulary tokens.",
        "Transformer attention scales quadratically with token sequence length.",
    ],
    "ko": [
        "레온 모델 랩은 토크나이저 압축률과 재현성을 측정합니다.",
        "한국어 문장도 손실 없이 인코딩되고 디코딩됩니다.",
    ],
    "zh": [
        "莱昂模型实验室通过小规模可控实验对比不同分词策略。",
        "字节级分词器能够无损处理中英文混合文本。",
    ],
    "code": [
        "def encode_batch(texts: list[str], max_length: int = 64) -> list[list[int]]:\n    return []\n",
    ],
}


def run_tokenizer_experiment(
    *,
    output_dir: str | Path = Path("model-lab/experiments/01_tokenizer"),
    bpe_vocab_sizes: tuple[int, ...] = (260, 320, 420, 560),
    seed: int = 42,
) -> dict[str, Any]:
    """Run comparative Tokenizer experiment (Char baseline vs Byte-BPE across vocab sizes)."""
    set_global_seed(seed)

    config: dict[str, Any] = {
        "seed": seed,
        "train_documents": len(TRAIN_CORPUS),
        "train_total_utf8_bytes": sum(len(t.encode("utf-8")) for t in TRAIN_CORPUS),
        "eval_languages": sorted(EVAL_SAMPLES.keys()),
        "models": ["CharTokenizer"] + [f"ByteBPE-{v}" for v in bpe_vocab_sizes],
        "bpe_vocab_sizes": list(bpe_vocab_sizes),
        "min_pair_frequency": 2,
    }

    runs: list[dict[str, Any]] = []

    # 1. Baseline Character-Level Tokenizer
    char_tok = CharTokenizer()
    with ResourceTracker() as train_tracker:
        char_tok.train(TRAIN_CORPUS)
    with ResourceTracker() as eval_tracker:
        char_metrics = evaluate_tokenizer_on_samples(char_tok, EVAL_SAMPLES)

    runs.append(
        {
            "name": "CharTokenizer",
            "family": "char",
            "target_vocab_size": None,
            "learned_vocab_size": char_tok.vocab_size,
            "merges_learned": 0,
            "train_resources": train_tracker.metrics.to_dict()
            if train_tracker.metrics
            else {},
            "eval_resources": eval_tracker.metrics.to_dict()
            if eval_tracker.metrics
            else {},
            "metrics": char_metrics,
        }
    )

    # 2. Byte-Level BPE across vocabulary sizes
    for target_vocab in bpe_vocab_sizes:
        bpe = ByteBPETokenizer(
            target_vocab_size=target_vocab,
            min_pair_frequency=2,
        )
        with ResourceTracker() as train_tracker:
            bpe.train(TRAIN_CORPUS)
        with ResourceTracker() as eval_tracker:
            bpe_metrics = evaluate_tokenizer_on_samples(bpe, EVAL_SAMPLES)

        runs.append(
            {
                "name": f"ByteBPE-{target_vocab}",
                "family": "byte_bpe",
                "target_vocab_size": target_vocab,
                "learned_vocab_size": bpe.vocab_size,
                "merges_learned": len(bpe.merges),
                "train_resources": train_tracker.metrics.to_dict()
                if train_tracker.metrics
                else {},
                "eval_resources": eval_tracker.metrics.to_dict()
                if eval_tracker.metrics
                else {},
                "metrics": bpe_metrics,
            }
        )

    results = {"runs": runs}
    save_experiment_artifacts(
        output_dir,
        experiment_name="01_tokenizer_char_vs_byte_bpe",
        config=config,
        results=results,
    )
    return {"config": config, "results": results}


if __name__ == "__main__":
    summary = run_tokenizer_experiment()
    for run in summary["results"]["runs"]:
        ov = run["metrics"]["overall"]
        tr = run["train_resources"]
        print(
            f"{run['name']:14s} | vocab={run['learned_vocab_size']:4d} "
            f"| merges={run['merges_learned']:3d} "
            f"| tokens={ov['total_tokens']:4d} "
            f"| bytes/tok={ov['bytes_per_token']:5.2f} "
            f"| oov={ov['oov_rate']:.4f} "
            f"| exact={ov['roundtrip_exact_rate']:.2f} "
            f"| train_ms={tr['elapsed_ms']:7.2f} "
            f"| rss={tr['rss_after_mb']:.1f}MB "
            f"| heap_peak={tr['python_heap_peak_mb']:.3f}MB "
            f"| vram_used={tr['vram_used_after_mb']}"
        )

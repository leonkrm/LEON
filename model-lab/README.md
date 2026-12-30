# LEON Model Lab — Independent LLM Research Track

`model-lab/` is an independent, reproducible research workspace for studying and building the core building blocks of modern language models from scratch — completely decoupled from LEON Core (`core/`, `modules/`, `apps/`).

## Hardware Envelope

- **CPU:** Intel Core i7-12700H
- **GPU:** NVIDIA RTX 4050 Laptop (6 GB VRAM)
- **RAM:** 16 GB

Every experiment enforces `MemoryBudgetGuard` (`lab_utils/resources.py`) and records process RSS RAM, Python heap peak (`tracemalloc`), GPU VRAM (when available), wall-clock runtime, and deterministic seeds.

## Research Roadmap (10 Components)

Each component requires implementation, unit tests (input/output/dimensions/reproducibility), a small reproducible experiment, and a 7-section report before proceeding to the next.

| # | Component | Directory | Documentation | Status |
| :- | :--- | :--- | :--- | :--- |
| 1 | Tokenizer (Char & Byte-Level BPE) | `tokenizer/` | [docs/01_tokenizer.md](docs/01_tokenizer.md) | Completed |
| 2 | Text Preprocessing | `preprocessing/` | — | Planned |
| 3 | Embeddings | `transformer/` | — | Planned |
| 4 | Attention | `transformer/` | — | Planned |
| 5 | Transformer | `transformer/` | — | Planned |
| 6 | Training Pipeline | `pretraining/` | — | Planned |
| 7 | Dataset Preparation | `datasets/` | — | Planned |
| 8 | Pretraining Experiments | `pretraining/` | — | Planned |
| 9 | Fine-tuning | `finetuning/` | — | Planned |
| 10 | Evaluation | `evaluation/` | — | Planned |

## Running Tests & Experiments

```bash
# Run Model Lab tests independently from LEON Core
.venv/bin/pytest -c model-lab/pytest.ini model-lab/tests -v

# Run Experiment 01 (Tokenizer comparison)
PYTHONPATH=model-lab .venv/bin/python -m tokenizer.experiment_01
```

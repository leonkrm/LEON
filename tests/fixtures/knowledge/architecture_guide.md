# LEON Platform Handbook

## Local Inference Strategy

LEON runs local language models through Ollama on consumer laptop hardware with 6 GB VRAM and 16 GB system RAM. Only one large quantized model such as Qwen 3 8B should reside in GPU memory at a time to prevent VRAM thrashing.

## Persistent Memory Design

Persistent memory separates conversation history, user preferences, long-term memories, and metadata in a normalized relational schema backed by SQLite with versioned transactional migrations.

## Hybrid Routing Policy

Cloud providers stay disabled by default and resolve credentials strictly from environment variables rather than source code.

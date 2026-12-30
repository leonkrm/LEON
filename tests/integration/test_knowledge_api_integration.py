from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from core.model_router.types import ModelResponse
from core.orchestrator.main import app, get_model_router
from tests.unit.test_knowledge_loaders_and_chunker import build_pdf_bytes


class StubRAGModelRouter:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def generate(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        provider: str | None = None,
        language_instruction: str | None = None,
    ) -> ModelResponse:
        self.calls.append(
            {
                "messages": messages,
                "language_instruction": language_instruction,
            }
        )
        return ModelResponse(
            model=model or "qwen3:8b",
            provider=provider or "ollama",
            content="Based on the indexed book, Mars has two moons named Phobos and Deimos [1].",
        )

    async def health(self) -> bool:
        return True

    async def model_available(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None


def test_knowledge_rag_end_to_end_book_qa_reindex_and_delete(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LEON_KNOWLEDGE_DB_PATH", str(tmp_path / "api_knowledge.db"))
    monkeypatch.setenv("LEON_MEMORY_DB_PATH", str(tmp_path / "api_memory.db"))

    book_pdf = tmp_path / "planetary_science.pdf"
    book_pdf.write_bytes(
        build_pdf_bytes(
            [
                "Chapter 1: Mercury is the closest planet to the Sun and has no moons.",
                "Chapter 2: Mars has two small irregular moons named Phobos and Deimos.",
            ],
            title="Planetary Science Handbook",
        )
    )

    corrupted_pdf = tmp_path / "bad.pdf"
    corrupted_pdf.write_bytes(b"corrupted-garbage")

    router = StubRAGModelRouter()
    app.dependency_overrides[get_model_router] = lambda: router
    try:
        with TestClient(app) as client:
            # 1. Corrupted PDF rejected with 422
            bad_resp = client.post(
                "/api/v1/knowledge/documents",
                json={"file_path": str(corrupted_pdf)},
            )
            assert bad_resp.status_code == 422

            # 2. Ingest valid multi-page PDF book -> 201
            ingest_resp = client.post(
                "/api/v1/knowledge/documents",
                json={"file_path": str(book_pdf)},
            )
            assert ingest_resp.status_code == 201
            ingest_body = ingest_resp.json()
            doc_id = ingest_body["document"]["doc_id"]
            assert ingest_body["document"]["page_count"] == 2
            assert ingest_body["chunks_indexed"] == 2

            # 3. Duplicate ingest rejected with 409
            dup_resp = client.post(
                "/api/v1/knowledge/documents",
                json={"file_path": str(book_pdf)},
            )
            assert dup_resp.status_code == 409

            # 4. List documents
            list_resp = client.get("/api/v1/knowledge/documents")
            assert list_resp.status_code == 200
            assert list_resp.json()["count"] == 1

            # 5. Semantic search returns exact page number
            search_resp = client.post(
                "/api/v1/knowledge/search",
                json={"query": "What are the moons of Mars?"},
            )
            assert search_resp.status_code == 200
            results = search_resp.json()["results"]
            assert len(results) >= 1
            assert results[0]["filename"] == "planetary_science.pdf"
            assert results[0]["page_number"] == 2

            # 6. RAG Q&A returns grounded answer with exact PDF page citation
            ask_resp = client.post(
                "/api/v1/knowledge/ask",
                json={"query": "What are the moons of Mars?"},
            )
            assert ask_resp.status_code == 200
            ask_body = ask_resp.json()
            assert ask_body["grounded"] is True
            assert ask_body["refused_no_sources"] is False
            assert "Phobos" in ask_body["answer"]
            assert ask_body["sources"][0]["filename"] == "planetary_science.pdf"
            assert ask_body["sources"][0]["page_number"] == 2
            assert ask_body["sources"][0]["title"] == "Planetary Science Handbook"

            # 7. Off-topic question refuses without inventing sources
            refuse_resp = client.post(
                "/api/v1/knowledge/ask",
                json={"query": "Explain renaissance Venetian glassmaking guilds"},
            )
            assert refuse_resp.status_code == 200
            refuse_body = refuse_resp.json()
            assert refuse_body["grounded"] is False
            assert refuse_body["refused_no_sources"] is True
            assert refuse_body["sources"] == []

            # 8. Update PDF on disk and re-index
            book_pdf.write_bytes(
                build_pdf_bytes(
                    [
                        "Chapter 1: Venus rotates backward relative to most planets.",
                    ],
                    title="Planetary Science Handbook v2",
                )
            )
            reindex_resp = client.post(
                f"/api/v1/knowledge/documents/{doc_id}/reindex"
            )
            assert reindex_resp.status_code == 200
            assert reindex_resp.json()["reindexed"] is True
            assert reindex_resp.json()["document"]["page_count"] == 1

            venus_search = client.post(
                "/api/v1/knowledge/search",
                json={"query": "Venus rotates backward"},
            )
            assert venus_search.json()["count"] == 1
            assert venus_search.json()["results"][0]["page_number"] == 1

            # 9. Delete document and verify 404 on repeat
            del_resp = client.delete(f"/api/v1/knowledge/documents/{doc_id}")
            assert del_resp.status_code == 200
            assert (
                client.delete(f"/api/v1/knowledge/documents/{doc_id}").status_code
                == 404
            )
            assert client.get("/api/v1/knowledge/documents").json()["count"] == 0
    finally:
        app.dependency_overrides.clear()

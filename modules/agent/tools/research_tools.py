from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from modules.agent.exceptions import ToolExecutionError
from modules.agent.models import AccessMode, ToolSpec
from modules.agent.registry import ToolRegistry


class KnowledgeListArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    limit: int = Field(default=50, ge=1, le=200)


class KnowledgeSearchToolArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=15)
    min_score: float = Field(default=0.12, ge=0.0, le=1.0)


class KnowledgeCompareArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topic: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=8, ge=2, le=20)
    min_score: float = Field(default=0.1, ge=0.0, le=1.0)


class ResearchReportArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topic: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=15)
    min_score: float = Field(default=0.12, ge=0.0, le=1.0)


def register_research_tools(
    registry: ToolRegistry,
    *,
    knowledge_service: Any | None = None,
) -> list[str]:
    def _require_kb() -> Any:
        if knowledge_service is None:
            raise ToolExecutionError("Knowledge Base service is not configured")
        return knowledge_service

    def _list_docs(args: KnowledgeListArgs) -> dict[str, object]:
        kb = _require_kb()
        docs = kb.list_documents(limit=args.limit)
        return {
            "count": len(docs),
            "documents": [
                {
                    "doc_id": d.doc_id,
                    "filename": d.filename,
                    "title": d.title,
                    "file_type": d.file_type,
                    "page_count": d.page_count,
                    "chunk_count": d.chunk_count,
                }
                for d in docs
            ],
        }

    def _search_kb(args: KnowledgeSearchToolArgs) -> dict[str, object]:
        kb = _require_kb()
        hits = kb.search(
            args.query,
            top_k=args.top_k,
            min_score=args.min_score,
        )
        return {
            "query": args.query,
            "count": len(hits),
            "results": [
                {
                    "doc_id": h.document.doc_id,
                    "filename": h.document.filename,
                    "page_number": h.chunk.page_number,
                    "section_title": h.chunk.section_title,
                    "score": h.score,
                    "excerpt": h.chunk.content[:400],
                }
                for h in hits
            ],
        }

    def _compare_sources(args: KnowledgeCompareArgs) -> dict[str, object]:
        kb = _require_kb()
        hits = kb.search(
            args.topic,
            top_k=args.top_k,
            min_score=args.min_score,
        )
        grouped: dict[str, dict[str, object]] = {}
        for h in hits:
            entry = grouped.setdefault(
                h.document.doc_id,
                {
                    "doc_id": h.document.doc_id,
                    "filename": h.document.filename,
                    "title": h.document.title,
                    "best_score": h.score,
                    "pages": [],
                    "excerpts": [],
                },
            )
            if h.chunk.page_number is not None and h.chunk.page_number not in entry["pages"]:
                entry["pages"].append(h.chunk.page_number)  # type: ignore[union-attr]
            entry["excerpts"].append(h.chunk.content[:300])  # type: ignore[union-attr]

        return {
            "topic": args.topic,
            "source_count": len(grouped),
            "sources": list(grouped.values()),
        }

    def _generate_report(args: ResearchReportArgs) -> dict[str, object]:
        kb = _require_kb()
        hits = kb.search(
            args.topic,
            top_k=args.top_k,
            min_score=args.min_score,
        )
        if not hits:
            return {
                "topic": args.topic,
                "grounded": False,
                "report": (
                    f"# Research Report: {args.topic}\n\n"
                    "No relevant indexed sources were found. No sources were fabricated."
                ),
                "sources": [],
            }

        lines = [f"# Research Report: {args.topic}", "", "## Key Findings", ""]
        sources: list[dict[str, object]] = []
        for idx, hit in enumerate(hits, start=1):
            loc = hit.document.filename
            if hit.chunk.page_number is not None:
                loc += f", p. {hit.chunk.page_number}"
            if hit.chunk.section_title:
                loc += f" ({hit.chunk.section_title})"
            snippet = " ".join(hit.chunk.content.split())[:260]
            lines.append(f"- [{idx}] {snippet} *(Source: {loc})*")
            sources.append(
                {
                    "citation_id": idx,
                    "doc_id": hit.document.doc_id,
                    "filename": hit.document.filename,
                    "page_number": hit.chunk.page_number,
                    "section_title": hit.chunk.section_title,
                    "score": hit.score,
                }
            )

        return {
            "topic": args.topic,
            "grounded": True,
            "report": "\n".join(lines),
            "sources": sources,
        }

    specs = [
        ToolSpec(
            name="knowledge_list_documents",
            description="List documents indexed in LEON's local knowledge base.",
            access_mode=AccessMode.READ_ONLY,
            args_schema=KnowledgeListArgs,
            handler=_list_docs,
            timeout_seconds=10.0,
        ),
        ToolSpec(
            name="knowledge_search",
            description="Search LEON's local knowledge base for relevant excerpts and citations.",
            access_mode=AccessMode.READ_ONLY,
            args_schema=KnowledgeSearchToolArgs,
            handler=_search_kb,
            timeout_seconds=10.0,
        ),
        ToolSpec(
            name="knowledge_compare_sources",
            description="Compare findings across multiple indexed knowledge base documents.",
            access_mode=AccessMode.READ_ONLY,
            args_schema=KnowledgeCompareArgs,
            handler=_compare_sources,
            timeout_seconds=10.0,
        ),
        ToolSpec(
            name="research_generate_report",
            description="Generate a grounded Markdown research report citing verified local sources.",
            access_mode=AccessMode.READ_ONLY,
            args_schema=ResearchReportArgs,
            handler=_generate_report,
            timeout_seconds=15.0,
        ),
    ]
    for spec in specs:
        registry.register(spec)
    return [spec.name for spec in specs]

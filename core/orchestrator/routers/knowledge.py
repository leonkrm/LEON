"""Knowledge Base ingestion, semantic search, and grounded RAG Q&A endpoints."""

from fastapi import APIRouter, Depends, HTTPException

from core.language import LanguageService, UnsupportedLanguageError
from core.model_router import (
    ModelRouter,
    ModelRouterError,
    ProviderDisabledError,
    ProviderNotFoundError,
    ProviderTimeoutError,
)
from core.orchestrator.dependencies import (
    LOCAL_FILE_GUARD,
    get_knowledge_service,
    get_language_service,
    get_model_router,
)
from core.orchestrator.schemas import (
    KnowledgeAskRequest,
    KnowledgeIngestRequest,
    KnowledgeSearchRequest,
)
from core.orchestrator.serializers import (
    serialize_citation,
    serialize_document,
)
from core.security import FileAccessDeniedError
from modules.knowledge import (
    CorruptedDocumentError,
    DocumentNotFoundError,
    DuplicateDocumentError,
    EmbeddingError,
    EmptyDocumentError,
    FileTooLargeError,
    KnowledgeService,
    KnowledgeStorageError,
    RAGPipeline,
    UnsupportedFileTypeError,
)


router = APIRouter(tags=["knowledge"])


@router.post("/api/v1/knowledge/documents", status_code=201)
async def ingest_knowledge_document(
    payload: KnowledgeIngestRequest,
    knowledge_service: KnowledgeService = Depends(get_knowledge_service),
):
    try:
        safe_path = LOCAL_FILE_GUARD.validate_read_path(payload.file_path)
    except FileAccessDeniedError as error:
        raise HTTPException(status_code=403, detail=str(error)) from error

    try:
        result = knowledge_service.ingest_file(
            safe_path,
            reindex=payload.reindex,
        )
    except UnsupportedFileTypeError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except FileTooLargeError as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    except (EmptyDocumentError, CorruptedDocumentError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except DuplicateDocumentError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except (EmbeddingError, KnowledgeStorageError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    return {
        "document": serialize_document(result.document),
        "chunks_indexed": result.chunks_indexed,
        "reindexed": result.reindexed,
        "warnings": list(result.warnings),
    }


@router.get("/api/v1/knowledge/documents")
async def list_knowledge_documents(
    knowledge_service: KnowledgeService = Depends(get_knowledge_service),
):
    try:
        docs = knowledge_service.list_documents()
    except KnowledgeStorageError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    return {
        "documents": [serialize_document(doc) for doc in docs],
        "count": len(docs),
    }


@router.delete("/api/v1/knowledge/documents/{doc_id}")
async def delete_knowledge_document(
    doc_id: str,
    knowledge_service: KnowledgeService = Depends(get_knowledge_service),
):
    try:
        deleted = knowledge_service.delete_document(doc_id)
    except KnowledgeStorageError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Knowledge document not found",
        )

    return {"doc_id": doc_id, "status": "deleted"}


@router.post("/api/v1/knowledge/documents/{doc_id}/reindex")
async def reindex_knowledge_document(
    doc_id: str,
    knowledge_service: KnowledgeService = Depends(get_knowledge_service),
):
    try:
        result = knowledge_service.reindex_document(doc_id)
    except DocumentNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except (
        UnsupportedFileTypeError,
        EmptyDocumentError,
        CorruptedDocumentError,
    ) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except FileTooLargeError as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    except (EmbeddingError, KnowledgeStorageError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    return {
        "document": serialize_document(result.document),
        "chunks_indexed": result.chunks_indexed,
        "reindexed": result.reindexed,
        "warnings": list(result.warnings),
    }


@router.post("/api/v1/knowledge/search")
async def search_knowledge(
    payload: KnowledgeSearchRequest,
    knowledge_service: KnowledgeService = Depends(get_knowledge_service),
):
    try:
        matches = knowledge_service.search(
            payload.query,
            top_k=payload.top_k,
            doc_ids=set(payload.doc_ids) if payload.doc_ids else None,
            min_score=payload.min_score,
        )
    except (EmbeddingError, KnowledgeStorageError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    citations = RAGPipeline.build_citations(matches)
    return {
        "query": payload.query,
        "results": [serialize_citation(item) for item in citations],
        "count": len(citations),
    }


@router.post("/api/v1/knowledge/ask")
async def ask_knowledge(
    payload: KnowledgeAskRequest,
    model_router: ModelRouter = Depends(get_model_router),
    language_service: LanguageService = Depends(get_language_service),
    knowledge_service: KnowledgeService = Depends(get_knowledge_service),
):
    try:
        request_language = language_service.normalize(
            payload.language,
            allow_auto=True,
        )
    except UnsupportedLanguageError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    resolution = language_service.resolve_for_turn(
        payload.query,
        request_language=request_language,
    )

    pipeline = RAGPipeline(
        retriever=knowledge_service.retriever,
        model_router=model_router,
    )

    try:
        rag_answer = await pipeline.answer(
            payload.query,
            top_k=payload.top_k,
            doc_ids=set(payload.doc_ids) if payload.doc_ids else None,
            min_score=payload.min_score,
            language_instruction=resolution.instruction,
            model=payload.model,
            provider=payload.provider,
        )
    except (ProviderNotFoundError, ProviderDisabledError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except ProviderTimeoutError as error:
        raise HTTPException(status_code=504, detail=str(error)) from error
    except ModelRouterError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    except (EmbeddingError, KnowledgeStorageError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    return {
        "answer": rag_answer.answer,
        "grounded": rag_answer.grounded,
        "refused_no_sources": rag_answer.refused_no_sources,
        "sources": [serialize_citation(c) for c in rag_answer.sources],
        "model": rag_answer.model,
        "provider": rag_answer.provider,
        "language": resolution.response_language,
        "injection_warnings": list(rag_answer.injection_warnings),
    }

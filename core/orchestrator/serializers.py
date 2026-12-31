"""Domain-to-JSON response serializers for LEON Core Orchestrator routers."""

from typing import Any


def serialize_document(doc: Any) -> dict[str, object]:
    return {
        "doc_id": doc.doc_id,
        "filename": doc.filename,
        "source_path": doc.source_path,
        "file_type": doc.file_type,
        "file_size_bytes": doc.file_size_bytes,
        "content_hash": doc.content_hash,
        "page_count": doc.page_count,
        "chunk_count": doc.chunk_count,
        "title": doc.title,
        "warnings": list(doc.warnings),
        "created_at": doc.created_at.isoformat(),
        "updated_at": doc.updated_at.isoformat(),
    }


def serialize_citation(citation: Any) -> dict[str, object]:
    return {
        "citation_id": citation.citation_id,
        "doc_id": citation.doc_id,
        "filename": citation.filename,
        "title": citation.title,
        "chunk_id": citation.chunk_id,
        "chunk_index": citation.chunk_index,
        "page_number": citation.page_number,
        "section_title": citation.section_title,
        "excerpt": citation.excerpt,
        "score": citation.score,
    }


def serialize_task_state(state: Any) -> dict[str, object]:
    return {
        "task_id": state.task_id,
        "goal": state.goal,
        "agent_name": state.agent_name,
        "status": state.status.value,
        "current_step_index": state.current_step_index,
        "pending_approval_id": state.pending_approval_id,
        "final_output": state.final_output,
        "error": state.error,
        "injection_warnings": list(state.injection_warnings),
        "steps": [
            {
                "step_id": s.step_id,
                "description": s.description,
                "tool_name": s.tool_name,
                "status": s.status.value,
                "attempts": s.attempts,
                "approval_id": s.approval_id,
                "error": s.error,
                "output_text": s.result.output_text if s.result else None,
            }
            for s in state.plan.steps
        ],
    }


def serialize_approval(req: Any) -> dict[str, object]:
    return {
        "approval_id": req.approval_id,
        "task_id": req.task_id,
        "step_id": req.step_id,
        "tool_name": req.tool_name,
        "access_mode": req.access_mode.value,
        "arguments": req.arguments,
        "reason": req.reason,
        "status": req.status.value,
    }


def serialize_voice_session(session: Any) -> dict[str, object]:
    return {
        "voice_session_id": session.voice_session_id,
        "chat_session_id": session.chat_session_id,
        "language": session.language,
        "last_detected_language": session.last_detected_language,
        "require_wake_word": session.require_wake_word,
        "state": session.state.value,
        "turn_count": session.turn_count,
        "last_error": session.last_error,
    }


def serialize_memory_entry(entry: Any) -> dict[str, object]:
    return {
        "memory_id": entry.memory_id,
        "category": entry.category,
        "content": entry.content,
        "importance": entry.importance,
        "source_session_id": entry.source_session_id,
        "tags": list(entry.tags),
        "is_confirmed": entry.is_confirmed,
        "created_at": entry.created_at.isoformat(),
        "updated_at": entry.updated_at.isoformat(),
    }


def serialize_vision_result(result: Any) -> dict[str, object]:
    return {
        "metadata": {
            "width": result.metadata.width,
            "height": result.metadata.height,
            "format": result.metadata.format.value,
            "mime_type": result.metadata.mime_type,
            "mode": result.metadata.mode,
            "size_bytes": result.metadata.size_bytes,
            "sha256": result.metadata.sha256,
            "filename": result.metadata.filename,
            "aspect_ratio": result.metadata.aspect_ratio,
            "orientation": result.metadata.orientation,
        },
        "features": {
            "dominant_colors": list(result.features.dominant_colors),
            "mean_rgb": list(result.features.mean_rgb),
            "brightness": result.features.brightness,
            "contrast": result.features.contrast,
            "aspect_ratio": result.features.aspect_ratio,
            "orientation": result.features.orientation,
            "has_alpha": result.features.has_alpha,
            "tags": list(result.features.tags),
            "model_features": result.features.model_features,
        },
        "description": {
            "summary": result.description.summary,
            "details": list(result.description.details),
            "objects_mentioned": list(result.description.objects_mentioned),
            "text_in_image": result.description.text_in_image,
            "model": result.description.model,
            "provider": result.description.provider,
            "language": result.description.language,
        },
        "conversation_context": result.conversation_context,
        "warnings": list(result.warnings),
    }


def serialize_manifest(manifest: Any) -> dict[str, object]:
    return {
        "backup_id": manifest.backup_id,
        "created_at": manifest.created_at,
        "files": [
            {
                "name": rec.name,
                "filename": rec.filename,
                "size_bytes": rec.size_bytes,
                "sha256": rec.sha256,
            }
            for rec in manifest.files
        ],
    }

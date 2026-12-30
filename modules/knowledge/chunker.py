import re

from modules.knowledge.models import (
    ExtractedPage,
    LoadedDocument,
    TextChunk,
    estimate_tokens,
)


_SENTENCE_BREAK_PATTERN = re.compile(r"(?<=[.!?。！？])\s+|\n+")


class TextChunker:
    """Splits extracted pages/sections into overlapping, metadata-preserving chunks."""

    def __init__(
        self,
        *,
        chunk_size: int = 800,
        chunk_overlap: int = 120,
    ) -> None:
        if chunk_size < 100:
            raise ValueError("chunk_size must be at least 100")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be in [0, chunk_size)")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def _split_text_spans(self, text: str) -> list[tuple[int, int, str]]:
        cleaned = text.strip()
        if not cleaned:
            return []

        if len(cleaned) <= self.chunk_size:
            return [(0, len(cleaned), cleaned)]

        spans: list[tuple[int, int, str]] = []
        text_len = len(cleaned)
        start = 0

        while start < text_len:
            target_end = min(start + self.chunk_size, text_len)
            if target_end < text_len:
                window = cleaned[start:target_end]
                cut = self._find_best_cut(window)
                end = start + cut
            else:
                end = text_len

            fragment = cleaned[start:end].strip()
            if fragment:
                spans.append((start, end, fragment))

            if end >= text_len:
                break

            next_start = max(end - self.chunk_overlap, start + 1)
            # Advance past leading whitespace so next chunk begins cleanly.
            while next_start < text_len and cleaned[next_start].isspace():
                next_start += 1
            start = next_start

        return spans

    def _find_best_cut(self, window: str) -> int:
        min_acceptable = max(1, len(window) // 2)

        # 1. Prefer paragraph break
        para_idx = window.rfind("\n\n")
        if para_idx >= min_acceptable:
            return para_idx

        # 2. Prefer sentence or line break
        matches = list(_SENTENCE_BREAK_PATTERN.finditer(window))
        for match in reversed(matches):
            if match.start() >= min_acceptable:
                return match.start()

        # 3. Prefer whitespace word boundary
        space_idx = window.rfind(" ")
        if space_idx >= min_acceptable:
            return space_idx

        # 4. Hard cut (e.g. continuous CJK text without spaces)
        return len(window)

    def chunk_document(
        self,
        document: LoadedDocument,
        *,
        doc_id: str,
    ) -> list[TextChunk]:
        chunks: list[TextChunk] = []
        chunk_index = 0

        for page in document.pages:
            page_chunks = self._chunk_page(
                page,
                doc_id=doc_id,
                start_index=chunk_index,
            )
            chunks.extend(page_chunks)
            chunk_index += len(page_chunks)

        return chunks

    def _chunk_page(
        self,
        page: ExtractedPage,
        *,
        doc_id: str,
        start_index: int,
    ) -> list[TextChunk]:
        spans = self._split_text_spans(page.text)
        result: list[TextChunk] = []
        for offset, (char_start, char_end, content) in enumerate(spans):
            idx = start_index + offset
            result.append(
                TextChunk(
                    chunk_id=f"{doc_id}:chunk:{idx}",
                    doc_id=doc_id,
                    chunk_index=idx,
                    content=content,
                    page_number=page.page_number,
                    section_title=page.section_title,
                    char_start=char_start,
                    char_end=char_end,
                    token_estimate=estimate_tokens(content),
                )
            )
        return result

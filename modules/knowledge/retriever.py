from modules.knowledge.embeddings import extract_multilingual_features
from modules.knowledge.interfaces import EmbeddingProvider, VectorStore
from modules.knowledge.models import RetrievedChunk


def _lexical_overlap_score(query: str, content: str) -> float:
    q_feats = extract_multilingual_features(query)
    if not q_feats:
        return 0.0
    c_feats = extract_multilingual_features(content)
    if not c_feats:
        return 0.0

    # Emphasize word and prefix-stem matches over raw character 3-grams.
    matched_weight = 0.0
    total_query_weight = 0.0

    for feat, count in q_feats.items():
        if feat.startswith("w:"):
            w = 3.0 * count
        elif feat.startswith(("p4:", "p5:", "c2:")):
            w = 2.0 * count
        else:
            w = 0.8 * count

        total_query_weight += w
        if feat in c_feats:
            matched_weight += w

    if total_query_weight <= 0.0:
        return 0.0
    return min(1.0, matched_weight / total_query_weight)


class HybridRetriever:
    """Combines dense cosine vector similarity with multilingual lexical scoring."""

    def __init__(
        self,
        *,
        vector_store: VectorStore,
        embedding_provider: EmbeddingProvider,
        vector_weight: float = 0.7,
        lexical_weight: float = 0.3,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_provider = embedding_provider
        self.vector_weight = vector_weight
        self.lexical_weight = lexical_weight

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        doc_ids: set[str] | None = None,
        min_score: float = 0.12,
    ) -> list[RetrievedChunk]:
        cleaned_query = query.strip()
        if not cleaned_query or top_k < 1:
            return []

        query_embedding = self.embedding_provider.embed_query(cleaned_query)
        candidate_pool = self.vector_store.search_similar(
            query_embedding,
            top_k=max(top_k * 4, 20),
            doc_ids=doc_ids,
        )

        ranked: list[RetrievedChunk] = []
        for chunk, document, vector_score in candidate_pool:
            lexical_score = _lexical_overlap_score(cleaned_query, chunk.content)
            combined = (
                self.vector_weight * vector_score
                + self.lexical_weight * lexical_score
            )
            if combined < min_score:
                continue

            ranked.append(
                RetrievedChunk(
                    chunk=chunk,
                    document=document,
                    score=round(combined, 4),
                    vector_score=round(vector_score, 4),
                    lexical_score=round(lexical_score, 4),
                )
            )

        ranked.sort(key=lambda item: item.score, reverse=True)
        return ranked[:top_k]

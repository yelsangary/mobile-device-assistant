from typing import Dict, List, Tuple
from app.data.devices import DEVICE_DOCUMENTS
from app.utils.bm25_index import bm25_search
from app.utils.embeddings import dense_search

def hybrid_search(query: str, k: int =3, rrf_k: int = 60) -> List[Tuple[str, float]]:
    sparse_ranks = bm25_search(query)
    dense_ranks = dense_search(query)
    rrf_scores: Dict[int, float] = {}

    for rank, doc_idx in enumerate(sparse_ranks, start=1):
        rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + (1.0 / (rrf_k + rank))

    for rank, doc_idx in enumerate(dense_ranks, start=1):
        rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + (1.0 / (rrf_k + rank))

    sorted_docs = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)
    return [(DEVICE_DOCUMENTS[doc_idx], score) for doc_idx, score in sorted_docs[:k]]
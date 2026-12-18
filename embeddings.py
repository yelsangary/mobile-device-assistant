from typing import List
import numpy as np
from sentence_transformers import SentenceTransformer

from app.data.devices import DEVICE_DOCUMENTS

MODEL_NAME = "BAAI/bge-small-en-v1.5"

_model = SentenceTransformer(MODEL_NAME)
_doc_embeddings = _model.encode(DEVICE_DOCUMENTS, normalize_embeddings=True)


def dense_search(query: str) -> List[int]:
    query_embedding = _model.encode(query, normalize_embeddings=True)
    similarities = np.dot(_doc_embeddings, query_embedding)
    ranked_indices = np.argsort(similarities)[::-1]
    return [int(idx) for idx in ranked_indices]
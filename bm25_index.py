from typing import List
import numpy as np
from rank_bm25 import BM25Okapi
from app.data.devices import DEVICE_DOCUMENTS

def _tokenize(text:str) -> List[str]:
    """Lowercase and split on whitespaces"""
    return text.lower().split()

_tokenized_corpus = [_tokenize(doc) for doc in DEVICE_DOCUMENTS]
_bm25 = BM25Okapi(_tokenized_corpus)

def bm25_search(query: str) -> List[int]:
    tokenized_query = _tokenize(query)
    scores = _bm25.get_scores(tokenized_query)
    ranked_indecies = np.argsort(scores)[::-1]
    return [int(idx) for idx in ranked_indecies]
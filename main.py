from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

from app.schema.device import (
    ExtractRequest,
    ExtractResponse,
    SearchRequest,
    SearchResponse,
    SearchResult,
)
from app.services.extraction import extract_device
from app.services.search import hybrid_search

load_dotenv()

app = FastAPI(
    title = "Mobile Device Assistant",
    description="Structured mobile-device specs extraction and hybrid search with RRF",
    version="1.0.0"
)

@app.post("/extract", response_model=ExtractResponse)
def extract_device_endpoint(request: ExtractRequest) -> ExtractResponse:
    try:
        device = extract_device(request.text)
        return ExtractResponse(**device.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))

@app.post("/search", response_model=SearchResponse)
def search_device_endpoint(request: SearchRequest) -> SearchResponse:
    matches = hybrid_search(request.q, k=3)
    results = [SearchResult(document=doc, score=score) for doc, score in matches]
    return SearchResponse(results=results)
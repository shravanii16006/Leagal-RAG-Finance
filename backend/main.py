"""
Phase 3 - Step 4: FastAPI Application
Main backend API exposing RAG query endpoints.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from backend.retriever import Retriever
from backend.prompt_templates import build_prompt
from backend.llm import generate_response


app = FastAPI(
    title="Legal Finance RAG API",
    description="Retrieval-Augmented Generation system for Indian financial legal documents.",
    version="1.0.0",
)

retriever = Retriever()


# ── Request / Response Models ─────────────────────────────────────────────────

class QueryRequest(BaseModel):
    query: str
    user_type: str = "general"       # "professional" or "general"
    source_filter: str = None        # optional: "SEBI", "RBI", "PMLA", "Banking Regulation Act"
    top_k: int = 5


class SourceChunk(BaseModel):
    source: str
    original_file: str
    similarity_score: float
    text: str


class QueryResponse(BaseModel):
    query: str
    user_type: str
    answer: str
    sources: list[SourceChunk]


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    """Check if the API is running."""
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query_rag(request: QueryRequest):
    """
    Main RAG endpoint.
    Accepts a query and user type, returns a grounded legal response.
    """
    if request.user_type not in ("professional", "general"):
        raise HTTPException(
            status_code=400,
            detail="user_type must be 'professional' or 'general'."
        )

    if not request.query.strip():
        raise HTTPException(
            status_code=400,
            detail="Query cannot be empty."
        )

    # Step 1: Retrieve relevant chunks
    chunks = retriever.retrieve(
        query=request.query,
        top_k=request.top_k,
        source_filter=request.source_filter,
    )

    if not chunks:
        raise HTTPException(
            status_code=404,
            detail="No relevant documents found for the given query."
        )

    # Step 2: Build role-based prompt
    prompt = build_prompt(
        query=request.query,
        context_chunks=chunks,
        user_type=request.user_type,
    )

    # Step 3: Generate response via Ollama
    answer = generate_response(prompt)

    # Step 4: Format and return response
    sources = [
        SourceChunk(
            source=c["source"],
            original_file=c["original_file"],
            similarity_score=c["similarity_score"],
            text=c["text"],
        )
        for c in chunks
    ]

    return QueryResponse(
        query=request.query,
        user_type=request.user_type,
        answer=answer,
        sources=sources,
    )


@app.get("/sources")
def list_sources():
    """List all available document sources in the system."""
    return {
        "sources": [
            "SEBI",
            "RBI",
            "Banking Regulation Act",
            "PMLA",
        ]
    }

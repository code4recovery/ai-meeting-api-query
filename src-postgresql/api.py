"""
api.py — FastAPI REST server (PostgreSQL + pgvector edition).

Run from the vector-search directory:
    uvicorn api:app --host 127.0.0.1 --port 8000 --reload

Interactive docs:
    http://localhost:8000/docs
"""
from __future__ import annotations

import asyncio, os, sys
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.chdir(HERE)

from dotenv import load_dotenv
load_dotenv(HERE / ".env")

from fastapi import FastAPI, HTTPException, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import settings
from rag import async_run_rag
from vectorstore import async_list_meetings, async_get_meeting_by_id, async_vector_search
from embeddings import embed_query

# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="AA Meetings RAG API",
    description=(
        "Natural language AA meetings search powered by "
        "Google Gemini + PostgreSQL pgvector.\n\n"
        "**Quick start:** POST `/query` with a plain-English question."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup():
    problems = []
    if not settings.gemini_api_key or "your_" in settings.gemini_api_key:
        problems.append("GEMINI_API_KEY not set in .env")
    if not settings.pg_dsn or "your" in settings.pg_dsn:
        problems.append("PG_DSN not set in .env")
    for p in problems:
        print(f"[CONFIG ERROR] {p}")


# ── Models ────────────────────────────────────────────────────────────────────

class QueryFilters(BaseModel):
    day:               Optional[str]       = Field(None, description="Day name e.g. 'Monday' or 0-6")
    region:            Optional[str]       = Field(None, description="Region e.g. 'LONG BEACH'")
    types:             Optional[List[str]] = Field(None, description="Type codes e.g. ['BB','W']")
    attendance_option: Optional[str]       = Field(None, description="in_person | online | hybrid")


class QueryRequest(BaseModel):
    question: str             = Field(..., description="Natural language question",
                                      examples=["Big Book meetings Tuesday evening Long Beach"])
    filters:  Optional[QueryFilters] = Field(None, description="Optional pre-filters")
    top_k:    Optional[int]   = Field(None, ge=1, le=20)


class QueryResponse(BaseModel):
    question:       str
    answer:         str
    meetings_cited: List[Dict[str, Any]]
    total_cited:    int


class VectorSearchRequest(BaseModel):
    query:   str                    = Field(..., description="Text to embed and search")
    top_k:   int                    = Field(8, ge=1, le=20)
    filters: Optional[QueryFilters] = None


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", tags=["system"])
async def health():
    return {
        "status":          "ok",
        "gemini_model":    settings.gemini_model,
        "embedding_model": settings.gemini_embedding_model,
        "pg_host":         settings.pg_dsn.split("@")[-1],
    }


@app.post("/query", response_model=QueryResponse, tags=["rag"])
async def query_meetings(body: QueryRequest):
    """
    Full RAG pipeline: embed question → pgvector search → Gemini answer.
    Returns the answer and only the meetings cited in it.
    """
    filters_dict = _clean_filters(body.filters)
    try:
        answer, cited = await async_run_rag(
            question=body.question,
            filters=filters_dict,
            top_k=body.top_k,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return QueryResponse(
        question=body.question,
        answer=answer,
        meetings_cited=cited,
        total_cited=len(cited),
    )


@app.post("/search/vector", tags=["search"])
async def vector_search_endpoint(body: VectorSearchRequest):
    """Raw pgvector search — no LLM. Good for testing and custom UIs."""
    loop = asyncio.get_event_loop()
    try:
        qvec = await loop.run_in_executor(None, embed_query, body.query)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Embedding failed: {exc}")

    try:
        meetings = await async_vector_search(
            qvec, top_k=body.top_k, filters=_clean_filters(body.filters)
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return {"query": body.query, "count": len(meetings), "results": meetings}


@app.get("/meetings", tags=["meetings"])
async def list_meetings(
    day:         Optional[str] = Query(None, description="Day name or 0-6"),
    region:      Optional[str] = Query(None, description="Region e.g. LONG BEACH"),
    type:        Optional[str] = Query(None, description="Type code: BB, W, ONL, D …"),
    time_of_day: Optional[str] = Query(None, description="morning|afternoon|evening|night"),
    attendance:  Optional[str] = Query(None, description="in_person|online|hybrid"),
    limit:       int           = Query(20, ge=1, le=100),
    skip:        int           = Query(0,  ge=0),
):
    """Filter meetings without vector search. All params optional."""
    try:
        meetings = await async_list_meetings(
            day=day, region=region, meeting_type=type,
            time_of_day=time_of_day, attendance=attendance,
            limit=limit, skip=skip,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return {"count": len(meetings), "meetings": meetings}


@app.get("/meetings/{meeting_id}", tags=["meetings"])
async def get_meeting(meeting_id: str):
    """Fetch a single meeting by meeting_id."""
    try:
        doc = await async_get_meeting_by_id(meeting_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    if not doc:
        raise HTTPException(status_code=404, detail=f"Meeting '{meeting_id}' not found")
    return doc


@app.post("/ingest/trigger", tags=["admin"])
async def trigger_ingest(
    background_tasks: BackgroundTasks,
    skip_inactive: bool = Query(True),
    limit:         int  = Query(0),
):
    """Re-run ingestion from meetings.json in the background."""
    background_tasks.add_task(_bg_ingest, skip_inactive=skip_inactive, limit=limit)
    return {"message": "Ingestion started", "skip_inactive": skip_inactive, "limit": limit}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _clean_filters(filters: Optional[QueryFilters]) -> Optional[Dict]:
    if not filters: return None
    d = {k: v for k, v in filters.model_dump().items() if v is not None}
    return d or None


async def _bg_ingest(skip_inactive: bool = True, limit: int = 0):
    loop = asyncio.get_event_loop()
    def _run():
        import importlib.util
        spec = importlib.util.spec_from_file_location("ingest", HERE / "ingest.py")
        mod  = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod.run(file_path=str(HERE/"meetings.json"), skip_inactive=skip_inactive, limit=limit)
    await loop.run_in_executor(None, _run)

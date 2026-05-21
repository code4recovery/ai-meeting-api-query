"""
vectorstore.py — PostgreSQL + pgvector operations.

Schema (created by setup_db.py):
    meetings table — all meeting fields
    embedding column — pgvector VECTOR(3072)
    HNSW index — cosine similarity
"""
from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Tuple

import psycopg2
import psycopg2.extras
from pgvector.psycopg2 import register_vector

from config import settings

log = logging.getLogger(__name__)

# ── Sync connection (ingest / CLI) ────────────────────────────────────────────

_sync_conn = None

def _get_sync_conn():
    global _sync_conn
    if _sync_conn is None or _sync_conn.closed:
        _sync_conn = psycopg2.connect(settings.pg_dsn)
        _sync_conn.autocommit = True   # set before any transaction begins
        register_vector(_sync_conn)
        _sync_conn.autocommit = False  # now safe to disable
    return _sync_conn


# ── Async connection pool (FastAPI) ───────────────────────────────────────────

_async_pool = None

async def get_async_pool():
    global _async_pool
    if _async_pool is None:
        import asyncpg
        from pgvector.asyncpg import register_vector as register_vector_async

        _async_pool = await asyncpg.create_pool(
            settings.pg_dsn,
            min_size=2,
            max_size=10,
            init=register_vector_async,
        )
    return _async_pool


# ── Vector search (sync) ──────────────────────────────────────────────────────

def vector_search(
    query_embedding: List[float],
    top_k: int = 8,
    filters: Optional[Dict[str, Any]] = None,
) -> List[Dict]:
    """
    Find the closest meetings using pgvector cosine similarity.
    filters: {"day": 1, "region": "LONG BEACH", "types": ["BB"], "attendance_option": "in_person"}
    """
    conn = _get_sync_conn()
    where, params = _build_where(filters)

    sql = f"""
        SELECT
            meeting_id, name, day, day_text, time, time_formatted,
            location, formatted_address, region, types,
            attendance_option, notes, conference_url,
            latitude, longitude,
            1 - (embedding <=> %s::vector) AS score
        FROM meetings
        {where}
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """
    # embedding appears twice — once for score, once for ORDER BY
    all_params = [query_embedding] + params + [query_embedding, top_k]

    with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
        cur.execute(sql, all_params)
        rows = cur.fetchall()

    return [_row_to_dict(r) for r in rows]


# ── Vector search (async) ─────────────────────────────────────────────────────

async def async_vector_search(
    query_embedding: List[float],
    top_k: int = 8,
    filters: Optional[Dict[str, Any]] = None,
) -> List[Dict]:
    pool = await get_async_pool()
    where_sql, params = _build_where(filters, placeholder_start=2)

    sql = f"""
        SELECT
            meeting_id, name, day, day_text, time, time_formatted,
            location, formatted_address, region, types,
            attendance_option, notes, conference_url,
            latitude, longitude,
            1 - (embedding <=> $1::vector) AS score
        FROM meetings
        {where_sql}
        ORDER BY embedding <=> $1::vector
        LIMIT ${len(params) + 2}
    """
    all_params = [query_embedding] + params + [top_k]

    async with pool.acquire() as conn:
        rows = await conn.fetch(sql, *all_params)

    return [_row_to_dict(dict(r)) for r in rows]


# ── Upsert ────────────────────────────────────────────────────────────────────

def create_schema():
    """Create the meetings table, HNSW vector index, and filter indexes if they don't exist."""
    conn = _get_sync_conn()
    with conn.cursor() as cur:
        cur.execute(f"""
            CREATE EXTENSION IF NOT EXISTS vector;

            CREATE TABLE IF NOT EXISTS meetings (
                id                SERIAL PRIMARY KEY,
                meeting_id        TEXT UNIQUE NOT NULL,
                name              TEXT,
                slug              TEXT,
                location          TEXT,
                location_url      TEXT,
                formatted_address TEXT,
                approximate       TEXT,
                latitude          DOUBLE PRECISION,
                longitude         DOUBLE PRECISION,
                region_id         INTEGER,
                region            TEXT,
                regions           JSONB,
                day               INTEGER,
                day_text          TEXT,
                time              TEXT,
                end_time          TEXT,
                time_formatted    TEXT,
                types             TEXT[],
                type_labels       TEXT[],
                attendance_option TEXT,
                notes             TEXT,
                url               TEXT,
                conference_url    TEXT,
                conference_phone  TEXT,
                entity            TEXT,
                entity_url        TEXT,
                updated           TEXT,
                location_id       INTEGER,
                embedding_text    TEXT,
                embedding         vector({settings.embedding_dimensions})
            );

            -- NOTE: Vector index is created separately via create_vector_index()
            -- after data is loaded. pgvector < 0.5 caps at 2000 dims for
            -- ivfflat/hnsw. Exact search (no index) is fast enough for <100k rows.

            CREATE INDEX IF NOT EXISTS meetings_day_idx    ON meetings (day);
            CREATE INDEX IF NOT EXISTS meetings_region_idx ON meetings (region);
            CREATE INDEX IF NOT EXISTS meetings_att_idx    ON meetings (attendance_option);
            CREATE INDEX IF NOT EXISTS meetings_types_idx  ON meetings USING GIN (types);
        """)
    conn.commit()


def create_vector_index(dims: int = 3072, lists: int = 316) -> str:
    """
    pgvector's ivfflat and hnsw indexes both cap at 2000 dimensions.
    For 3072-dim embeddings (gemini-embedding-001) we rely on exact search
    (PostgreSQL sequential scan ordered by cosine distance).

    This is fast enough for up to ~200k rows. At 11k rows it runs in <50ms.
    If you need ANN indexing at >2000 dims, options are:
      - pgvector halfvec type (pgvector >= 0.7.0, halves precision)
      - Switch to a 768-dim embedding model (text-embedding-3-small etc.)
      - Use a dedicated vector DB (Qdrant, Weaviate) as a sidecar
    """
    return (
        "[yellow]Vector index skipped — pgvector caps at 2000 dims for ivfflat/hnsw.\n"
        "  Using exact cosine search (sequential scan). Fast for <200k rows.[/yellow]"
    )


def upsert_meetings(meetings: List[Dict]):
    """Bulk upsert meetings into PostgreSQL."""
    conn = _get_sync_conn()
    sql = """
        INSERT INTO meetings (
            meeting_id, name, slug, day, day_text, time, end_time, time_formatted,
            location, formatted_address, region, types, attendance_option,
            notes, conference_url, latitude, longitude, embedding, embedding_text
        ) VALUES (
            %(meeting_id)s, %(name)s, %(slug)s, %(day)s, %(day_text)s,
            %(time)s, %(end_time)s, %(time_formatted)s,
            %(location)s, %(formatted_address)s, %(region)s,
            %(types)s, %(attendance_option)s,
            %(notes)s, %(conference_url)s, %(latitude)s, %(longitude)s,
            %(embedding)s, %(embedding_text)s
        )
        ON CONFLICT (meeting_id) DO UPDATE SET
            name              = EXCLUDED.name,
            slug              = EXCLUDED.slug,
            day               = EXCLUDED.day,
            day_text          = EXCLUDED.day_text,
            time              = EXCLUDED.time,
            end_time          = EXCLUDED.end_time,
            time_formatted    = EXCLUDED.time_formatted,
            location          = EXCLUDED.location,
            formatted_address = EXCLUDED.formatted_address,
            region            = EXCLUDED.region,
            types             = EXCLUDED.types,
            attendance_option = EXCLUDED.attendance_option,
            notes             = EXCLUDED.notes,
            conference_url    = EXCLUDED.conference_url,
            latitude          = EXCLUDED.latitude,
            longitude         = EXCLUDED.longitude,
            embedding         = EXCLUDED.embedding,
            embedding_text    = EXCLUDED.embedding_text
    """
    with conn.cursor() as cur:
        psycopg2.extras.execute_batch(cur, sql, meetings, page_size=50)
    conn.commit()


# ── Simple filtered list (no vector search) ───────────────────────────────────

async def async_list_meetings(
    day: Optional[str] = None,
    region: Optional[str] = None,
    meeting_type: Optional[str] = None,
    time_of_day: Optional[str] = None,
    limit: int = 20,
    skip: int = 0,
) -> List[Dict]:
    pool = await get_async_pool()
    conditions = []
    params: List[Any] = []

    if day is not None:
        day_num = _day_name_to_num(day)
        params.append(day_num if day_num is not None else day)
        conditions.append(f"day = ${len(params)}")

    if region:
        params.append(f"%{region.upper()}%")
        conditions.append(f"UPPER(region) LIKE ${len(params)}")

    if meeting_type:
        params.append(meeting_type.upper())
        conditions.append(f"${len(params)} = ANY(types)")

    if time_of_day:
        tr = _time_of_day_range(time_of_day)
        if tr:
            params.extend([tr[0], tr[1]])
            conditions.append(f"time >= ${len(params)-1} AND time < ${len(params)}")

    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    params.extend([limit, skip])

    sql = f"""
        SELECT meeting_id, name, day, day_text, time, time_formatted,
               location, formatted_address, region, types,
               attendance_option, notes, conference_url
        FROM meetings
        {where}
        ORDER BY day, time
        LIMIT ${len(params)-1} OFFSET ${len(params)}
    """

    async with pool.acquire() as conn:
        rows = await conn.fetch(sql, *params)

    return [_row_to_dict(dict(r)) for r in rows]


async def async_get_meeting_by_id(meeting_id: str) -> Optional[Dict]:
    pool = await get_async_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT * FROM meetings WHERE meeting_id = $1", meeting_id
        )
    return _row_to_dict(dict(row)) if row else None


# ── Helpers ───────────────────────────────────────────────────────────────────

def _build_where(
    filters: Optional[Dict[str, Any]],
    placeholder_start: int = 1,
) -> Tuple[str, List[Any]]:
    """Build a SQL WHERE clause from a filter dict. Returns (sql_fragment, params)."""
    if not filters:
        return "", []

    conditions = []
    params: List[Any] = []
    i = placeholder_start + 1   # +1 because $1 is always the query vector

    for k, v in filters.items():
        if v is None:
            continue
        if k == "day":
            day_num = _day_name_to_num(v)
            params.append(day_num if day_num is not None else v)
            conditions.append(f"day = ${i}")
            i += 1
        elif k == "region":
            params.append(str(v).upper())
            conditions.append(f"region = ${i}")
            i += 1
        elif k == "types":
            vals = [v] if isinstance(v, str) else list(v)
            for val in vals:
                params.append(val)
                conditions.append(f"${i} = ANY(types)")
                i += 1
        elif k == "attendance_option":
            params.append(v)
            conditions.append(f"attendance_option = ${i}")
            i += 1

    if not conditions:
        return "", []

    return "WHERE " + " AND ".join(conditions), params


def _row_to_dict(row: dict) -> dict:
    """Convert a psycopg2/asyncpg row to a plain dict."""
    out = {}
    for k, v in row.items():
        if k == "embedding":
            continue  # never send the vector back
        if isinstance(v, list):
            out[k] = v
        else:
            out[k] = v
    return out


_DAY_NAME_MAP = {
    "sunday":0,"sun":0,"monday":1,"mon":1,"tuesday":2,"tue":2,"tues":2,
    "wednesday":3,"wed":3,"thursday":4,"thu":4,"thur":4,"thurs":4,
    "friday":5,"fri":5,"saturday":6,"sat":6,
}

def _day_name_to_num(day: Any) -> Optional[int]:
    if isinstance(day, int):
        return day
    if isinstance(day, str):
        try:
            return int(day)
        except ValueError:
            return _DAY_NAME_MAP.get(day.lower().strip())
    return None

def _time_of_day_range(label: str) -> Optional[Tuple[str, str]]:
    return {
        "morning":   ("06:00", "12:00"),
        "afternoon": ("12:00", "17:00"),
        "evening":   ("17:00", "21:00"),
        "night":     ("21:00", "24:00"),
    }.get(label.lower().strip())

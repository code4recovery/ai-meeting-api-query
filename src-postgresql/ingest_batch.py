#!/usr/bin/env python3
"""
ingest_batch.py — Batched Gemini embeddings → PostgreSQL + pgvector.

Replaces ingest.py with true API batching:
  - Sends up to EMBED_BATCH_SIZE texts per Gemini API call (max 100)
  - Dramatically reduces round trips: 776 meetings → ~8 API calls
  - Respects rate limits with inter-batch sleep
  - Otherwise identical to ingest.py

Usage:
    python ingest_local_ollama.py
    python ingest_local_ollama.py --skip-inactive
    python ingest_local_ollama.py --skip-inactive --embed-batch 100
    python ingest_local_ollama.py --dry-run
"""
import sys, os, argparse, json, time
from pathlib import Path
from typing import List

# ── Path setup ────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.chdir(HERE)

from dotenv import load_dotenv
load_dotenv(HERE / ".env")

from rich.console import Console
from rich.progress import (
    Progress, SpinnerColumn, BarColumn,
    TextColumn, TimeElapsedColumn, MofNCompleteColumn,
)
from rich.table import Table
from rich import box

from google import genai
from google.genai import types as genai_types

from config import settings
from embeddings import build_document_text
from vectorstore import create_schema, upsert_meetings, _get_sync_conn, create_vector_index

console = Console()

# ── Day / type maps ───────────────────────────────────────────────────────────
DAY_NAMES = {0:"Sunday",1:"Monday",2:"Tuesday",3:"Wednesday",
             4:"Thursday",5:"Friday",6:"Saturday"}

TYPE_LABELS = {
    "12x12":"12 Steps & 12 Traditions","1HR":"One Hour","A":"Atheist/Agnostic",
    "ABSI":"As Bill Sees It","ASL":"Sign Language","B":"Beginners","BE":"Newcomer",
    "BS":"Book Study","C":"Closed","CAN":"Candlelight","CF":"Child Friendly",
    "D":"Discussion","DR":"Daily Reflections","EN":"Español","InP":"In Person",
    "LGBTQ":"LGBTQ+","LIT":"Literature","LS":"Living Sober","M":"Men",
    "MED":"Meditation","NB":"Non-Binary","O":"Open","ONL":"Online/Virtual",
    "Part":"Participation","QA":"Q&A","S":"Spanish","SEN":"Seniors",
    "SP":"Speaker","SS":"Step Study","ST":"Step","T":"Traditions",
    "TC":"Temp Closed","VM":"Virtual","W":"Women","X":"Open to All",
    "XT":"Open to All+","Y":"Young People",
}


# ── Batched embedding ─────────────────────────────────────────────────────────

def embed_batch_api(
    texts: List[str],
    task_type: str = "retrieval_document",
    batch_size: int = 100,
    sleep_between: float = 0.5,
) -> List[List[float]]:
    """
    Embed a list of texts using the Gemini API in true batches.
    Sends up to `batch_size` texts per API call (Gemini max = 100).
    Returns a list of float vectors in the same order as input.
    """
    client = genai.Client(api_key=settings.gemini_api_key)
    all_embeddings = []

    with Progress(
        SpinnerColumn(), TextColumn("{task.description}"),
        BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Embedding (batched)", total=len(texts))

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]

            # Retry up to 3 times on transient errors
            for attempt in range(3):
                try:
                    result = client.models.embed_content(
                        model=settings.gemini_embedding_model,
                        contents=batch_texts,
                        config=genai_types.EmbedContentConfig(
                            task_type=task_type,
                            output_dimensionality=settings.embedding_dimensions,
                        ),
                    )
                    batch_vecs = [e.values for e in result.embeddings]
                    all_embeddings.extend(batch_vecs)
                    progress.advance(task, len(batch_texts))
                    break
                except Exception as exc:
                    msg = str(exc)
                    if attempt == 2:
                        raise RuntimeError(
                            f"Embedding batch {i//batch_size + 1} failed after 3 attempts: {msg}"
                        ) from exc
                    wait = 2 ** (attempt + 1)
                    console.print(f"  [yellow]Batch error (attempt {attempt+1}), retrying in {wait}s: {msg[:80]}[/yellow]")
                    time.sleep(wait)

            # Brief pause between batches to respect rate limits
            if i + batch_size < len(texts):
                time.sleep(sleep_between)

    return all_embeddings


# ── Normalise ─────────────────────────────────────────────────────────────────

def normalise(raw: dict) -> dict:
    day = raw.get("day")
    try: day = int(day)
    except: day = None

    types = raw.get("types", [])
    if isinstance(types, str):
        types = [t.strip() for t in types.split(",") if t.strip()]

    return {
        "meeting_id":        str(raw["id"]),
        "name":              raw.get("name",""),
        "slug":              raw.get("slug",""),
        "location":          raw.get("location","") or raw.get("location_text",""),
        "location_url":      raw.get("location_url",""),
        "formatted_address": raw.get("formatted_address",""),
        "approximate":       raw.get("approximate",""),
        "latitude":          raw.get("latitude"),
        "longitude":         raw.get("longitude"),
        "region_id":         raw.get("region_id"),
        "region":            raw.get("region",""),
        "regions":           raw.get("regions",[]),
        "day":               day,
        "day_text":          DAY_NAMES.get(day,"") if day is not None else "",
        "time":              raw.get("time",""),
        "end_time":          raw.get("end_time",""),
        "time_formatted":    raw.get("time_formatted",""),
        "types":             [str(t) for t in types if t is not None],
        "type_labels":       [TYPE_LABELS.get(str(t), str(t)) for t in types if t is not None],
        "attendance_option": raw.get("attendance_option",""),
        "notes":             raw.get("notes","") or "",
        "url":               raw.get("url",""),
        "conference_url":    raw.get("conference_url","") or "",
        "conference_phone":  raw.get("conference_phone","") or "",
        "entity":            raw.get("entity",""),
        "entity_url":        raw.get("entity_url",""),
        "updated":           raw.get("updated",""),
        "location_id":       raw.get("location_id"),
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def run(
    file_path: str = "meetings.json",
    skip_inactive: bool = False,
    limit: int = 0,
    dry_run: bool = False,
    embed_batch: int = 100,
    upsert_batch: int = 50,
):
    console.rule("[bold blue]AA Meetings — Batched Gemini → PostgreSQL[/bold blue]")

    # ── Validate config ───────────────────────────────────────────────────
    if not settings.gemini_api_key or "your_" in settings.gemini_api_key:
        console.print("[red]GEMINI_API_KEY not set in .env[/red]"); sys.exit(1)
    if not settings.pg_dsn or "your" in settings.pg_dsn:
        console.print("[red]PG_DSN not set in .env[/red]"); sys.exit(1)

    console.print(f"  Gemini embed model : {settings.gemini_embedding_model}")
    console.print(f"  Embedding dims     : {settings.embedding_dimensions}")
    console.print(f"  Embed batch size   : {embed_batch} texts/API call")
    console.print(f"  PostgreSQL         : {settings.pg_dsn.split('@')[-1]}")

    # ── Load JSON ─────────────────────────────────────────────────────────
    p = Path(file_path)
    if not p.exists():
        console.print(f"[red]File not found: {file_path}[/red]"); sys.exit(1)

    with open(p) as f:
        raw_data = json.load(f)
    console.print(f"\n[green]✓[/green] Loaded {len(raw_data)} records from [bold]{p.name}[/bold]")

    if skip_inactive:
        before = len(raw_data)
        raw_data = [m for m in raw_data if m.get("attendance_option") != "inactive"]
        console.print(f"  Skipped {before-len(raw_data)} inactive → {len(raw_data)} remaining")

    if limit:
        raw_data = raw_data[:limit]
        console.print(f"  Limit applied → {len(raw_data)} meetings")

    # ── Normalise ─────────────────────────────────────────────────────────
    meetings = [normalise(m) for m in raw_data]

    # ── Build all embed texts upfront ─────────────────────────────────────
    console.print("\n[cyan]Building document texts...[/cyan]")
    embed_texts = [build_document_text(m) for m in meetings]
    console.print(f"[green]✓[/green] Built {len(embed_texts)} document texts")
    console.print(f"\n[bold]Sample:[/bold]\n{embed_texts[0]}\n")

    if dry_run:
        api_calls = (len(embed_texts) + embed_batch - 1) // embed_batch
        console.print(f"[yellow]--dry-run: would make ~{api_calls} API calls for {len(embed_texts)} texts (batch={embed_batch})[/yellow]")
        console.print("[yellow]Stopping before embed + DB write[/yellow]")
        return

    # ── Create schema ─────────────────────────────────────────────────────
    console.print("\n[cyan]Creating schema + indexes if not exists...[/cyan]")
    create_schema()
    console.print("[green]✓[/green] Schema ready")

    # ── Embed in batches ──────────────────────────────────────────────────
    api_calls = (len(embed_texts) + embed_batch - 1) // embed_batch
    console.print(f"\n[cyan]Generating embeddings — {len(embed_texts)} texts in ~{api_calls} API calls (batch={embed_batch})...[/cyan]")

    t0 = time.time()
    vectors = embed_batch_api(embed_texts, batch_size=embed_batch)
    elapsed = time.time() - t0

    if len(vectors) != len(meetings):
        console.print(f"[red]Mismatch: {len(vectors)} vectors for {len(meetings)} meetings[/red]")
        sys.exit(1)

    for m, vec, txt in zip(meetings, vectors, embed_texts):
        m["embedding"]      = vec
        m["embedding_text"] = txt

    console.print(
        f"[green]✓[/green] Embeddings done — "
        f"{len(vectors)} vectors, dims={len(vectors[0])}, "
        f"time={elapsed:.1f}s, ~{api_calls} API calls"
    )

    # ── Truncate table ────────────────────────────────────────────────────
    console.print("\n[cyan]Truncating meetings table...[/cyan]")
    conn = _get_sync_conn()
    with conn.cursor() as cur:
        cur.execute("TRUNCATE TABLE meetings RESTART IDENTITY;")
    conn.commit()
    console.print("[green]✓[/green] Table truncated")

    # ── Upsert in batches ─────────────────────────────────────────────────
    console.print(f"\n[cyan]Upserting to PostgreSQL in batches of {upsert_batch}...[/cyan]")
    total_upserted = 0
    with Progress(
        SpinnerColumn(), TextColumn("{task.description}"),
        BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Upserting", total=len(meetings))
        for i in range(0, len(meetings), upsert_batch):
            batch = meetings[i:i + upsert_batch]
            upsert_meetings(batch)
            total_upserted += len(batch)
            progress.advance(task, len(batch))

    console.print(f"[green]✓[/green] Upserted {total_upserted} meetings")

    # ── Vector index ──────────────────────────────────────────────────────
    console.print("\n[cyan]Creating vector index...[/cyan]")
    index_status = create_vector_index(dims=len(vectors[0]))
    console.print(f"  {index_status}")

    # ── Summary ───────────────────────────────────────────────────────────
    from collections import Counter
    att_counts = Counter(m.get("attendance_option","") for m in meetings)
    t = Table(title="Ingestion Summary", box=box.ROUNDED, header_style="bold cyan")
    t.add_column("Metric");  t.add_column("Value", justify="right")
    t.add_row("Total processed",    str(len(meetings)))
    t.add_row("Embedding model",    settings.gemini_embedding_model)
    t.add_row("Embedding dims",     str(len(vectors[0])))
    t.add_row("API calls made",     str(api_calls))
    t.add_row("Embed time (s)",     f"{elapsed:.1f}")
    t.add_row("PostgreSQL DSN",     settings.pg_dsn.split("@")[-1])
    for att, cnt in sorted(att_counts.items()):
        t.add_row(f"  · {att}", str(cnt))
    console.print(t)
    console.rule("[bold green]Done — run cli.py or start api.py[/bold green]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batched Gemini embeddings → PostgreSQL")
    parser.add_argument("--file",          default="meetings.json")
    parser.add_argument("--skip-inactive", action="store_true")
    parser.add_argument("--limit",         type=int, default=0)
    parser.add_argument("--embed-batch",   type=int, default=100,
                        help="Texts per Gemini API call (max 100)")
    parser.add_argument("--upsert-batch",  type=int, default=50,
                        help="Rows per PostgreSQL upsert batch")
    parser.add_argument("--dry-run",       action="store_true")
    args = parser.parse_args()
    run(
        file_path=args.file,
        skip_inactive=args.skip_inactive,
        limit=args.limit,
        embed_batch=args.embed_batch,
        upsert_batch=args.upsert_batch,
        dry_run=args.dry_run,
    )

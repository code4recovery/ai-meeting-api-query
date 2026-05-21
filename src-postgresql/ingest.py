#!/usr/bin/env python3
"""
ingest.py — Load meetings.json → Gemini embeddings → PostgreSQL + pgvector.

Usage:
    python ingest.py
    python ingest.py --file /path/to/meetings.json
    python ingest.py --skip-inactive
    python ingest.py --skip-inactive --limit 50 --dry-run
"""
import sys, os, argparse, json, time
from pathlib import Path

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

from config import settings
from embeddings import embed_document, build_document_text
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
        "types":             types,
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


def run(
    file_path: str = "meetings.json",
    skip_inactive: bool = False,
    limit: int = 0,
    dry_run: bool = False,
    batch_size: int = 50,
):
    console.rule("[bold blue]AA Meetings — PostgreSQL Ingestion[/bold blue]")

    # ── Validate config ───────────────────────────────────────────────────
    if not settings.gemini_api_key or "your_" in settings.gemini_api_key:
        console.print("[red]GEMINI_API_KEY not set in .env[/red]"); sys.exit(1)
    if not settings.pg_dsn or "your" in settings.pg_dsn:
        console.print("[red]PG_DSN not set in .env[/red]"); sys.exit(1)

    console.print(f"  Gemini embed model: {settings.gemini_embedding_model}")
    console.print(f"  PostgreSQL:         {settings.pg_dsn.split('@')[-1]}")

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

    console.print(f"\n[bold]Sample embed text:[/bold]")
    console.print(build_document_text(meetings[0]))

    if dry_run:
        console.print("\n[yellow]--dry-run: stopping before embed + DB write[/yellow]")
        return

    # ── Create schema ─────────────────────────────────────────────────────
    console.print("\n[cyan]Creating schema + indexes if not exists...[/cyan]")
    create_schema()
    console.print("[green]✓[/green] Schema ready")

    # ── Embed ─────────────────────────────────────────────────────────────
    console.print(f"\n[cyan]Generating embeddings ({len(meetings)} meetings)...[/cyan]")
    with Progress(
        SpinnerColumn(), TextColumn("{task.description}"),
        BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Embedding", total=len(meetings))
        for i, m in enumerate(meetings):
            doc_text = build_document_text(m)
            m["embedding"]      = embed_document(doc_text)
            m["embedding_text"] = doc_text
            progress.advance(task)
            if (i + 1) % 100 == 0:
                time.sleep(1)

    console.print(f"[green]✓[/green] Embeddings done  (dims={len(meetings[0]['embedding'])})")

    # ── Truncate table ────────────────────────────────────────────────────
    console.print("\n[cyan]Truncating meetings table...[/cyan]")
    conn = _get_sync_conn()
    with conn.cursor() as cur:
        cur.execute("TRUNCATE TABLE meetings RESTART IDENTITY;")
    conn.commit()
    console.print("[green]✓[/green] Table truncated")

    # ── Upsert in batches ─────────────────────────────────────────────────
    console.print(f"\n[cyan]Upserting to PostgreSQL in batches of {batch_size}...[/cyan]")
    total_upserted = 0
    with Progress(
        SpinnerColumn(), TextColumn("{task.description}"),
        BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Upserting", total=len(meetings))
        for i in range(0, len(meetings), batch_size):
            batch = meetings[i:i+batch_size]
            upsert_meetings(batch)
            total_upserted += len(batch)
            progress.advance(task, len(batch))

    console.print(f"[green]✓[/green] Upserted {total_upserted} meetings")

    # ── Vector index ──────────────────────────────────────────────────────
    console.print("\n[cyan]Creating vector index...[/cyan]")
    index_status = create_vector_index(dims=len(meetings[0]["embedding"]))
    console.print(f"  {index_status}")

    # ── Summary ───────────────────────────────────────────────────────────
    from collections import Counter
    att_counts = Counter(m.get("attendance_option","") for m in meetings)
    t = Table(title="Ingestion Summary", box=box.ROUNDED, header_style="bold cyan")
    t.add_column("Metric");  t.add_column("Value", justify="right")
    t.add_row("Total processed",    str(len(meetings)))
    t.add_row("Embedding model",    settings.gemini_embedding_model)
    t.add_row("Embedding dims",     str(len(meetings[0]["embedding"])))
    t.add_row("PostgreSQL DSN",     settings.pg_dsn.split("@")[-1])
    for att, cnt in sorted(att_counts.items()):
        t.add_row(f"  · {att}", str(cnt))
    console.print(t)
    console.rule("[bold green]Done — run cli.py or start api.py[/bold green]")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest meetings.json into PostgreSQL + pgvector")
    parser.add_argument("--file",          default="meetings.json")
    parser.add_argument("--skip-inactive", action="store_true")
    parser.add_argument("--limit",         type=int, default=0)
    parser.add_argument("--batch-size",    type=int, default=50)
    parser.add_argument("--dry-run",       action="store_true")
    args = parser.parse_args()
    run(
        file_path=args.file,
        skip_inactive=args.skip_inactive,
        limit=args.limit,
        batch_size=args.batch_size,
        dry_run=args.dry_run,
    )

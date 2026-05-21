# AA Meetings — PostgreSQL + pgvector RAG

Natural language search over AA meetings using Google Gemini embeddings
and PostgreSQL with the pgvector extension.

---

## Directory layout

```
vector-search/
├── .env               # your credentials (copy from .env.example)
├── .env.example       # template
├── requirements.txt
├── README.md
├── config.py          # settings (loaded from .env)
├── embeddings.py      # Gemini embedding wrapper
├── vectorstore.py     # PostgreSQL + pgvector queries
├── rag.py             # RAG chain: embed → search → LLM
├── ingest.py          # load meetings.json → PostgreSQL
├── cli.py             # interactive terminal
└── api.py             # FastAPI REST server
```

---

## Prerequisites

### 1. PostgreSQL with pgvector

**Self-hosted (Ubuntu/Debian):**
```bash
sudo apt install postgresql postgresql-contrib
sudo apt install postgresql-16-pgvector   # match your PG version

# Verify pgvector is available
sudo -u postgres psql -c "SELECT * FROM pg_available_extensions WHERE name = 'vector';"
```

**Supabase (free managed option):**
- Create a project at https://supabase.com
- pgvector is pre-installed
- Copy the connection string from Settings → Database → Connection string (URI mode)

### 2. Python packages
```bash
cd vector-search
pip install -r requirements.txt
```

---

## Setup

### 1. Configure .env
```bash
cp .env.example .env
nano .env
```

Fill in:
```
GEMINI_API_KEY=your_key_here
PG_DSN=postgresql://user:password@localhost:5432/aa_meetings
```

### 2. Create the database (self-hosted only)
```bash
sudo -u postgres createuser --interactive   # create your user
sudo -u postgres createdb aa_meetings -O youruser
```

Supabase users skip this — the database already exists.

### 3. Ingest meetings
Place `meetings.json` in the `vector-search/` directory, then:
```bash
python ingest.py --skip-inactive
```

Options:
```
--file PATH        Path to meetings.json (default: ./meetings.json)
--skip-inactive    Skip meetings with attendance_option=inactive
--limit N          Only ingest first N meetings (for testing)
--batch-size N     DB batch size (default: 50)
--dry-run          Parse and normalise only — no embed or DB write
```

---

## Running

### CLI
```bash
python cli.py
```

### API server
```bash
uvicorn api:app --host 127.0.0.1 --port 8000 --reload
```

Interactive docs: http://localhost:8000/docs

---

## API endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Config + connection check |
| POST | `/query` | Full RAG — question → Gemini answer + cited meetings |
| POST | `/search/vector` | Raw pgvector search, no LLM |
| GET | `/meetings` | Filter by day/region/type/time (no embeddings) |
| GET | `/meetings/{id}` | Single meeting by meeting_id |
| POST | `/ingest/trigger` | Re-ingest meetings.json in background |

### Example POST /query
```bash
curl -X POST https://yourdomain.com:8001/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Big Book meetings on Tuesday evenings in Long Beach"}'
```

Response:
```json
{
  "question": "Big Book meetings on Tuesday evenings in Long Beach",
  "answer": "Here are the Big Book meetings on Tuesday evenings in Long Beach...",
  "meetings_cited": [ ... ],
  "total_cited": 3
}
```

---

## Meeting type codes

| Code | Meaning |
|------|---------|
| BB | Big Book |
| D | Discussion |
| O | Open |
| C | Closed |
| W | Women |
| M | Men |
| ONL | Online |
| SP | Speaker |
| ST | Step |
| 12x12 | 12 Steps & 12 Traditions |
| LGBTQ | LGBTQ+ |
| MED | Meditation |
| Y | Young People |

---

## Day numbers

| Number | Day |
|--------|-----|
| 0 | Sunday |
| 1 | Monday |
| 2 | Tuesday |
| 3 | Wednesday |
| 4 | Thursday |
| 5 | Friday |
| 6 | Saturday |

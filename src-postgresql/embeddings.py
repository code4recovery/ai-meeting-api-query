"""
embeddings.py — Gemini embedding wrapper (google-genai SDK).
Model: gemini-embedding-001  (3072 dims)
"""
import time
import logging
from typing import List

from google import genai
from google.genai import types as genai_types
from google.api_core import exceptions as google_exceptions
from tenacity import (
    retry, stop_after_attempt, wait_exponential,
    retry_if_exception, before_sleep_log,
)

from config import settings

log = logging.getLogger(__name__)

_client = None

def _get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=settings.gemini_api_key)
    return _client


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    if isinstance(exc, google_exceptions.GoogleAPICallError):
        return exc.grpc_status_code is None or getattr(exc, "code", 500) >= 500
    return False


@retry(
    retry=retry_if_exception(_is_retryable),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    before_sleep=before_sleep_log(log, logging.WARNING),
    reraise=True,
)
def embed_text(text: str, task_type: str = "RETRIEVAL_QUERY") -> List[float]:
    """Embed a single string. Returns 3072-dim float list."""
    try:
        result = _get_client().models.embed_content(
            model=settings.gemini_embedding_model,
            contents=text,
            config=genai_types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=settings.embedding_dimensions,
            ),
        )
        return result.embeddings[0].values
    except Exception as exc:
        msg = str(exc)
        if "API_KEY" in msg.upper() or "api key" in msg.lower():
            raise RuntimeError(f"Gemini API key invalid. Check GEMINI_API_KEY in .env\n→ {msg}") from exc
        if "not found" in msg.lower() or "not supported" in msg.lower():
            raise RuntimeError(
                f"Embedding model '{settings.gemini_embedding_model}' not found. "
                f"Use 'gemini-embedding-001'\n→ {msg}"
            ) from exc
        if "quota" in msg.lower() or "429" in msg:
            raise RuntimeError(f"Gemini quota exceeded.\n→ {msg}") from exc
        raise


def embed_document(text: str) -> List[float]:
    return embed_text(text, task_type="RETRIEVAL_DOCUMENT")

def embed_query(text: str) -> List[float]:
    return embed_text(text, task_type="RETRIEVAL_QUERY")

def embed_batch(texts: List[str], task_type: str = "RETRIEVAL_DOCUMENT") -> List[List[float]]:
    embeddings = []
    for i, text in enumerate(texts):
        embeddings.append(embed_text(text, task_type=task_type))
        if (i + 1) % 100 == 0:
            time.sleep(1)
    return embeddings


# ── Document text builder ─────────────────────────────────────────────────────

_DAY_MAP = {
    0: "Sunday", 1: "Monday", 2: "Tuesday", 3: "Wednesday",
    4: "Thursday", 5: "Friday", 6: "Saturday",
}

_TYPE_MAP = {
    "12x12":"12 Steps & 12 Traditions","1HR":"One Hour Meeting",
    "A":"Atheist/Agnostic","ABSI":"As Bill Sees It","ASL":"Sign Language",
    "B":"Beginners","BE":"Newcomer","BS":"Book Study","C":"Closed",
    "CAN":"Candlelight","CF":"Child Friendly","D":"Discussion",
    "DR":"Daily Reflections","EN":"En Español","InP":"In Person",
    "LGBTQ":"LGBTQ+","LIT":"Literature","LS":"Living Sober","M":"Men",
    "MED":"Meditation","NB":"Non-Binary","O":"Open","ONL":"Online/Virtual",
    "Part":"Participation","QA":"Question & Answer","S":"Spanish",
    "SEN":"Seniors","SP":"Speaker","SS":"Step Study","ST":"Step",
    "T":"Traditions","TC":"Temp Closed","VM":"Virtual Meeting",
    "W":"Women","X":"Open to All","XT":"Open to All+","Y":"Young People",
}

def build_document_text(meeting: dict) -> str:
    parts = []
    if meeting.get("name"):
        parts.append(f"Meeting: {meeting['name']}")
    loc = meeting.get("location", "")
    if loc:
        parts.append(f"Location: {loc}")
    addr = meeting.get("formatted_address", "")
    if addr:
        parts.append(f"Address: {addr}")
    day = _DAY_MAP.get(meeting.get("day")) or meeting.get("day_text", "")
    if day:
        parts.append(f"Day: {day}")
    t = meeting.get("time_formatted") or meeting.get("time", "")
    if t:
        parts.append(f"Time: {t}")
    if meeting.get("region"):
        parts.append(f"Region: {meeting['region']}")
    types = meeting.get("types", [])
    if types:
        labels = [_TYPE_MAP.get(str(c), str(c)) for c in (types if isinstance(types, list) else [types]) if c is not None]
        parts.append(f"Meeting types: {', '.join(labels)}")
    att = meeting.get("attendance_option", "")
    if att:
        parts.append(f"Attendance: {att.replace('_', ' ')}")
    notes = (meeting.get("notes") or "").strip()
    if notes:
        parts.append(f"Notes: {notes[:300]}")
    return ". ".join(parts)

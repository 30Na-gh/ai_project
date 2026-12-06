"""M4 (LLM mode): local Ollama client with JSON-schema locked output.

Supports >= 2 local models (config.OLLAMA_MODELS), Persian few-shot prompt,
temperature=0, persistent disk cache in cache/extract/ keyed by content hash
+ model name, and a clean offline/cache fallback (never crashes).
HTTP transport is stdlib urllib against the local Ollama REST API.
"""
from __future__ import annotations

import hashlib
import json
import re
import urllib.error
import urllib.request
from pathlib import Path

import config
from extract.preprocess import normalize_match, to_latin_digits
from extract.regex_extractor import Reference, ReferenceRegistry, as_clause
from schema import Edge

PROMPT_VERSION = "1"
logger = config.get_logger(__name__)

LLM_RESPONSE_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "relations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "relation_type": {
                        "type": "string",
                        "enum": ["repeal", "amend", "supplement",
                                 "exception", "supersede", "none"],
                    },
                    "target_level": {"type": "string", "enum": ["clause", "document"]},
                    "clause_type": {"type": ["string", "null"]},
                    "clause_number": {"type": ["string", "null"]},
                    "doc_number": {"type": "string"},
                    "doc_date": {"type": ["string", "null"]},
                    "new_text": {"type": ["string", "null"]},
                    "scope": {"type": "string", "enum": ["full", "partial"]},
                    "confidence": {"type": "number"},
                },
                "required": ["relation_type", "target_level", "doc_number"],
            },
        }
    },
    "required": ["relations"],
}

SYSTEM_PROMPT_FA = (
    "شما یک استخراج‌گر روابط حقوقی از متن بخشنامه‌های فارسی هستید. "
    "از متن بند، فقط ارجاع‌های صریح به بندها یا بخشنامه‌های دیگر را استخراج کنید. "
    "نوع رابطه یکی از repeal (لغو)، amend (اصلاح)، supplement (الحاق)، "
    "exception (استثنا)، supersede (جایگزینی) یا none است. "
    "اگر ارجاع صریحی وجود ندارد (مانند عبارت «کلیه مقررات مغایر ملغی است»)، "
    "فهرست relations را خالی برگردانید. خروجی فقط JSON معتبر مطابق schema باشد."
)

FEW_SHOT: list[dict] = [
    {
        "role": "user",
        "content": "سقف تسهیلات 500 میلیون ریال است. بند ۱ بخشنامه شماره ۱۴۰۰/۲۰۱ مورخ ۱۴۰۰/۰۲/۰۲ به‌طور کامل لغو می‌گردد.",
    },
    {
        "role": "assistant",
        "content": json.dumps({"relations": [{
            "relation_type": "repeal", "target_level": "clause",
            "clause_type": "بند", "clause_number": "1",
            "doc_number": "1400/201", "doc_date": "1400/02/02",
            "new_text": None, "scope": "full", "confidence": 0.95,
        }]}, ensure_ascii=False),
    },
    {
        "role": "user",
        "content": "ماده ۱ بخشنامه شماره ۱۳۹۹/۱۱۸ مورخ ۱۳۹۹/۰۶/۱۵ به شرح زیر اصلاح می‌شود: «سقف مرخصی ۳۰ روز است.»",
    },
    {
        "role": "assistant",
        "content": json.dumps({"relations": [{
            "relation_type": "amend", "target_level": "clause",
            "clause_type": "ماده", "clause_number": "1",
            "doc_number": "1399/118", "doc_date": "1399/06/15",
            "new_text": "سقف مرخصی ۳۰ روز است.", "scope": "partial", "confidence": 0.95,
        }]}, ensure_ascii=False),
    },
]

_DOC_NUMBER_RE = re.compile(r"^\d{4}/\d+$")


def _http_json(url: str, payload: dict | None, timeout: float) -> dict:
    """Single HTTP round-trip to the local Ollama API (stdlib only)."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def ollama_available(base_url: str = config.OLLAMA_BASE_URL,
                     timeout: float = config.OLLAMA_HEALTH_TIMEOUT) -> bool:
    try:
        _http_json(f"{base_url}/api/tags", None, timeout)
        return True
    except (urllib.error.URLError, OSError, ValueError, TimeoutError):
        return False


def cache_key(text: str, model: str) -> str:
    payload = f"{PROMPT_VERSION}|{model}|{normalize_match(text)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cache_path(cache_dir: Path, text: str, model: str) -> Path:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", model)
    return Path(cache_dir) / f"{slug}_{cache_key(text, model)}.json"


def _valid_relation(item) -> bool:
    if not isinstance(item, dict):
        return False
    if item.get("relation_type") not in (
        "repeal", "amend", "supplement", "exception", "supersede", "none"
    ):
        return False
    if item.get("target_level") not in ("clause", "document"):
        return False
    number = to_latin_digits(str(item.get("doc_number", "")))
    if not _DOC_NUMBER_RE.match(number):
        return False
    if item["target_level"] == "clause" and not (
        item.get("clause_type") and item.get("clause_number")
    ):
        return False
    return True


def _parse_response(content: str) -> tuple[list[dict], int]:
    """Parse + schema-check the model output; returns (valid items, malformed)."""
    try:
        parsed = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return [], 1
    items = parsed.get("relations") if isinstance(parsed, dict) else None
    if not isinstance(items, list):
        return [], 1
    valid = [item for item in items if _valid_relation(item)]
    return valid, len(items) - len(valid)


def _load_cache(path: Path) -> list[dict] | None:
    try:
        with open(path, encoding="utf-8") as fh:
            entry = json.load(fh)
        items = entry["response"]["relations"]
        if isinstance(items, list) and all(_valid_relation(i) for i in items):
            return items
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None


def _save_cache(path: Path, text: str, model: str, items: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "prompt_version": PROMPT_VERSION,
        "model": model,
        "text_hash": cache_key(text, model),
        "response": {"relations": items},
    }
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(entry, fh, ensure_ascii=False, indent=1)


def extract_llm(clauses: list, registry: ReferenceRegistry | None = None,
                model: str = config.OLLAMA_MODELS[0],
                cache_dir: Path = config.CACHE_EXTRACT_DIR,
                base_url: str = config.OLLAMA_BASE_URL) -> tuple[list[Edge], dict]:
    """Extract edges with a local Ollama model; graceful offline/cache fallback.

    Returns (edges, status). status includes offline/cache counters and a
    Persian message. Never raises on network failure.
    """
    if model not in config.OLLAMA_MODELS and model not in _extra_models:
        raise ValueError(f"مدل LLM پشتیبانی نمی‌شود: «{model}»")
    clauses = [as_clause(c) for c in clauses]
    edges: list[Edge] = []
    status = {"model": model, "offline": False, "cache_hits": 0,
              "cache_misses": 0, "malformed": 0, "message_fa": ""}
    available: bool | None = None
    for clause in clauses:
        path = _cache_path(cache_dir, clause.text, model)
        items = _load_cache(path)
        if items is not None:
            status["cache_hits"] += 1
        else:
            status["cache_misses"] += 1
            if available is None:
                available = ollama_available(base_url)
            if not available:
                status["offline"] = True
                continue
            payload = {
                "model": model,
                "messages": [{"role": "system", "content": SYSTEM_PROMPT_FA}]
                + FEW_SHOT + [{"role": "user", "content": clause.text}],
                "stream": False,
                "format": LLM_RESPONSE_SCHEMA,
                "options": {"temperature": config.LLM_TEMPERATURE},
            }
            try:
                response = _http_json(f"{base_url}/api/chat", payload,
                                      config.OLLAMA_REQUEST_TIMEOUT)
                content = response["message"]["content"]
            except (urllib.error.URLError, OSError, ValueError, KeyError, TimeoutError):
                status["offline"] = True
                available = False
                continue
            items, malformed = _parse_response(content)
            status["malformed"] += malformed
            _save_cache(path, clause.text, model, items)
        edges.extend(_items_to_edges(items, clause, registry))
    if status["offline"]:
        status["message_fa"] = (
            "سرویس Ollama در دسترس نیست؛ فقط نتایج کش‌شده استفاده شد "
            "(حالت آفلاین)."
        )
        logger.warning(status["message_fa"])
    else:
        status["message_fa"] = "استخراج LLM با موفقیت انجام شد."
    return edges, status


_extra_models: set[str] = set()


def register_model(model: str) -> None:
    """Allow additional local model names beyond the two defaults."""
    _extra_models.add(model)


def _items_to_edges(items: list[dict], clause, registry: ReferenceRegistry | None) -> list[Edge]:
    edges: list[Edge] = []
    for item in items:
        relation = item["relation_type"]
        if relation == "none":
            continue
        doc_number = to_latin_digits(str(item["doc_number"]))
        ref = Reference(
            doc_number=doc_number,
            doc_date=to_latin_digits(str(item.get("doc_date") or "")),
            clause_type=item.get("clause_type") if item["target_level"] == "clause" else None,
            clause_number=to_latin_digits(str(item["clause_number"]))
            if item["target_level"] == "clause" else None,
        )
        target = registry.resolve(ref) if registry else None
        if target is None:
            target = f"missing:{doc_number}"
        scope = item.get("scope")
        if scope not in ("full", "partial"):
            scope = "partial" if relation in ("amend", "supplement") else "full"
        confidence = item.get("confidence", 0.8)
        if not isinstance(confidence, (int, float)) or not 0.0 <= confidence <= 1.0:
            confidence = 0.8
        edges.append(Edge(
            source=clause.clause_id, target=target, relation_type=relation,
            date=clause.date, effective_date=clause.date, scope=scope,
            new_text=item.get("new_text"), confidence=float(confidence),
        ))
    return edges


__all__ = [
    "LLM_RESPONSE_SCHEMA", "SYSTEM_PROMPT_FA", "FEW_SHOT", "PROMPT_VERSION",
    "ollama_available", "cache_key", "extract_llm", "register_model",
]
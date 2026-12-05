"""Shared test helpers: dataset loading with session-wide caching."""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config  # noqa: E402


@lru_cache(maxsize=None)
def load_dataset(name: str) -> dict:
    directory = config.DATASET_DIRS[name]
    data = {}
    for key, filename in (
        ("clauses", config.CLAUSES_FILE), ("edges", config.EDGES_FILE),
        ("gold", config.GOLD_FILE), ("queries", config.QUERIES_FILE),
        ("meta", config.META_FILE),
    ):
        with open(directory / filename, encoding="utf-8") as fh:
            data[key] = json.load(fh)
    return data


def has_persian(text: str) -> bool:
    return any("\u0600" <= ch <= "\u06ff" for ch in text)


def make_clause(cid: str, doc_id: str, date: str = "1400/01/01",
                parent: str | None = None, ctype: str = "\u0628\u0646\u062f",
                number: str = "1", text: str | None = None) -> dict:
    """Crafted clause dict for unit tests (Persian payload, English identifiers)."""
    return {
        "clause_id": cid, "doc_id": doc_id,
        "title": f"\u0628\u062e\u0634\u0646\u0627\u0645\u0647 \u0634\u0645\u0627\u0631\u0647 {doc_id} \u062f\u0631\u0628\u0627\u0631\u0647 \u062a\u0633\u0647\u06cc\u0644\u0627\u062a \u0628\u0627\u0646\u06a9\u06cc",
        "number": number, "date": date, "topic": "\u062a\u0633\u0647\u06cc\u0644\u0627\u062a \u0628\u0627\u0646\u06a9\u06cc",
        "clause_type": ctype, "parent_clause_id": parent,
        "text": text or f"\u0645\u062a\u0646 \u0646\u0645\u0648\u0646\u0647 \u0628\u0646\u062f {cid} \u0628\u0631\u0627\u06cc \u0622\u0632\u0645\u0648\u0646.",
    }


def make_edge(source: str, target: str, relation: str, date: str,
              effective_date: str | None = None, scope: str = "full",
              new_text: str | None = None, confidence: float = 1.0) -> dict:
    return {
        "source": source, "target": target, "relation_type": relation,
        "date": date, "effective_date": effective_date or date,
        "scope": scope, "new_text": new_text,
        "confidence": confidence, "low_confidence_flag": False,
    }
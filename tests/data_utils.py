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
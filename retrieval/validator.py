"""M10: input validation (Pydantic + hand-written rules).

Rejects empty / too-short / non-Persian / gibberish queries, invalid Jalali
dates and below-threshold similarity matches. Hard rule: invalid input yields
an empty result list plus a clear Persian error message.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from pydantic import BaseModel, Field, ValidationError, field_validator

import config
from extract.preprocess import normalize, tokenize
from schema import validate_jalali_date

_GIBBERISH_RUN_RE = re.compile(r"(.)\1{5,}")
_PERSIAN_RANGE = ("\u0600", "\u06ff")


class SearchRequest(BaseModel):
    """Pydantic schema for POST /search payloads (used by M16 in Phase 4)."""
    query: str = Field(min_length=1)
    k: int = Field(default=10, ge=1, le=100)
    method: str = "bm25"
    as_of: Optional[str] = None

    @field_validator("method")
    @classmethod
    def _check_method(cls, v: str) -> str:
        if v not in config.RETRIEVAL_METHODS:
            raise ValueError(
                f"روش بازیابی نامعتبر است: «{v}» "
                f"(مجاز: {', '.join(config.RETRIEVAL_METHODS)})"
            )
        return v

    @field_validator("as_of")
    @classmethod
    def _check_as_of(cls, v: Optional[str]) -> Optional[str]:
        return validate_jalali_date(v) if v is not None else v


@dataclass
class ValidationResult:
    ok: bool
    error_fa: str | None = None
    normalized_query: str = ""
    k: int = 10
    method: str = "bm25"
    as_of: str | None = None


def _is_persian_char(ch: str) -> bool:
    return _PERSIAN_RANGE[0] <= ch <= _PERSIAN_RANGE[1]


def validate_query(text: str) -> tuple[bool, str | None, str]:
    """Manual query rules; returns (ok, Persian error, normalized query)."""
    if not isinstance(text, str) or not text.strip():
        return False, "پرس‌وجو خالی است؛ لطفاً یک عبارت فارسی وارد کنید.", ""
    normalized = normalize(text)
    compact = normalized.replace(" ", "")
    if len(compact) < config.MIN_QUERY_CHARS:
        return False, "پرس‌وجو بسیار کوتاه است؛ حداقل ۳ نویسه معنادار لازم است.", normalized
    letters = [ch for ch in normalized if ch.isalpha()]
    persian = [ch for ch in letters if _is_persian_char(ch)]
    if not persian:
        return False, "پرس‌وجو باید به زبان فارسی باشد.", normalized
    if len(persian) / len(letters) < 0.5:
        return False, "پرس‌وجو باید عمدتاً فارسی باشد (حروف غیرفارسی غالب است).", normalized
    if _GIBBERISH_RUN_RE.search(normalized):
        return False, "پرس‌وجو نامفهوم است (تکرار غیرعادی نویسه‌ها).", normalized
    if len(compact) >= 10 and len(set(compact)) / len(compact) < 0.3:
        return False, "پرس‌وجو نامفهوم است (تنوع نویسه‌ها بسیار کم است).", normalized
    if not tokenize(text):
        return False, "پرس‌وجو فاقد واژه معنادار فارسی است.", normalized
    return True, None, normalized


def validate_as_of(as_of: str | None) -> tuple[bool, str | None]:
    if as_of is None:
        return True, None
    try:
        validate_jalali_date(as_of)
        return True, None
    except ValueError as exc:
        return False, str(exc)


def validate_search(query: str, k: int = 10, method: str = "bm25",
                    as_of: str | None = None) -> ValidationResult:
    """Combined manual validation; on failure ok=False with a Persian error."""
    ok, error, normalized = validate_query(query)
    if not ok:
        return ValidationResult(False, error, normalized, k, method, as_of)
    if not isinstance(k, int) or not 1 <= k <= 100:
        return ValidationResult(False, "پارامتر k باید عددی صحیح بین ۱ تا ۱۰۰ باشد.",
                                normalized, k, method, as_of)
    if method not in config.RETRIEVAL_METHODS:
        return ValidationResult(
            False,
            f"روش بازیابی نامعتبر است: «{method}» "
            f"(مجاز: {', '.join(config.RETRIEVAL_METHODS)})",
            normalized, k, method, as_of)
    ok, error = validate_as_of(as_of)
    if not ok:
        return ValidationResult(False, error, normalized, k, method, as_of)
    return ValidationResult(True, None, normalized, k, method, as_of)


def validate_request(payload: dict) -> tuple[SearchRequest | None, str | None]:
    """Pydantic-level validation for API payloads; Persian error on failure."""
    try:
        request = SearchRequest(**payload)
    except ValidationError as exc:
        first = exc.errors()[0]
        message = first.get("msg", "")
        if message.startswith("Value error, "):
            message = message[len("Value error, "):]
        return None, f"ورودی نامعتبر است: {message}"
    result = validate_search(request.query, request.k, request.method, request.as_of)
    if not result.ok:
        return None, result.error_fa
    return request, None


def check_similarity(results: list[tuple[str, float]], method: str,
                     thresholds: dict[str, float] | None = None
                     ) -> tuple[list[tuple[str, float]], str | None]:
    """Below-threshold matches are treated as no valid match (empty + Persian error)."""
    table = thresholds if thresholds is not None else config.SIMILARITY_THRESHOLDS
    threshold = table.get(method)
    if threshold is None:
        return results, None
    if not results or max(score for _, score in results) < threshold:
        return [], (
            "نتیجه‌ای با شباهت کافی یافت نشد؛ پرس‌وجو با هیچ بندی مطابقت معنادار ندارد."
        )
    return results, None


__all__ = [
    "SearchRequest", "ValidationResult", "validate_query", "validate_as_of",
    "validate_search", "validate_request", "check_similarity",
]
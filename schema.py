"""Pydantic models (single source of truth) + Jalali date helpers.

Models: Clause, Edge, Query, GoldEntry, Gold, Status.
All validation error messages are Persian (user-facing); identifiers are English.
"""
from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, RootModel, field_validator, model_validator

from config import CLAUSE_TYPES, RELATION_TYPES, SCOPE_TYPES, STATUS_STATES

# ---------------------------------------------------------------------------
# Jalali date helpers
# ---------------------------------------------------------------------------
_JALALI_RE = re.compile(r"^(\d{4})/(\d{2})/(\d{2})$")

# 33-year cycle approximation of the official Jalali leap-year rule.
_LEAP_REMAINDERS = frozenset({1, 5, 9, 13, 17, 22, 26, 30})


def is_jalali_leap_year(year: int) -> bool:
    """Leap check via the standard 33-year cycle (matches official 1300-1500 range)."""
    return year % 33 in _LEAP_REMAINDERS


def jalali_month_length(year: int, month: int) -> int:
    if 1 <= month <= 6:
        return 31
    if 7 <= month <= 11:
        return 30
    if month == 12:
        return 30 if is_jalali_leap_year(year) else 29
    raise ValueError(f"ماه جلالی نامعتبر است: {month}")


def validate_jalali_date(date_str: str) -> str:
    """Strictly validate 'YYYY/MM/DD'; return the input or raise ValueError (Persian)."""
    if not isinstance(date_str, str) or not _JALALI_RE.match(date_str):
        raise ValueError(f"قالب تاریخ جلالی نامعتبر است: «{date_str}» (باید YYYY/MM/DD باشد)")
    year, month, day = (int(g) for g in _JALALI_RE.match(date_str).groups())
    if not 1 <= month <= 12:
        raise ValueError(f"ماه جلالی نامعتبر است: {month} (باید بین ۱ تا ۱۲ باشد)")
    max_day = jalali_month_length(year, month)
    if not 1 <= day <= max_day:
        raise ValueError(f"روز جلالی نامعتبر است: {day} برای ماه {month} (حداکثر {max_day})")
    return date_str


def parse_jalali_tuple(date_str: str) -> tuple[int, int, int]:
    """Parse a validated Jalali date into a (year, month, day) tuple for comparison."""
    validate_jalali_date(date_str)
    m = _JALALI_RE.match(date_str)
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def compare_jalali(date_a: str, date_b: str) -> int:
    """Chronological comparison: -1 if a < b, 0 if equal, 1 if a > b."""
    ta, tb = parse_jalali_tuple(date_a), parse_jalali_tuple(date_b)
    return (ta > tb) - (ta < tb)


def jalali_le(date_a: str, date_b: str) -> bool:
    return parse_jalali_tuple(date_a) <= parse_jalali_tuple(date_b)


def jalali_lt(date_a: str, date_b: str) -> bool:
    return parse_jalali_tuple(date_a) < parse_jalali_tuple(date_b)


RelationType = Literal["repeal", "amend", "supplement", "exception", "supersede"]
ScopeType = Literal["full", "partial"]
ClauseType = Literal["بند", "تبصره", "ماده"]
StateType = Literal["valid", "repealed", "amended", "superseded", "unknown"]


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class Clause(BaseModel):
    clause_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    number: str = Field(min_length=1)
    date: str
    topic: str = Field(min_length=1)
    clause_type: ClauseType
    parent_clause_id: Optional[str] = None
    text: str = Field(min_length=1)

    @field_validator("date")
    @classmethod
    def _check_date(cls, v: str) -> str:
        return validate_jalali_date(v)


class Edge(BaseModel):
    source: str = Field(min_length=1)
    target: str = Field(min_length=1)
    relation_type: RelationType
    date: str
    effective_date: Optional[str] = None
    scope: ScopeType = "full"
    new_text: Optional[str] = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    low_confidence_flag: bool = False

    @field_validator("date")
    @classmethod
    def _check_date(cls, v: str) -> str:
        return validate_jalali_date(v)

    @field_validator("effective_date")
    @classmethod
    def _check_effective_date(cls, v: Optional[str]) -> Optional[str]:
        return validate_jalali_date(v) if v is not None else v

    @model_validator(mode="after")
    def _default_effective_date(self) -> "Edge":
        if self.effective_date is None:
            self.effective_date = self.date
        return self

    def key(self) -> tuple[str, str, str, str]:
        """Identity key for comparing reason edges across gold/predictions."""
        return (self.source, self.target, self.relation_type, self.effective_date or self.date)


class Query(BaseModel):
    query_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    as_of: Optional[str] = None
    relevant_clause_ids: list[str] = Field(default_factory=list)
    scenario_tag: Optional[str] = None

    @field_validator("as_of")
    @classmethod
    def _check_as_of(cls, v: Optional[str]) -> Optional[str]:
        return validate_jalali_date(v) if v is not None else v


class GoldEntry(BaseModel):
    state: StateType
    current_text: str
    reason_edges: list[Edge] = Field(default_factory=list)
    scenario_tag: Optional[str] = None
    version_chain: list[dict] = Field(default_factory=list)


class Gold(RootModel[dict[str, GoldEntry]]):
    """gold.json: mapping clause_id -> ground-truth label (never from inference code)."""

    def entry(self, clause_id: str) -> GoldEntry:
        return self.root[clause_id]

    def by_scenario(self, tag: str) -> dict[str, GoldEntry]:
        return {cid: e for cid, e in self.root.items() if e.scenario_tag == tag}


class Status(BaseModel):
    state: StateType
    reason_edges: list[Edge] = Field(default_factory=list)
    current_text: str = ""
    version_chain: list[dict] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    explanation_text: str = ""


__all__ = [
    "Clause", "Edge", "Query", "GoldEntry", "Gold", "Status",
    "RelationType", "ScopeType", "ClauseType", "StateType",
    "is_jalali_leap_year", "jalali_month_length", "validate_jalali_date",
    "parse_jalali_tuple", "compare_jalali", "jalali_le", "jalali_lt",
    "RELATION_TYPES", "SCOPE_TYPES", "CLAUSE_TYPES", "STATUS_STATES",
]
"""M4 (no-LLM): hand-written Persian regex reference extraction.

Finds explicit clause/document references («بند ۲ بخشنامه شماره ۱۴۰۱/۱۰۳
مورخ ۱۴۰۱/۰۴/۱۹»), classifies the relation with keyword rules and resolves
references to real clause/doc ids through a `ReferenceRegistry`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import config
from extract.preprocess import normalize, normalize_match, split_sentences
from schema import Clause, Edge

_DOC_KIND = r"(?:بخشنامه|دستورالعمل|آیین\s*نامه)"
_CLAUSE_REF_RE = re.compile(
    r"(بند|تبصره|ماده)\s+(\d+)\s+" + _DOC_KIND +
    r"\s+(?:شماره\s+)?(\d{4}/\d+)\s+مورخ\s+(\d{4}/\d{2}/\d{2})"
)
_DOC_REF_RE = re.compile(
    _DOC_KIND + r"\s+(?:شماره\s+)?(\d{4}/\d+)\s+مورخ\s+(\d{4}/\d{2}/\d{2})"
)
_TITLE_NUMBER_RE = re.compile(r"شماره\s+(\d{4}/\d+)")
_QUOTED_RE = re.compile(r"«([^»]+)»")

# Keyword rules, ordered by priority (exception/supersede sentences also
# contain repeal words such as «لغو» / «نسخ»).
_RELATION_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("exception", ("مستثنا", "استثنا")),
    ("supersede", ("جایگزین",)),
    ("supplement", ("الحاق", "متمم", "اضافه می")),
    ("amend", ("اصلاح", "تصحیح")),
    ("repeal", ("لغو", "نسخ", "ملغی", "منسوخ", "بلااثر")),
)


@dataclass(frozen=True)
class Reference:
    doc_number: str
    doc_date: str
    clause_type: str | None = None
    clause_number: str | None = None

    @property
    def level(self) -> str:
        return "clause" if self.clause_type else "document"


def as_clause(row) -> Clause:
    return row if isinstance(row, Clause) else Clause(**row)


class ReferenceRegistry:
    """Maps textual references (doc number / clause type+number) to real ids."""

    def __init__(self, clauses: list):
        self.doc_by_number: dict[str, str] = {}
        self.clause_by_ref: dict[tuple[str, str, str], str] = {}
        for row in clauses:
            clause = as_clause(row)
            m = _TITLE_NUMBER_RE.search(normalize(clause.title))
            if not m:
                continue
            doc_number = m.group(1)
            self.doc_by_number.setdefault(doc_number, clause.doc_id)
            key = (doc_number, clause.clause_type, clause.number)
            self.clause_by_ref.setdefault(key, clause.clause_id)

    def resolve(self, ref: Reference) -> str | None:
        if ref.level == "clause":
            return self.clause_by_ref.get(
                (ref.doc_number, ref.clause_type, ref.clause_number)
            )
        return self.doc_by_number.get(ref.doc_number)


def find_references(sentence: str) -> list[Reference]:
    """Clause-level refs first (their spans are masked), then doc-level refs."""
    text = normalize_match(sentence)
    refs: list[tuple[int, Reference]] = []
    masked = list(text)
    for m in _CLAUSE_REF_RE.finditer(text):
        refs.append((m.start(), Reference(
            doc_number=m.group(3), doc_date=m.group(4),
            clause_type=m.group(1), clause_number=m.group(2),
        )))
        for i in range(m.start(), m.end()):
            masked[i] = " "
    for m in _DOC_REF_RE.finditer("".join(masked)):
        refs.append((m.start(), Reference(doc_number=m.group(1), doc_date=m.group(2))))
    refs.sort(key=lambda pair: pair[0])
    return [ref for _, ref in refs]


def classify_relation_regex(sentence: str) -> str | None:
    text = normalize(sentence)
    for relation, keywords in _RELATION_KEYWORDS:
        if any(k in text for k in keywords):
            return relation
    return None


def _extract_new_text(raw_sentence: str) -> str | None:
    """Replacement text is taken verbatim from «...» (never re-normalized)."""
    m = _QUOTED_RE.search(raw_sentence)
    return m.group(1) if m else None


def extract_clause_edges(clause, registry: ReferenceRegistry | None,
                         mode: str = "regex_nb") -> list[Edge]:
    """Extract edges from one clause; mode in {regex, nb, regex_nb}."""
    clause = as_clause(clause)
    classifier = None
    if mode in ("nb", "regex_nb"):
        from extract.naive_bayes import get_relation_classifier
        classifier = get_relation_classifier()
    edges: list[Edge] = []
    seen: set[tuple] = set()
    for sentence in split_sentences(clause.text):
        refs = find_references(sentence)
        if not refs:
            continue
        if mode == "regex":
            relation = classify_relation_regex(sentence)
            confidence = config.REGEX_CONFIDENCE
        elif mode == "nb":
            relation, confidence = classifier.classify(sentence)
        else:  # regex_nb: keyword rules first, NB fills the gaps
            relation = classify_relation_regex(sentence)
            confidence = config.REGEX_CONFIDENCE
            if relation is None:
                relation, confidence = classifier.classify(sentence)
        if relation is None or relation == "none":
            continue
        new_text = _extract_new_text(sentence) if relation == "amend" else None
        scope = "partial" if relation in ("amend", "supplement") else "full"
        for ref in refs:
            target = registry.resolve(ref) if registry else None
            if target is None:
                target = f"missing:{ref.doc_number}"
            edge = Edge(
                source=clause.clause_id, target=target, relation_type=relation,
                date=clause.date, effective_date=clause.date, scope=scope,
                new_text=new_text, confidence=round(confidence, 4),
            )
            if edge.key() in seen:
                continue
            seen.add(edge.key())
            edges.append(edge)
    return edges


__all__ = [
    "Reference", "ReferenceRegistry", "find_references",
    "classify_relation_regex", "extract_clause_edges", "as_clause",
]
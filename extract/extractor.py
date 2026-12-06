"""M4: unified extraction entry point `extract(doc, mode) -> list[Edge]`.

Modes: regex | nb | regex_nb (default, no-LLM) | llm | hybrid.
Hybrid merges Regex+NB and LLM outputs and flags disagreements with
low_confidence_flag=True.
"""
from __future__ import annotations

import config
from extract.llm_extractor import extract_llm
from extract.regex_extractor import ReferenceRegistry, as_clause, extract_clause_edges
from schema import Edge

logger = config.get_logger(__name__)


def _doc_clauses(doc) -> list:
    rows = doc["clauses"] if isinstance(doc, dict) else doc
    return [as_clause(row) for row in rows]


def merge_hybrid(base_edges: list[Edge], llm_edges: list[Edge]) -> list[Edge]:
    """Merge by (source, target); relation disagreement -> low_confidence_flag."""
    llm_by_pair: dict[tuple[str, str], Edge] = {}
    for edge in llm_edges:
        llm_by_pair.setdefault((edge.source, edge.target), edge)
    merged: list[Edge] = []
    used: set[tuple[str, str]] = set()
    for edge in base_edges:
        pair = (edge.source, edge.target)
        used.add(pair)
        other = llm_by_pair.get(pair)
        if other is None:
            merged.append(edge)
        elif other.relation_type == edge.relation_type:
            merged.append(edge.model_copy(update={
                "confidence": max(edge.confidence, other.confidence),
            }))
        else:
            merged.append(edge.model_copy(update={
                "confidence": min(edge.confidence, other.confidence),
                "low_confidence_flag": True,
            }))
    for edge in llm_edges:
        if (edge.source, edge.target) not in used:
            merged.append(edge)
    return merged


def extract(doc, mode: str = "regex_nb", registry: ReferenceRegistry | None = None,
            model: str | None = None) -> list[Edge]:
    """Extract reference edges from one document (dict with "clauses" or list).

    `registry` resolves textual references to real clause/doc ids; without it
    unresolved targets are marked as "missing:<doc_number>".
    """
    if mode not in config.EXTRACTION_MODES:
        raise ValueError(
            f"حالت استخراج نامعتبر است: «{mode}» "
            f"(مجاز: {', '.join(config.EXTRACTION_MODES)})"
        )
    clauses = _doc_clauses(doc)
    if mode in ("regex", "nb", "regex_nb"):
        edges: list[Edge] = []
        for clause in clauses:
            edges.extend(extract_clause_edges(clause, registry, mode=mode))
        return edges
    model = model or config.OLLAMA_MODELS[0]
    llm_edges, status = extract_llm(clauses, registry=registry, model=model)
    if mode == "llm":
        return llm_edges
    base: list[Edge] = []
    for clause in clauses:
        base.extend(extract_clause_edges(clause, registry, mode="regex_nb"))
    if status["offline"] and not llm_edges:
        logger.warning("حالت ترکیبی به Regex+NB بازگشت (Ollama آفلاین، کش خالی).")
        return base
    return merge_hybrid(base, llm_edges)


def extract_edges(clauses: list, mode: str = "regex_nb",
                  model: str | None = None) -> list[Edge]:
    """Dataset-level convenience: build a registry over all clauses, then
    extract per document (used by tests and the E1 experiment)."""
    clauses = [as_clause(c) for c in clauses]
    registry = ReferenceRegistry(clauses)
    docs: dict[str, list] = {}
    for clause in clauses:
        docs.setdefault(clause.doc_id, []).append(clause)
    edges: list[Edge] = []
    for doc_clauses in docs.values():
        edges.extend(extract(doc_clauses, mode=mode, registry=registry, model=model))
    return edges


__all__ = ["extract", "extract_edges", "merge_hybrid"]
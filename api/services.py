"""M16 service layer: thin orchestration over core modules (M4-M10).

No algorithmic logic lives here: every computation is delegated to the
hand-written core (retrieval, graph, inference, extraction, validation).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import config
from extract.extractor import extract
from extract.llm_extractor import extract_llm
from extract.regex_extractor import ReferenceRegistry, as_clause
from graph.expander import Expander
from graph.ref_graph import Graph
from inference.engine import infer
from inference.explainer import explain
from retrieval.index import RetrievalIndex
from retrieval.validator import check_similarity, validate_search
from schema import Clause, validate_jalali_date


class ApiError(Exception):
    """User-facing error with a Persian message and an HTTP status code."""

    def __init__(self, status_code: int, message_fa: str):
        super().__init__(message_fa)
        self.status_code = status_code
        self.message_fa = message_fa


class AppState:
    """Per-application graph + retrieval index (incrementally mutable)."""

    def __init__(self, dataset: str = "small"):
        if dataset not in config.DATASET_DIRS:
            raise ApiError(400, f"مجموعه‌داده نامعتبر است: «{dataset}»")
        self.dataset = dataset
        self.graph = Graph.from_dataset(dataset)
        self.index = RetrievalIndex(list(self.graph.clauses.values()))
        self._new_doc_counter = 0

    def next_doc_id(self) -> str:
        while True:
            self._new_doc_counter += 1
            doc_id = f"doc_new_{self._new_doc_counter:05d}"
            if doc_id not in self.graph.doc_clauses:
                return doc_id


# ---------------------------------------------------------------------------
# Subgraph helpers (composition of M5/M7 only)
# ---------------------------------------------------------------------------
def validity_closure(graph: Graph, seeds, as_of: str) -> set[str]:
    """Full reverse closure (M7 safety phase) + tabsera parent ancestors (S6),
    iterated to a fixed point so every ancestor's own status is computable."""
    ids = {s for s in seeds if s in graph.clauses}
    if not ids:
        return set()
    expander = Expander(graph)
    while True:
        closed, _ = expander.expand(ids, "none", as_of=as_of)
        parents = {
            graph.clauses[cid].parent_clause_id for cid in closed
            if graph.clauses[cid].parent_clause_id
        }
        new = (parents & set(graph.clauses)) - closed
        if not new:
            return closed
        ids = closed | new


def induced_subgraph(graph: Graph, ids: set[str]) -> Graph:
    """Original edges kept when source and target (clause or whole circular)
    are inside `ids`; M5 re-expands full-circular repeals (S2)."""
    doc_ids = {graph.clauses[cid].doc_id for cid in ids if cid in graph.clauses}
    edges = [
        e for e in graph.edges
        if e.source in ids and (e.target in ids or e.target in doc_ids)
    ]
    sub = Graph()
    sub.add_document([graph.clauses[cid] for cid in ids if cid in graph.clauses],
                     edges)
    return sub


def _card(state, graph: Graph, clause: Clause, score: float | None = None) -> dict:
    payload = clause.model_dump(mode="json")
    payload.update(explain(state, graph, clause.clause_id))
    if score is not None:
        payload["score"] = score
    return payload


def _llm_augment(graph: Graph, sub: Graph, ids: set[str]) -> tuple[Graph, dict]:
    """LLM mode: add cached/fresh extracted edges to the inference subgraph.
    Offline -> graceful fallback (no extra edges, Persian status message)."""
    registry = ReferenceRegistry(list(graph.clauses.values()))
    clauses = [sub.clauses[cid] for cid in sorted(ids) if cid in sub.clauses]
    llm_edges, status = extract_llm(clauses, registry=registry)
    known = {e.key() for e in sub.edges}
    doc_ids = {c.doc_id for c in sub.clauses.values()}
    extra = [
        e for e in llm_edges
        if e.key() not in known and e.source in sub.clauses
        and (e.target in sub.clauses or e.target in doc_ids)
    ]
    if extra:
        rebuilt = Graph()
        rebuilt.add_document(list(sub.clauses.values()), list(sub.edges) + extra)
        sub = rebuilt
    return sub, status


def _search_cards(state: AppState, hits: list[tuple[str, float]], as_of: str,
                  expansion: str, inference: str, mode: str) -> dict:
    seeds = [cid for cid, _ in hits]
    _, metrics = Expander(state.graph).expand(seeds, expansion, as_of=as_of)
    ids = validity_closure(state.graph, seeds, as_of)
    sub = induced_subgraph(state.graph, ids)
    llm_status = None
    if mode == "llm":
        sub, llm_status = _llm_augment(state.graph, sub, ids)
    statuses = infer(sub, inference, as_of=as_of)
    results = [
        _card(statuses[cid], state.graph, state.graph.clauses[cid], score)
        for cid, score in hits if cid in statuses
    ]
    return {"results": results, "expansion": metrics, "llm_status": llm_status}


# ---------------------------------------------------------------------------
# Endpoint services
# ---------------------------------------------------------------------------
def run_search(state: AppState, query: str, k: int, method: str, mode: str,
               as_of: str | None, expansion: str, inference: str) -> dict:
    validation = validate_search(query, k, method, as_of)
    if not validation.ok:
        return {"results": [], "error_fa": validation.error_fa,
                "expansion": None, "llm_status": None}
    if mode not in ("no_llm", "llm"):
        return {"results": [], "error_fa": f"حالت نامعتبر است: «{mode}» (مجاز: no_llm، llm)",
                "expansion": None, "llm_status": None}
    effective_as_of = as_of or config.DEFAULT_AS_OF
    hits = state.index.search(query, k, method)
    hits, threshold_error = check_similarity(hits, method)
    if threshold_error:
        return {"results": [], "error_fa": threshold_error,
                "expansion": None, "llm_status": None}
    payload = _search_cards(state, hits, effective_as_of, expansion, inference, mode)
    payload.update({"error_fa": None, "as_of": effective_as_of, "mode": mode})
    return payload


def clause_detail(state: AppState, clause_id: str, as_of: str | None) -> dict:
    if clause_id not in state.graph.clauses:
        raise ApiError(404, f"بندی با شناسه «{clause_id}» یافت نشد.")
    effective_as_of = as_of or config.DEFAULT_AS_OF
    ids = validity_closure(state.graph, [clause_id], effective_as_of)
    sub = induced_subgraph(state.graph, ids)
    statuses = infer(sub, "forward", as_of=effective_as_of)
    card = _card(statuses[clause_id], state.graph, state.graph.clauses[clause_id])
    card["as_of"] = effective_as_of
    card["error_fa"] = None
    return card


def subgraph_view(state: AppState, ids: list[str], as_of: str | None) -> dict:
    known = [cid for cid in dict.fromkeys(ids) if cid in state.graph.clauses]
    effective_as_of = as_of or config.DEFAULT_AS_OF
    closure = validity_closure(state.graph, known, effective_as_of)
    statuses = infer(induced_subgraph(state.graph, closure), "forward",
                     as_of=effective_as_of)
    nodes = []
    for cid in known:
        clause = state.graph.clauses[cid]
        state_name = statuses[cid].state if cid in statuses else "unknown"
        nodes.append({
            "id": cid, "doc_id": clause.doc_id, "title": clause.title,
            "number": clause.number, "clause_type": clause.clause_type,
            "date": clause.date, "topic": clause.topic,
            "state": state_name, "state_label_fa": config.STATUS_LABELS_FA[state_name],
        })
    inside = set(known)
    edges, seen = [], set()
    for e in state.graph.expanded_edges:
        if e.source in inside and e.target in inside:
            key = (e.source, e.target, e.relation_type, e.effective_date)
            if key in seen:
                continue
            seen.add(key)
            edges.append({
                "source": e.source, "target": e.target,
                "relation_type": e.relation_type,
                "relation_label_fa": config.RELATION_LABELS_FA[e.relation_type],
                "date": e.date, "effective_date": e.effective_date,
                "scope": e.scope, "new_text": e.new_text,
                "confidence": e.confidence,
            })
    return {"nodes": nodes, "edges": edges, "as_of": effective_as_of, "error_fa": None}


def run_compare(state: AppState, query: str, k: int, method: str,
                as_of: str | None) -> dict:
    validation = validate_search(query, k, method, as_of)
    if not validation.ok:
        return {"error_fa": validation.error_fa, "baseline": None, "full": None}
    effective_as_of = as_of or config.DEFAULT_AS_OF
    empty = {"results": [], "error_fa": None}
    baseline_hits = state.index.search(query, k, "bm25")
    baseline_hits, baseline_error = check_similarity(baseline_hits, "bm25")
    full_hits = state.index.search(query, k, method)
    full_hits, full_error = check_similarity(full_hits, method)
    baseline = dict(empty)
    full = dict(empty)
    if baseline_error:
        baseline["error_fa"] = baseline_error
    else:
        baseline.update(_search_cards(state, baseline_hits, effective_as_of,
                                      "bfs", "greedy", "no_llm"))
    if full_error:
        full["error_fa"] = full_error
    else:
        full.update(_search_cards(state, full_hits, effective_as_of,
                                  "bfs", "forward", "no_llm"))
    baseline.update({"label_fa": "پایه: BM25 + حریصانه (جدیدترین تاریخ)",
                     "method": "bm25", "inference": "greedy"})
    full.update({"label_fa": "سامانه کامل (زنجیره پیشرو)",
                 "method": method, "inference": "forward"})
    return {"error_fa": None, "as_of": effective_as_of,
            "baseline": baseline, "full": full}


def add_circular(state: AppState, payload: dict) -> dict:
    title = (payload.get("title") or "").strip()
    date = (payload.get("date") or "").strip()
    rows = payload.get("clauses") or []
    mode = payload.get("mode") or "regex_nb"
    if not title:
        raise ApiError(400, "عنوان بخشنامه الزامی است.")
    try:
        validate_jalali_date(date)
    except ValueError as exc:
        raise ApiError(400, str(exc))
    if not rows:
        raise ApiError(400, "بخشنامه باید حداقل یک بند داشته باشد.")
    if mode not in config.EXTRACTION_MODES:
        raise ApiError(400, f"حالت استخراج نامعتبر است: «{mode}»")
    doc_id = (payload.get("doc_id") or "").strip() or state.next_doc_id()
    if doc_id in state.graph.doc_clauses:
        raise ApiError(400, f"شناسه بخشنامه «{doc_id}» قبلاً ثبت شده است.")
    topic = (payload.get("topic") or "").strip() or "عمومی"
    clauses: list[Clause] = []
    for i, row in enumerate(rows, start=1):
        text = (row.get("text") or "").strip()
        if not text:
            raise ApiError(400, f"متن بند {i} خالی است.")
        clause_type = row.get("clause_type") or "بند"
        if clause_type not in config.CLAUSE_TYPES:
            raise ApiError(400, f"نوع بند نامعتبر است: «{clause_type}»")
        clauses.append(Clause(
            clause_id=f"{doc_id}_c{i:02d}", doc_id=doc_id, title=title,
            number=str(row.get("number") or i), date=date, topic=topic,
            clause_type=clause_type, text=text,
        ))
    by_number = {}
    for clause in clauses:
        by_number.setdefault(clause.number, clause.clause_id)
    for i, row in enumerate(rows):
        parent_number = row.get("parent_number")
        if parent_number is not None and str(parent_number) in by_number:
            clauses[i].parent_clause_id = by_number[str(parent_number)]
    registry = ReferenceRegistry(list(state.graph.clauses.values()) + clauses)
    edges = extract({"clauses": clauses}, mode=mode, registry=registry)
    state.graph.add_document(clauses, edges)
    state.index.add_clauses(clauses)
    return {
        "doc_id": doc_id,
        "added_clause_ids": [c.clause_id for c in clauses],
        "added_edges": [e.model_dump(mode="json") for e in edges],
        "message_fa": "بخشنامه جدید افزوده شد؛ گراف ارجاعات و شاخص بازیابی "
                       "بدون بازآموزی به‌روزرسانی شدند.",
        "error_fa": None,
    }


def eval_results() -> dict:
    directory = Path(config.EVAL_RESULTS_DIR)
    tables, charts = [], []
    error_analysis = None
    if directory.is_dir():
        for path in sorted(directory.glob("*.csv")):
            with open(path, encoding="utf-8-sig", newline="") as fh:
                rows = list(csv.reader(fh))
            tables.append({
                "name": path.stem,
                "columns": rows[0] if rows else [],
                "rows": rows[1:] if len(rows) > 1 else [],
            })
        for path in sorted(directory.glob("*.png")):
            charts.append({
                "name": path.stem,
                "url": f"/eval/files/{path.name}",
                "size_bytes": path.stat().st_size,
            })
        analysis_path = directory / "error_analysis.json"
        if analysis_path.is_file():
            with open(analysis_path, encoding="utf-8") as fh:
                error_analysis = json.load(fh)
    message = None
    if not tables and not charts:
        message = "هنوز نتیجه آزمایشی ثبت نشده است؛ ابتدا eval/run_experiments.py را اجرا کنید."
    return {"tables": tables, "charts": charts,
            "error_analysis": error_analysis, "message_fa": message}


__all__ = [
    "ApiError", "AppState", "validity_closure", "induced_subgraph",
    "run_search", "clause_detail", "subgraph_view", "run_compare",
    "add_circular", "eval_results",
]
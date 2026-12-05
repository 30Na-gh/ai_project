"""Explanation & reasoning path (M9) — Persian sentences + structured JSON for UI.

`explain(status, graph)` works from a Status alone; passing the optional
`clause_id` enables context-aware phrasing (tabsera cascade, doc-level repeal).
"""
from __future__ import annotations

import config
from schema import Edge, Status

_FA_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")


def fa_digits(text: str) -> str:
    return str(text).translate(_FA_DIGITS)


def _clause_ref(graph, clause_id: str, date: str | None = None) -> str:
    clause = graph.clauses.get(clause_id)
    if clause is None:
        return f"بند {fa_digits(clause_id)}"
    ref = f"{clause.clause_type} {fa_digits(clause.number)} بخشنامه‌ی {clause.doc_id}"
    shown_date = date or clause.date
    return f"{ref} مورخ {fa_digits(shown_date)}"


def _target_ref(graph, target: str) -> str:
    if target in graph.clauses:
        return _clause_ref(graph, target)
    if target in graph.doc_clauses:
        return f"کل بخشنامه‌ی {target}"
    return f"هدف ناموجود {target}"


def _repeal_reasons(status: Status) -> list[Edge]:
    return [e for e in status.reason_edges if e.relation_type == "repeal"]


def _is_mutual_same_date(status: Status) -> bool:
    repeals = _repeal_reasons(status)
    for i, e1 in enumerate(repeals):
        for e2 in repeals[i + 1:]:
            if (e1.source == e2.target and e2.source == e1.target
                    and e1.effective_date == e2.effective_date):
                return True
    return False


def _build_sentence(status: Status, graph, clause_id: str | None) -> str:
    state = status.state
    reasons = status.reason_edges
    clause = graph.clauses.get(clause_id) if clause_id else None

    if state == "valid":
        if any(e.relation_type == "exception" for e in reasons):
            return ("این بند با وجود لغو بند والد، به‌موجب ارجاع استثنا از شمول لغو "
                    "خارج شده و همچنان معتبر است.")
        return ("این بند معتبر است؛ هیچ ارجاع فعالِ لغو، اصلاح یا جایگزینی "
                "بر آن اثر ندارد.")

    if state == "repealed":
        repeals = _repeal_reasons(status)
        parts: list[str] = []
        cascade = (clause is not None and clause.parent_clause_id is not None
                   and reasons and all(e.target != clause_id for e in reasons))
        if cascade:
            parent_ref = _clause_ref(graph, clause.parent_clause_id)
            parts.append(f"به تبع لغو بند والد ({parent_ref})، این تبصره نیز منسوخ شده است.")
        doc_level = [e for e in repeals
                     if e.target in graph.doc_clauses and e.target not in graph.clauses]
        if doc_level:
            e = doc_level[0]
            parts.append(f"کل بخشنامه‌ی {e.target} توسط {_clause_ref(graph, e.source, e.effective_date)} "
                         f"لغو شده و این بند نیز منسوخ است.")
        elif repeals:
            e = repeals[0]
            parts.append(f"لغو شده توسط {_clause_ref(graph, e.source, e.effective_date)}.")
        if any(e.relation_type == "amend" for e in reasons):
            parts.append("این بند پیش‌تر اصلاح شده بود، اما لغو مؤخر بر اصلاح‌های مقدم غلبه کرد.")
        return " ".join(parts) if parts else "این بند منسوخ شده است."

    if state == "amended":
        amends = [e for e in reasons if e.relation_type == "amend"]
        refs = "، ".join(_clause_ref(graph, e.source, e.effective_date) for e in amends[:2])
        last_date = fa_digits(status.version_chain[-1]["date"]) if status.version_chain else ""
        sentence = f"اصلاح شده توسط {refs}." if refs else "این بند اصلاح شده است."
        if last_date:
            sentence += f" متن جاری، آخرین اصلاح مورخ {last_date} است."
        return sentence

    if state == "superseded":
        supers = [e for e in reasons if e.relation_type == "supersede"]
        if supers:
            e = supers[0]
            return (f"به‌طور کامل توسط {_clause_ref(graph, e.source, e.effective_date)} "
                    f"جایگزین شده است.")
        return "این بند به‌طور کامل جایگزین شده است."

    # unknown
    if _is_mutual_same_date(status):
        repeals = _repeal_reasons(status)
        date = fa_digits(repeals[0].effective_date) if repeals else ""
        return (f"تعارض لغو متقابل در تاریخ یکسان {date}؛ این بند و بند مقابل "
                f"یکدیگر را در همان تاریخ لغو کرده‌اند و وضعیت هر دو نامشخص است.")
    involved = sorted({e.source for e in reasons} | {e.target for e in reasons})
    ids = "، ".join(fa_digits(cid) for cid in involved[:5])
    return (f"ارجاع حلقوی یا تعارض در زنجیره ارجاعات ({ids}) تشخیص داده شد؛ "
            f"وضعیت این بند نامشخص است.")


def explain(status: Status, graph, clause_id: str | None = None) -> dict:
    """Structured JSON explanation: Persian sentence, citations, version chain."""
    sentence = _build_sentence(status, graph, clause_id)
    citations = []
    for e in status.reason_edges:
        citations.append({
            "source": e.source,
            "target": e.target,
            "relation_type": e.relation_type,
            "relation_label_fa": config.RELATION_LABELS_FA[e.relation_type],
            "effective_date": e.effective_date,
            "source_ref_fa": _clause_ref(graph, e.source, e.effective_date),
            "target_ref_fa": _target_ref(graph, e.target),
            "low_confidence_flag": e.low_confidence_flag,
        })
    return {
        "clause_id": clause_id,
        "state": status.state,
        "state_label_fa": config.STATUS_LABELS_FA[status.state],
        "explanation_text": sentence,
        "current_text": status.current_text,
        "version_chain": status.version_chain,
        "confidence": status.confidence,
        "reason_edges": [e.model_dump(mode="json") for e in status.reason_edges],
        "citations": citations,
    }
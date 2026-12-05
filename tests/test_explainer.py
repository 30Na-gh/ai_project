"""Unit tests for M9 (inference/explainer.py): Persian sentences + structured JSON."""
from __future__ import annotations

import json

import pytest

import config
from graph.ref_graph import Graph
from inference.engine import infer
from inference.explainer import explain, fa_digits
from tests.data_utils import has_persian, make_clause, make_edge


@pytest.fixture(scope="module")
def rich_graph() -> Graph:
    g = Graph()
    g.add_document([
        make_clause("a", "docA"),
        make_clause("t", "docA", parent="a", ctype="تبصره", number="1"),
        make_clause("t2", "docA", parent="a", ctype="تبصره", number="2"),
        make_clause("b", "docB", "1401/01/01"),
        make_clause("b2", "docB", "1401/01/01", number="2"),
        make_clause("d", "docD", "1400/02/02"),
        make_clause("c", "docC", "1401/06/01"),
        make_clause("e", "docE", "1400/03/03"),
        make_clause("f", "docF", "1401/02/02"),
        make_clause("g1", "docG", "1401/03/03"),
        make_clause("g2", "docG", "1401/03/03", number="2"),
        make_clause("h1", "docH", "1400/05/05"),
        make_clause("h2", "docH", "1401/04/04", number="2"),
        make_clause("h3", "docH", "1402/02/02", number="3"),
        make_clause("i1", "docI", "1400/04/04"),
        make_clause("i2", "docI", "1400/04/04", number="2"),
        make_clause("j1", "docJ", "1401/07/07"),
        make_clause("k", "docK", "1400/06/06"),
        make_clause("m", "docM", "1401/08/08"),
    ], [
        make_edge("b", "a", "repeal", "1401/01/01"),
        make_edge("b2", "t2", "exception", "1401/01/01"),
        make_edge("c", "d", "amend", "1401/06/01", scope="partial",
                  new_text="متن اصلاح‌شده نهایی."),
        make_edge("f", "e", "supersede", "1401/02/02"),
        make_edge("g1", "g2", "repeal", "1401/03/03"),
        make_edge("g2", "g1", "repeal", "1401/03/03"),
        make_edge("h1", "h2", "repeal", "1400/05/05"),
        make_edge("h2", "h3", "repeal", "1401/04/04"),
        make_edge("h3", "h1", "repeal", "1402/02/02"),
        make_edge("j1", "docI", "repeal", "1401/07/07"),
        make_edge("m", "k", "supplement", "1401/08/08", scope="partial"),
    ])
    return g


@pytest.fixture(scope="module")
def statuses(rich_graph):
    return infer(rich_graph, "forward")


def _explain(rich_graph, statuses, cid):
    return explain(statuses[cid], rich_graph, clause_id=cid)


def test_valid_plain_persian(rich_graph, statuses):
    out = _explain(rich_graph, statuses, "k")
    assert out["state"] == "valid"
    assert out["state_label_fa"] == config.STATUS_LABELS_FA["valid"]
    assert has_persian(out["explanation_text"])
    assert "معتبر" in out["explanation_text"]
    assert out["reason_edges"] == []


def test_repealed_direct_citation(rich_graph, statuses):
    out = _explain(rich_graph, statuses, "a")
    assert "لغو شده توسط" in out["explanation_text"]
    assert "۱۴۰۱/۰۱/۰۱" in out["explanation_text"]
    assert out["citations"][0]["relation_label_fa"] == "لغو"


def test_repealed_doc_level(rich_graph, statuses):
    out = _explain(rich_graph, statuses, "i1")
    assert out["state"] == "repealed"
    assert "کل بخشنامه" in out["explanation_text"]
    assert out["citations"][0]["target"] == "docI"


def test_repealed_cascade_mentions_parent(rich_graph, statuses):
    out = _explain(rich_graph, statuses, "t")
    assert out["state"] == "repealed"
    assert "والد" in out["explanation_text"]
    assert "تبصره" in out["explanation_text"]


def test_valid_exception_exemption(rich_graph, statuses):
    out = _explain(rich_graph, statuses, "t2")
    assert out["state"] == "valid"
    assert "استثنا" in out["explanation_text"]
    assert len(out["citations"]) == 2


def test_amended_with_version_chain(rich_graph, statuses):
    out = _explain(rich_graph, statuses, "d")
    assert out["state"] == "amended"
    assert "اصلاح" in out["explanation_text"]
    assert out["current_text"] == "متن اصلاح‌شده نهایی."
    assert len(out["version_chain"]) == 2
    assert out["version_chain"][-1]["text"] == "متن اصلاح‌شده نهایی."


def test_superseded_sentence(rich_graph, statuses):
    out = _explain(rich_graph, statuses, "e")
    assert out["state"] == "superseded"
    assert "جایگزین" in out["explanation_text"]


def test_unknown_same_date_conflict(rich_graph, statuses):
    out = _explain(rich_graph, statuses, "g1")
    assert out["state"] == "unknown"
    assert "تعارض" in out["explanation_text"]
    assert "نامشخص" in out["explanation_text"]


def test_unknown_cycle(rich_graph, statuses):
    out = _explain(rich_graph, statuses, "h1")
    assert out["state"] == "unknown"
    assert "حلقوی" in out["explanation_text"]


def test_explain_json_serializable(rich_graph, statuses):
    for cid in statuses:
        out = explain(statuses[cid], rich_graph, clause_id=cid)
        dumped = json.dumps(out, ensure_ascii=False)
        assert isinstance(dumped, str)
        restored = json.loads(dumped)
        assert restored["state"] == out["state"]


def test_explain_required_keys(rich_graph, statuses):
    out = _explain(rich_graph, statuses, "a")
    for key in ("clause_id", "state", "state_label_fa", "explanation_text",
                "current_text", "version_chain", "confidence",
                "reason_edges", "citations"):
        assert key in out


def test_explain_without_clause_id(rich_graph, statuses):
    out = explain(statuses["a"], rich_graph)
    assert out["clause_id"] is None
    assert has_persian(out["explanation_text"])
    assert "لغو" in out["explanation_text"]


def test_explain_matches_engine_explanation(rich_graph, statuses):
    for cid in ("a", "t", "t2", "d", "g1", "h1", "k"):
        out = explain(statuses[cid], rich_graph, clause_id=cid)
        assert out["explanation_text"] == statuses[cid].explanation_text


def test_fa_digits():
    assert fa_digits("1402/08/12") == "۱۴۰۲/۰۸/۱۲"
    assert fa_digits("بند 3") == "بند ۳"
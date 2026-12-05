"""Unit tests for M8 engine behaviors beyond the gold scenarios:
revival toggle, supersede, multi-level cascade, greedy baseline, ProofTree.
"""
from __future__ import annotations

import pytest

from graph.ref_graph import Graph
from inference.engine import ProofTree, backward_chain, greedy, infer
from tests.data_utils import make_clause, make_edge

METHODS = ["forward", "backward"]


def _repeal_chain(n: int) -> Graph:
    """c0 <- c1 <- c2 <- ... (each later clause repeals the previous one)."""
    g = Graph()
    dates = [f"140{i}/01/01" for i in range(n)]
    g.add_document([make_clause(f"c{i}", f"doc{i}", dates[i]) for i in range(n)],
                   [make_edge(f"c{i}", f"c{i-1}", "repeal", dates[i])
                    for i in range(1, n)])
    return g


@pytest.mark.parametrize("method", METHODS)
def test_no_revival_default(method):
    g = _repeal_chain(3)
    st = infer(g, method)
    assert st["c0"].state == "repealed"
    assert st["c1"].state == "repealed"
    assert st["c2"].state == "valid"


@pytest.mark.parametrize("method", METHODS)
def test_revival_enabled_three_chain(method):
    g = _repeal_chain(3)
    st = infer(g, method, allow_revival=True)
    assert st["c0"].state == "valid"  # repealer c1 itself repealed -> revival
    assert st["c1"].state == "repealed"
    assert st["c2"].state == "valid"


@pytest.mark.parametrize("method", METHODS)
def test_revival_fixed_point_four_chain(method):
    g = _repeal_chain(4)
    st = infer(g, method, allow_revival=True)
    # c3 valid -> c2 repealed -> c1 revived -> c0 stays repealed
    assert st["c0"].state == "repealed"
    assert st["c1"].state == "valid"
    assert st["c2"].state == "repealed"
    assert st["c3"].state == "valid"


def test_revival_forward_backward_agree_long_chain():
    g = _repeal_chain(8)
    fwd = infer(g, "forward", allow_revival=True)
    bwd = infer(g, "backward", allow_revival=True)
    for cid in fwd:
        assert fwd[cid].state == bwd[cid].state, cid


@pytest.mark.parametrize("method", METHODS)
def test_supersede_state_and_text(method):
    g = Graph()
    g.add_document([make_clause("a", "docA", text="متن اصلی بند قدیمی."),
                    make_clause("b", "docB", "1401/01/01")],
                   [make_edge("b", "a", "supersede", "1401/01/01")])
    st = infer(g, method)["a"]
    assert st.state == "superseded"
    assert st.current_text == "متن اصلی بند قدیمی."
    assert len(st.reason_edges) == 1


@pytest.mark.parametrize("method", METHODS)
def test_amend_after_repeal_does_not_revive(method):
    g = Graph()
    g.add_document([make_clause("a", "docA"),
                    make_clause("b", "docB", "1401/01/01"),
                    make_clause("c", "docC", "1402/01/01")],
                   [make_edge("b", "a", "repeal", "1401/01/01"),
                    make_edge("c", "a", "amend", "1402/01/01",
                              scope="partial", new_text="متن اصلاحی جدید.")])
    st = infer(g, method)["a"]
    assert st.state == "repealed"


@pytest.mark.parametrize("method", METHODS)
def test_supplement_neutrality(method):
    g = Graph()
    g.add_document([make_clause("a", "docA"), make_clause("b", "docB", "1401/01/01")],
                   [make_edge("b", "a", "supplement", "1401/01/01", scope="partial")])
    st = infer(g, method)["a"]
    assert st.state == "valid"
    assert st.reason_edges == []


@pytest.mark.parametrize("method", METHODS)
def test_exception_alone_keeps_valid_without_reasons(method):
    g = Graph()
    g.add_document([make_clause("a", "docA"), make_clause("b", "docB", "1401/01/01")],
                   [make_edge("b", "a", "exception", "1401/01/01")])
    st = infer(g, method)["a"]
    assert st.state == "valid"
    assert st.reason_edges == []


def _tabsera_graph(exempt: bool) -> Graph:
    g = Graph()
    clauses = [make_clause("p", "docA"),
               make_clause("t", "docA", parent="p", ctype="تبصره"),
               make_clause("b", "docB", "1401/01/01")]
    edges = [make_edge("b", "p", "repeal", "1401/01/01")]
    if exempt:
        clauses.append(make_clause("b2", "docB", "1401/01/01", number="2"))
        edges.append(make_edge("b2", "t", "exception", "1401/01/01"))
    g.add_document(clauses, edges)
    return g


@pytest.mark.parametrize("method", METHODS)
def test_tabsera_cascade(method):
    st = infer(_tabsera_graph(exempt=False), method)
    assert st["p"].state == "repealed"
    assert st["t"].state == "repealed"
    assert [e.key() for e in st["t"].reason_edges] == \
           [e.key() for e in st["p"].reason_edges]


@pytest.mark.parametrize("method", METHODS)
def test_tabsera_exception_exemption(method):
    st = infer(_tabsera_graph(exempt=True), method)
    assert st["t"].state == "valid"
    assert len(st["t"].reason_edges) == 2
    assert st["t"].reason_edges[0].relation_type == "repeal"
    assert st["t"].reason_edges[1].relation_type == "exception"


@pytest.mark.parametrize("method", METHODS)
def test_multi_level_cascade(method):
    g = Graph()
    g.add_document([make_clause("gp", "docA"),
                    make_clause("p", "docA", parent="gp", ctype="تبصره"),
                    make_clause("t", "docA", parent="p", ctype="تبصره", number="2"),
                    make_clause("b", "docB", "1401/01/01")],
                   [make_edge("b", "gp", "repeal", "1401/01/01")])
    st = infer(g, method)
    assert st["gp"].state == st["p"].state == st["t"].state == "repealed"


@pytest.mark.parametrize("method", METHODS)
def test_dangling_edge_ignored(method):
    g = Graph()
    g.add_document([make_clause("b", "docB")],
                   [make_edge("b", "doc_missing", "repeal", "1400/01/01")])
    st = infer(g, method)
    assert st["b"].state == "valid"


def test_greedy_newest_wins():
    g = Graph()
    g.add_document([make_clause("a", "docA"),
                    make_clause("b", "docB", "1401/01/01"),
                    make_clause("c", "docC", "1402/01/01")],
                   [make_edge("b", "a", "amend", "1401/01/01",
                              scope="partial", new_text="متن اصلاحی."),
                    make_edge("c", "a", "repeal", "1402/01/01")])
    st = greedy(g)["a"]
    assert st.state == "repealed"


def test_greedy_is_naive_on_cycles_and_cascade():
    g = Graph()
    g.add_document([make_clause("a", "docA"), make_clause("b", "docB"),
                    make_clause("t", "docA", parent="a", ctype="تبصره")],
                   [make_edge("a", "b", "repeal", "1400/01/01"),
                    make_edge("b", "a", "repeal", "1400/01/01")])
    st = greedy(g)
    # baseline has no conflict/cascade logic: differs from the full engine
    assert st["a"].state == "repealed"
    assert st["t"].state == "valid"
    full = infer(g, "forward")
    assert full["a"].state == "unknown"
    assert full["t"].state == "valid"  # parent unknown, not repealed -> no cascade


def test_backward_proof_tree_structure():
    g = _repeal_chain(3)
    statuses, proofs = backward_chain(g)
    assert set(proofs) == set(statuses)
    assert isinstance(proofs["c0"], ProofTree)
    assert proofs["c0"].clause_id == "c0"
    assert proofs["c0"].rule == "repeal"
    assert proofs["c0"].children  # dependency on c1's proof
    assert proofs["c2"].rule == "default_valid"


def test_backward_proof_tree_cycle_and_cascade():
    g = Graph()
    g.add_document([make_clause("a", "docA"), make_clause("b", "docB"),
                    make_clause("p", "docC"),
                    make_clause("t", "docC", parent="p", ctype="تبصره"),
                    make_clause("r", "docD", "1401/01/01")],
                   [make_edge("a", "b", "repeal", "1400/01/01"),
                    make_edge("b", "a", "repeal", "1400/01/01"),
                    make_edge("r", "p", "repeal", "1401/01/01")])
    _, proofs = backward_chain(g)
    assert proofs["a"].rule == "cycle"
    assert proofs["b"].rule == "cycle"
    assert proofs["t"].rule == "cascade"
    assert proofs["t"].state == "repealed"


def test_backward_proof_tree_exception():
    _, proofs = backward_chain(_tabsera_graph(exempt=True))
    assert proofs["t"].rule == "exception"
    assert proofs["t"].state == "valid"


def test_infer_invalid_method_persian_error():
    g = _repeal_chain(2)
    with pytest.raises(ValueError) as exc:
        infer(g, "nonexistent_method")
    assert "نامعتبر" in str(exc.value)


def test_infer_empty_graph():
    assert infer(Graph(), "forward") == {}
    assert infer(Graph(), "backward") == {}
    assert infer(Graph(), "greedy") == {}


@pytest.mark.parametrize("method", METHODS)
def test_confidence_from_reason_edges(method):
    g = Graph()
    g.add_document([make_clause("a", "docA"), make_clause("b", "docB", "1401/01/01")],
                   [make_edge("b", "a", "repeal", "1401/01/01", confidence=0.6)])
    st = infer(g, method)["a"]
    assert st.confidence == pytest.approx(0.6)
    assert st.reason_edges[0].confidence == pytest.approx(0.6)


@pytest.mark.parametrize("method", METHODS)
def test_future_edge_inactive_default_as_of(method):
    g = Graph()
    g.add_document([make_clause("a", "docA"), make_clause("b", "docB", "1401/01/01")],
                   [make_edge("b", "a", "repeal", "1401/01/01",
                              effective_date="1405/01/01")])
    assert infer(g, method)["a"].state == "valid"
    assert infer(g, method, as_of="1405/01/01")["a"].state == "repealed"


@pytest.mark.parametrize("method", METHODS)
def test_explanation_text_filled_persian(method):
    g = _repeal_chain(2)
    st = infer(g, method)["c0"]
    assert st.explanation_text
    assert "لغو" in st.explanation_text
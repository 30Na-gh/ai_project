"""Unit tests for M5 (graph/ref_graph.py): expansion, incremental ops, health, stats."""
from __future__ import annotations

import json

import pytest

import config
from graph.ref_graph import Graph, strongly_connected_components
from schema import Edge
from tests.data_utils import load_dataset, make_clause, make_edge


@pytest.fixture(scope="module")
def small_graph() -> Graph:
    return Graph.from_dataset("small")


def _crafted_chain() -> Graph:
    """a <- b <- c (b repeals a, c repeals b)."""
    g = Graph()
    g.add_document([make_clause("a", "docA"), make_clause("b", "docB", "1401/01/01"),
                    make_clause("c", "docC", "1402/01/01")],
                   [make_edge("b", "a", "repeal", "1401/01/01"),
                    make_edge("c", "b", "repeal", "1402/01/01")])
    return g


def test_load_counts_match_dataset(small_graph):
    data = load_dataset("small")
    assert small_graph.stats()["node_count"] == len(data["clauses"])
    assert small_graph.stats()["edge_count"] == len(data["edges"])
    assert set(small_graph.clauses) == {c["clause_id"] for c in data["clauses"]}


def test_adjacency_consistency(small_graph):
    for e in small_graph.expanded_edges:
        assert e in small_graph.out_edges[e.source]
        assert e in small_graph.in_edges[e.target]
    assert sum(len(v) for v in small_graph.out_edges.values()) == len(small_graph.expanded_edges)
    assert sum(len(v) for v in small_graph.in_edges.values()) == len(small_graph.expanded_edges)


def test_s2_full_circular_expansion(small_graph):
    doc_level = [e for e in small_graph.edges
                 if e.target in small_graph.doc_clauses and e.target not in small_graph.clauses]
    assert doc_level, "small dataset must contain an S2 doc-level repeal"
    for e in doc_level:
        targets = small_graph.doc_clauses[e.target]
        assert len(targets) >= 4
        for cid in targets:
            expanded = [x for x in small_graph.in_edges[cid]
                        if small_graph.origin_of(x) is e]
            assert len(expanded) == 1
            assert expanded[0].target == cid
            assert expanded[0].source == e.source


def test_origin_of_clause_level_edge_is_identity(small_graph):
    for e in small_graph.edges:
        if e.target in small_graph.clauses:
            assert small_graph.origin_of(e) is e


def test_save_load_roundtrip_utf8(small_graph, tmp_path):
    cpath, epath = tmp_path / "clauses.json", tmp_path / "edges.json"
    small_graph.save(cpath, epath)
    raw = cpath.read_text(encoding="utf-8")
    assert "بخشنامه" in raw  # Persian preserved, not escaped
    restored = Graph.load(cpath, epath)
    assert restored.stats() == small_graph.stats()
    assert [c.text for c in restored.clauses.values()] == \
           [c.text for c in small_graph.clauses.values()]
    assert [e.key() for e in restored.edges] == [e.key() for e in small_graph.edges]


def test_add_document_incremental():
    g = Graph()
    g.add_document([make_clause("a", "docA")])
    assert g.in_edges["a"] == []
    g.add_document([make_clause("b", "docB", "1401/01/01")],
                   [make_edge("b", "a", "repeal", "1401/01/01")])
    assert len(g.in_edges["a"]) == 1
    assert g.in_edges["a"][0].source == "b"
    g.add_document([make_clause("c", "docC", "1402/01/01")],
                   [make_edge("c", "b", "repeal", "1402/01/01")])
    assert len(g.in_edges["b"]) == 1
    assert g.stats()["node_count"] == 3


def test_add_document_resolves_previous_dangling():
    g = Graph()
    g.add_document([make_clause("b", "docB")],
                   [make_edge("b", "docMissing", "repeal", "1400/01/01")])
    assert g.stats()["dangling_edge_count"] == 1
    g.add_document([make_clause("x", "docMissing"), make_clause("y", "docMissing")])
    assert g.stats()["dangling_edge_count"] == 0
    assert len(g.in_edges["x"]) == 1 and len(g.in_edges["y"]) == 1


def test_remove_document():
    g = _crafted_chain()
    removed = g.remove_document("docA")
    assert removed == ["a"]
    assert "a" not in g.clauses
    assert g.stats()["edge_count"] == 1  # b->a edge removed with its target
    assert g.in_edges["b"] and g.in_edges["b"][0].source == "c"


def test_remove_document_cleans_both_directions():
    g = _crafted_chain()
    g.remove_document("docB")
    # b->a removed (source gone) and c->b removed (target gone)
    assert g.stats()["edge_count"] == 0
    assert g.stats()["dangling_edge_count"] == 0
    assert g.in_edges["a"] == [] and g.in_edges["c"] == []
    assert set(g.clauses) == {"a", "c"}


def test_validate_health_on_small(small_graph):
    health = small_graph.validate_health()
    assert health["ok"] is False
    assert len(health["dangling_edges"]) >= 1  # S9
    assert len(health["cycles"]) >= 1  # S10
    cycle_members = {cid for comp in health["cycles"] for cid in comp}
    data = load_dataset("small")
    s10 = {cid for cid, e in data["gold"].items() if e["scenario_tag"] == "S10"}
    assert s10 <= cycle_members


def test_validate_health_clean_graph():
    health = _crafted_chain().validate_health()
    assert health["ok"] is True
    assert health["dangling_edges"] == [] and health["cycles"] == []


def test_validate_health_invalid_dates():
    g = Graph()
    bad = Edge.model_construct(source="b", target="a", relation_type="repeal",
                               date="1400/13/45", effective_date="1400/13/45",
                               scope="full", new_text=None, confidence=1.0,
                               low_confidence_flag=False)
    g.add_document([make_clause("a", "docA"), make_clause("b", "docB")], [bad])
    health = g.validate_health()
    assert health["ok"] is False
    assert len(health["invalid_dates"]) >= 1
    assert "نامعتبر" in health["invalid_dates"][0]["error"]


def test_stats_relation_distribution(small_graph):
    stats = small_graph.stats()
    dist = stats["relation_distribution"]
    assert set(dist) == set(config.RELATION_TYPES)
    assert sum(dist.values()) == stats["edge_count"]
    assert stats["expanded_edge_count"] >= stats["edge_count"]
    assert stats["max_chain_length"] >= 2  # S4 chained repeal


def test_stats_chain_length_exact():
    stats = _crafted_chain().stats()
    assert stats["max_chain_length"] == 2
    assert stats["avg_chain_length"] == pytest.approx(1.0)


def test_scc_utility_hand_written():
    adj = {"a": ["b"], "b": ["c"], "c": ["a"], "d": ["a"]}
    comps = strongly_connected_components(["a", "b", "c", "d"], adj)
    groups = {frozenset(c) for c in comps}
    assert frozenset({"a", "b", "c"}) in groups
    assert frozenset({"d"}) in groups


def test_scc_self_loop():
    comps = strongly_connected_components(["a"], {"a": ["a"]})
    assert comps == [["a"]]


def test_graph_is_dataclass_no_external_lib():
    import dataclasses
    assert dataclasses.is_dataclass(Graph)
    src = (config.ROOT_DIR / "graph" / "ref_graph.py").read_text(encoding="utf-8")
    assert "import " in src
    for line in src.splitlines():
        if line.startswith(("import ", "from ")):
            assert "network" not in line.lower()
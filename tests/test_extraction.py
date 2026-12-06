"""M4 integration tests: unified extract(), dataset fidelity, hybrid merger."""
import pytest

import config
from extract import extract, extract_edges, merge_hybrid
from extract import extractor as X
from extract.regex_extractor import ReferenceRegistry
from schema import Edge
from tests.data_utils import load_dataset, make_clause


def edge(source, target, relation, confidence=0.9, flag=False):
    return Edge(source=source, target=target, relation_type=relation,
                date="1401/05/10", confidence=confidence, low_confidence_flag=flag)


def doc_pair():
    target = make_clause("d1_c01", "d1", date="1400/02/02", number="2")
    target["title"] = "بخشنامه شماره 1400/201 درباره تسهیلات بانکی"
    source = make_clause(
        "d2_c01", "d2", date="1401/05/10",
        text="متن پایه. بند ۲ بخشنامه شماره ۱۴۰۰/۲۰۱ مورخ ۱۴۰۰/۰۲/۰۲ به‌طور کامل لغو می‌گردد.")
    source["title"] = "بخشنامه شماره 1401/305 درباره تسهیلات بانکی"
    return source, target


class TestUnifiedExtract:
    def test_invalid_mode_persian_error(self):
        with pytest.raises(ValueError, match="حالت استخراج نامعتبر"):
            extract([], mode="magic")

    def test_default_mode_is_regex_nb(self):
        source, target = doc_pair()
        registry = ReferenceRegistry([target])
        assert extract([source], registry=registry) == \
            extract([source], mode="regex_nb", registry=registry)

    def test_dict_doc_and_list_doc_equivalent(self):
        source, target = doc_pair()
        registry = ReferenceRegistry([target])
        a = extract({"doc_id": "d2", "clauses": [source]}, registry=registry)
        b = extract([source], registry=registry)
        assert [e.key() for e in a] == [e.key() for e in b]

    @pytest.mark.parametrize("mode", ["regex", "nb", "regex_nb"])
    def test_no_llm_modes_find_repeal(self, mode):
        source, target = doc_pair()
        edges = extract([source], mode=mode, registry=ReferenceRegistry([target]))
        assert len(edges) == 1
        assert edges[0].target == "d1_c01" and edges[0].relation_type == "repeal"

    def test_llm_mode_delegates(self, monkeypatch):
        source, _ = doc_pair()
        called = {}

        def fake_llm(clauses, registry=None, model=None, **kw):
            called["model"] = model
            return [edge("d2_c01", "d1_c01", "repeal")], {"offline": False}

        monkeypatch.setattr(X, "extract_llm", fake_llm)
        edges = extract([source], mode="llm")
        assert len(edges) == 1 and called["model"] == config.OLLAMA_MODELS[0]

    def test_hybrid_offline_falls_back_to_regex_nb(self, monkeypatch):
        source, target = doc_pair()
        monkeypatch.setattr(
            X, "extract_llm",
            lambda *a, **k: ([], {"offline": True, "message_fa": "آفلاین"}))
        edges = extract([source], mode="hybrid", registry=ReferenceRegistry([target]))
        assert len(edges) == 1 and edges[0].relation_type == "repeal"
        assert edges[0].low_confidence_flag is False

    def test_hybrid_disagreement_flagged(self, monkeypatch):
        source, target = doc_pair()
        monkeypatch.setattr(
            X, "extract_llm",
            lambda *a, **k: ([edge("d2_c01", "d1_c01", "amend", 0.7)],
                             {"offline": False}))
        edges = extract([source], mode="hybrid", registry=ReferenceRegistry([target]))
        assert len(edges) == 1
        assert edges[0].low_confidence_flag is True
        assert edges[0].confidence == pytest.approx(0.7)


class TestMergeHybrid:
    def test_agreement_boosts_confidence(self):
        merged = merge_hybrid([edge("s", "t", "repeal", 0.9)],
                              [edge("s", "t", "repeal", 0.8)])
        assert len(merged) == 1
        assert merged[0].confidence == pytest.approx(0.9)
        assert merged[0].low_confidence_flag is False

    def test_disagreement_keeps_base_and_flags(self):
        merged = merge_hybrid([edge("s", "t", "repeal", 0.95)],
                              [edge("s", "t", "supersede", 0.6)])
        assert merged[0].relation_type == "repeal"
        assert merged[0].low_confidence_flag is True
        assert merged[0].confidence == pytest.approx(0.6)

    def test_llm_only_edge_kept(self):
        merged = merge_hybrid([], [edge("s", "t", "amend")])
        assert len(merged) == 1 and merged[0].relation_type == "amend"

    def test_base_only_edge_kept(self):
        merged = merge_hybrid([edge("s", "t", "repeal")], [])
        assert len(merged) == 1 and merged[0].low_confidence_flag is False

    def test_different_targets_not_confused(self):
        merged = merge_hybrid([edge("s", "t1", "repeal")],
                              [edge("s", "t2", "amend")])
        assert len(merged) == 2
        assert all(not e.low_confidence_flag for e in merged)


def _keys(edges):
    return {(e.source, e.target, e.relation_type, e.scope, e.new_text) for e in edges}


def _gold_keys(rows):
    return {(e["source"], e["target"], e["relation_type"], e["scope"], e["new_text"])
            for e in rows if not e["target"].startswith("doc_missing")}


class TestDatasetFidelity:
    """No-LLM extraction must recover every resolvable ground-truth edge.

    S9 dangling targets are compared separately (their synthetic ids cannot
    be recovered from text); S11 future effective dates are not mentioned in
    text, so dates are compared on the resolvable subset only.
    """

    @pytest.mark.parametrize("dataset", ["small", "medium", "manual_20"])
    @pytest.mark.parametrize("mode", ["regex", "nb", "regex_nb"])
    def test_full_recall_no_extra(self, dataset, mode):
        data = load_dataset(dataset)
        predicted = _keys(extract_edges(data["clauses"], mode=mode))
        gold = _gold_keys(data["edges"])
        assert gold <= predicted, f"missing: {gold - predicted}"
        extra = {p for p in predicted - gold if not p[1].startswith("missing:")}
        assert not extra, f"extra: {extra}"

    @pytest.mark.parametrize("dataset", ["small", "medium", "manual_20"])
    def test_dangling_references_marked(self, dataset):
        data = load_dataset(dataset)
        predicted = extract_edges(data["clauses"], mode="regex_nb")
        gold_missing = [e for e in data["edges"] if e["target"].startswith("doc_missing")]
        marked = [e for e in predicted if e.target.startswith("missing:")]
        assert len(marked) == len(gold_missing)

    def test_s11_effective_date_limitation_documented(self):
        data = load_dataset("small")
        s11 = [e for e in data["edges"]
               if e["effective_date"] != e["date"]]
        assert s11, "expected S11 future-effective edges in small dataset"
        predicted = {(e.source, e.target): e for e in extract_edges(data["clauses"])}
        for gold_edge in s11:
            got = predicted[(gold_edge["source"], gold_edge["target"])]
            # text never states the future date; extractor uses issue date
            assert got.effective_date == gold_edge["date"]
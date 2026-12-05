"""Pydantic schema validation tests (M1)."""
import pytest
from pydantic import ValidationError

from schema import Clause, Edge, Gold, GoldEntry, Query, Status


def make_clause(**overrides) -> dict:
    base = {
        "clause_id": "doc_00001_c01", "doc_id": "doc_00001",
        "title": "بخشنامه شماره ۱۴۰۲/۱۰۱ درباره تسهیلات بانکی",
        "number": "1", "date": "1402/05/10", "topic": "تسهیلات بانکی",
        "clause_type": "بند", "parent_clause_id": None,
        "text": "سقف تسهیلات ۵۰۰ میلیون ریال تعیین می‌شود.",
    }
    base.update(overrides)
    return base


def make_edge(**overrides) -> dict:
    base = {
        "source": "doc_00002_c01", "target": "doc_00001_c01",
        "relation_type": "repeal", "date": "1403/01/15",
    }
    base.update(overrides)
    return base


class TestClause:
    def test_valid(self):
        c = Clause(**make_clause())
        assert c.clause_id == "doc_00001_c01"
        assert c.parent_clause_id is None

    def test_tabsara_with_parent(self):
        c = Clause(**make_clause(clause_type="تبصره",
                                 parent_clause_id="doc_00001_c01"))
        assert c.parent_clause_id == "doc_00001_c01"

    @pytest.mark.parametrize("overrides", [
        {"date": "1402/13/01"},
        {"date": "1402/07/31"},
        {"date": "1402-05-10"},
        {"clause_type": "ماده "},
        {"clause_type": "article"},
        {"text": ""},
        {"clause_id": ""},
    ])
    def test_invalid(self, overrides):
        with pytest.raises(ValidationError):
            Clause(**make_clause(**overrides))


class TestEdge:
    def test_effective_date_defaults_to_date(self):
        e = Edge(**make_edge())
        assert e.effective_date == e.date == "1403/01/15"

    def test_explicit_future_effective_date(self):
        e = Edge(**make_edge(effective_date="1405/01/01"))
        assert e.effective_date == "1405/01/01"
        assert e.date == "1403/01/15"

    def test_defaults(self):
        e = Edge(**make_edge())
        assert e.scope == "full"
        assert e.confidence == 1.0
        assert e.low_confidence_flag is False
        assert e.new_text is None

    def test_amend_partial_with_new_text(self):
        e = Edge(**make_edge(relation_type="amend", scope="partial",
                             new_text="متن اصلاح‌شده"))
        assert e.new_text == "متن اصلاح‌شده"

    @pytest.mark.parametrize("overrides", [
        {"relation_type": "delete"},
        {"scope": "half"},
        {"confidence": 1.5},
        {"confidence": -0.1},
        {"date": "1402/12/30"},  # 1402 is not leap
        {"effective_date": "1405/00/10"},
    ])
    def test_invalid(self, overrides):
        with pytest.raises(ValidationError):
            Edge(**make_edge(**overrides))

    def test_leap_day_edge_valid(self):
        e = Edge(**make_edge(date="1403/12/30"))
        assert e.effective_date == "1403/12/30"

    def test_key(self):
        e = Edge(**make_edge())
        assert e.key() == ("doc_00002_c01", "doc_00001_c01",
                           "repeal", "1403/01/15")


class TestQuery:
    def test_valid(self):
        q = Query(query_id="q_001", text="مقررات مرخصی کارکنان",
                  relevant_clause_ids=["doc_00001_c01"], scenario_tag="S1")
        assert q.as_of is None

    def test_as_of_validated(self):
        with pytest.raises(ValidationError):
            Query(query_id="q_002", text="وام", as_of="1404/13/01")

    def test_as_of_accepted(self):
        q = Query(query_id="q_003", text="وام", as_of="1404/09/30")
        assert q.as_of == "1404/09/30"


class TestGoldAndStatus:
    def test_gold_entry_and_root_mapping(self):
        entry = GoldEntry(state="repealed", current_text="متن اصلی",
                          reason_edges=[Edge(**make_edge())], scenario_tag="S1")
        gold = Gold({"doc_00001_c01": entry})
        assert gold.entry("doc_00001_c01").state == "repealed"
        assert gold.by_scenario("S1") == {"doc_00001_c01": entry}
        assert gold.by_scenario("S2") == {}

    def test_gold_entry_rejects_bad_state(self):
        with pytest.raises(ValidationError):
            GoldEntry(state="deleted", current_text="x")

    def test_status_defaults(self):
        s = Status(state="valid")
        assert s.reason_edges == []
        assert s.version_chain == []
        assert s.confidence == 1.0
        assert s.explanation_text == ""

    def test_status_full(self):
        s = Status(state="amended", current_text="متن جدید",
                   reason_edges=[Edge(**make_edge(relation_type="amend"))],
                   version_chain=[{"date": "1402/05/10", "text": "قدیم",
                                   "source": "doc_00001_c01"}],
                   confidence=0.9, explanation_text="اصلاح شده است")
        assert s.state == "amended"
        assert len(s.version_chain) == 1

    def test_status_confidence_bounds(self):
        with pytest.raises(ValidationError):
            Status(state="valid", confidence=2.0)
"""M4 unit tests: hand-written Persian regex extractor + reference registry."""
import random

import pytest

from data_gen import templates as T
from extract import preprocess as P
from extract.regex_extractor import (
    Reference,
    ReferenceRegistry,
    classify_relation_regex,
    extract_clause_edges,
    find_references,
)
from tests.data_utils import make_clause


def clause_with_number(cid, doc_id, number_str, date="1400/02/02",
                       ctype="بند", number="1", text="متن نمونه بند."):
    row = make_clause(cid, doc_id, date=date, ctype=ctype, number=number, text=text)
    row["title"] = f"بخشنامه شماره {number_str} درباره تسهیلات بانکی"
    return row


REF = T.clause_ref_phrase("بند", "2", "1400/201", "1400/02/02")
DOC_REF = T.doc_ref_phrase("1400/201", "1400/02/02")


class TestFindReferences:
    def test_clause_reference_persian_digits(self):
        refs = find_references(f"{REF} لغو می‌گردد.")
        assert refs == [Reference("1400/201", "1400/02/02", "بند", "2")]

    def test_document_reference(self):
        refs = find_references(f"{DOC_REF} و کلیه بندهای آن لغو می‌گردد.")
        assert refs == [Reference("1400/201", "1400/02/02")]

    def test_clause_ref_not_double_counted_as_doc_ref(self):
        assert len(find_references(f"{REF} لغو می‌گردد.")) == 1

    def test_two_references_ordered(self):
        ref2 = T.clause_ref_phrase("ماده", "1", "1399/118", "1399/06/15")
        refs = find_references(f"{REF} لغو و {ref2} اصلاح می‌شود.")
        assert [r.doc_number for r in refs] == ["1400/201", "1399/118"]

    def test_arabic_digits_and_noise(self):
        noisy = T.apply_orthographic_noise(REF, random.Random(5))
        refs = find_references(noisy)
        assert refs and refs[0].doc_number == "1400/201"

    def test_zwnj_drift_between_bakhshnameh_shomareh(self):
        text = "بند ۱ بخشنامه‌شماره ۱۴۰۰/۲۰۱ مورخ ۱۴۰۰/۰۲/۰۲ لغو می‌گردد."
        refs = find_references(text)
        assert refs and refs[0].doc_number == "1400/201"

    def test_no_reference_in_plain_body(self):
        assert find_references("سقف تسهیلات 500 میلیون ریال است.") == []

    def test_implicit_phrase_has_no_explicit_ref(self):
        assert find_references(T.IMPLICIT_PHRASE) == []


class TestKeywordClassifier:
    @pytest.mark.parametrize("sentence,expected", [
        (T.repeal_clause_sentence(REF), "repeal"),
        (T.repeal_doc_sentence(DOC_REF), "repeal"),
        (T.amend_sentence(REF, "متن جدید"), "amend"),
        (T.supersede_sentence(REF), "supersede"),
        (T.supplement_sentence(REF), "supplement"),
        (T.exception_sentence(REF), "exception"),
        ("سقف تسهیلات 500 میلیون ریال است.", None),
    ])
    def test_priority_rules(self, sentence, expected):
        assert classify_relation_regex(sentence) == expected


class TestReferenceRegistry:
    def test_resolve_clause_and_doc(self):
        rows = [
            clause_with_number("d1_c01", "d1", "1400/201"),
            clause_with_number("d1_c02", "d1", "1400/201", number="2"),
        ]
        registry = ReferenceRegistry(rows)
        assert registry.resolve(Reference("1400/201", "1400/02/02", "بند", "2")) == "d1_c02"
        assert registry.resolve(Reference("1400/201", "1400/02/02")) == "d1"

    def test_resolve_unknown_returns_none(self):
        registry = ReferenceRegistry([clause_with_number("d1_c01", "d1", "1400/201")])
        assert registry.resolve(Reference("9999/999", "1400/01/01")) is None

    def test_tabsara_distinct_from_parent_band(self):
        rows = [
            clause_with_number("d1_c01", "d1", "1400/201"),
            clause_with_number("d1_c02", "d1", "1400/201", ctype="تبصره", number="1"),
        ]
        registry = ReferenceRegistry(rows)
        assert registry.resolve(Reference("1400/201", "", "تبصره", "1")) == "d1_c02"
        assert registry.resolve(Reference("1400/201", "", "بند", "1")) == "d1_c01"


class TestExtractClauseEdges:
    def setup_method(self):
        self.target = clause_with_number("d1_c01", "d1", "1400/201",
                                         date="1400/02/02", number="2")
        self.registry = ReferenceRegistry([self.target])

    def _source(self, sentence, date="1401/05/10"):
        return clause_with_number("d2_c01", "d2", "1401/305", date=date,
                                  text=f"متن پایه بند. {sentence}")

    def test_repeal_edge_fields(self):
        source = self._source(T.repeal_clause_sentence(REF))
        edges = extract_clause_edges(source, self.registry, mode="regex")
        assert len(edges) == 1
        edge = edges[0]
        assert (edge.source, edge.target, edge.relation_type) == ("d2_c01", "d1_c01", "repeal")
        assert edge.date == edge.effective_date == "1401/05/10"
        assert edge.scope == "full" and edge.new_text is None
        assert 0.0 < edge.confidence <= 1.0

    def test_doc_level_repeal_targets_doc_id(self):
        source = self._source(T.repeal_doc_sentence(DOC_REF))
        edges = extract_clause_edges(source, self.registry, mode="regex")
        assert edges[0].target == "d1"

    def test_amend_new_text_verbatim(self):
        new_text = "سقف مرخصی ۳۰ روز کاری است و تأیید کمیسیون لازم است."
        source = self._source(T.amend_sentence(REF, new_text))
        edges = extract_clause_edges(source, self.registry, mode="regex")
        assert edges[0].relation_type == "amend"
        assert edges[0].new_text == new_text  # hamza «تأیید» preserved exactly
        assert edges[0].scope == "partial"

    def test_supplement_scope_partial(self):
        source = self._source(T.supplement_sentence(REF))
        edges = extract_clause_edges(source, self.registry, mode="regex")
        assert edges[0].relation_type == "supplement" and edges[0].scope == "partial"

    def test_dangling_reference_marked_missing(self):
        fake = T.clause_ref_phrase("بند", "1", "9999/999", "1400/01/01")
        source = self._source(T.repeal_clause_sentence(fake))
        edges = extract_clause_edges(source, self.registry, mode="regex")
        assert edges[0].target == "missing:9999/999"

    def test_implicit_phrase_yields_no_edge(self):
        source = self._source(T.IMPLICIT_PHRASE)
        assert extract_clause_edges(source, self.registry, mode="regex") == []

    def test_no_registry_marks_missing(self):
        source = self._source(T.repeal_clause_sentence(REF))
        edges = extract_clause_edges(source, None, mode="regex")
        assert edges[0].target == "missing:1400/201"

    def test_s14_noisy_repeal_still_extracted(self):
        rng = random.Random(11)
        sentence = T.apply_orthographic_noise(T.repeal_clause_sentence(REF), rng)
        source = self._source(sentence)
        edges = extract_clause_edges(source, self.registry, mode="regex_nb")
        assert len(edges) == 1 and edges[0].target == "d1_c01"

    def test_nb_mode_agrees_on_templates(self):
        source = self._source(T.exception_sentence(REF))
        edges = extract_clause_edges(source, self.registry, mode="nb")
        assert edges[0].relation_type == "exception"

    def test_duplicate_edges_deduplicated(self):
        sentence = T.repeal_clause_sentence(REF)
        source = self._source(f"{sentence} {sentence}")
        edges = extract_clause_edges(source, self.registry, mode="regex")
        assert len(edges) == 1
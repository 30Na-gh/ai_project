"""M10 unit tests: dedicated invalid-input suite (Persian errors, empty results)."""
import pytest

from retrieval.validator import (
    SearchRequest,
    check_similarity,
    validate_as_of,
    validate_query,
    validate_request,
    validate_search,
)
from tests.data_utils import has_persian

VALID_QUERY = "وضعیت اعتبار بند ۱ بخشنامه تسهیلات بانکی"


class TestInvalidQueries:
    @pytest.mark.parametrize("text", [
        "", "   ", "\t\n", None,
    ])
    def test_empty(self, text):
        ok, error, _ = validate_query(text)
        assert ok is False and has_persian(error)
        assert "خالی" in error

    @pytest.mark.parametrize("text", ["ا", "اب", "۱۲"])
    def test_too_short(self, text):
        ok, error, _ = validate_query(text)
        assert ok is False and "کوتاه" in error

    @pytest.mark.parametrize("text", [
        "hello world query", "123456789", "!!!؟؟؟", "loan tax rules",
    ])
    def test_non_persian(self, text):
        ok, error, _ = validate_query(text)
        assert ok is False and "فارسی" in error

    def test_mostly_latin_rejected(self):
        ok, error, _ = validate_query("hello وام")
        assert ok is False and "فارسی" in error

    @pytest.mark.parametrize("text", [
        "سسسسسسسسسسس", "وام وام وامممممممم", "اااااااااااااا",
    ])
    def test_gibberish_repeated_char(self, text):
        ok, error, _ = validate_query(text)
        assert ok is False and "نامفهوم" in error

    def test_gibberish_low_diversity(self):
        ok, error, _ = validate_query("اباباباباباب")
        assert ok is False and "نامفهوم" in error

    def test_stopwords_only(self):
        ok, error, _ = validate_query("از به در را که")
        assert ok is False and "معنادار" in error

    def test_all_errors_are_persian(self):
        for text in ("", "اب", "hello", "سسسسسسسس", "از به در"):
            ok, error, _ = validate_query(text)
            assert not ok and has_persian(error)


class TestValidQueries:
    def test_valid_query_passes(self):
        ok, error, normalized = validate_query(VALID_QUERY)
        assert ok is True and error is None
        assert "1" in normalized  # Persian digits normalized to Latin

    def test_noisy_query_normalized(self):
        ok, _, normalized = validate_query("كتابي وام")
        assert ok and normalized == "کتابی وام"

    def test_short_but_valid_three_chars(self):
        ok, _, _ = validate_query("وام")
        assert ok is True


class TestJalaliAsOf:
    @pytest.mark.parametrize("as_of", [
        "1402/13/01", "1400/00/10", "1400/07/31", "1402/12/30",
        "1400-01-01", "1400/1/1", "abcd/01/01", "1400/01/00",
    ])
    def test_invalid_dates(self, as_of):
        ok, error = validate_as_of(as_of)
        assert ok is False and has_persian(error)

    @pytest.mark.parametrize("as_of", ["1400/01/01", "1403/12/30", "1404/09/30"])
    def test_valid_dates(self, as_of):
        ok, error = validate_as_of(as_of)
        assert ok is True and error is None

    def test_none_allowed(self):
        assert validate_as_of(None) == (True, None)

    def test_leap_esfand_1403_valid_1402_invalid(self):
        assert validate_as_of("1403/12/30")[0] is True
        assert validate_as_of("1402/12/30")[0] is False


class TestValidateSearch:
    def test_valid_full_request(self):
        result = validate_search(VALID_QUERY, k=5, method="bm25", as_of="1404/09/30")
        assert result.ok and result.error_fa is None
        assert result.k == 5 and result.method == "bm25"

    @pytest.mark.parametrize("k", [0, -1, 101, "10", 2.5])
    def test_invalid_k(self, k):
        result = validate_search(VALID_QUERY, k=k)
        assert not result.ok and has_persian(result.error_fa)

    def test_invalid_method(self):
        result = validate_search(VALID_QUERY, method="magic")
        assert not result.ok and "روش بازیابی نامعتبر" in result.error_fa

    def test_invalid_as_of_propagates(self):
        result = validate_search(VALID_QUERY, as_of="1402/13/01")
        assert not result.ok and "ماه" in result.error_fa

    def test_invalid_input_contract_empty_results(self):
        """Hard rule: invalid input -> [] + Persian error (API contract)."""
        result = validate_search("سسسسسسسسسسس")
        results = [] if not result.ok else [("x", 1.0)]
        assert results == [] and has_persian(result.error_fa)


class TestPydanticRequest:
    def test_valid_payload(self):
        request, error = validate_request({"query": VALID_QUERY, "k": 5})
        assert error is None and request.k == 5

    def test_invalid_method_persian(self):
        request, error = validate_request({"query": VALID_QUERY, "method": "magic"})
        assert request is None and "روش بازیابی نامعتبر" in error

    def test_invalid_as_of_persian(self):
        request, error = validate_request({"query": VALID_QUERY, "as_of": "1400/13/01"})
        assert request is None and has_persian(error)

    def test_k_out_of_range(self):
        request, error = validate_request({"query": VALID_QUERY, "k": 500})
        assert request is None and has_persian(error)

    def test_gibberish_query_rejected_via_manual_rules(self):
        request, error = validate_request({"query": "سسسسسسسسسسس"})
        assert request is None and "نامفهوم" in error

    def test_schema_defaults(self):
        request = SearchRequest(query=VALID_QUERY)
        assert request.k == 10 and request.method == "bm25" and request.as_of is None


class TestSimilarityThreshold:
    def test_below_threshold_empty_with_persian_error(self):
        results, error = check_similarity([("a_c01", 0.2)], "bm25")
        assert results == [] and has_persian(error)

    def test_empty_results_rejected(self):
        results, error = check_similarity([], "tfidf")
        assert results == [] and error is not None

    def test_above_threshold_passes(self):
        results, error = check_similarity([("a_c01", 5.0)], "bm25")
        assert results == [("a_c01", 5.0)] and error is None

    @pytest.mark.parametrize("method", ["tfidf", "bm25", "lsa", "embedding", "rrf"])
    def test_all_methods_have_thresholds(self, method):
        import config
        assert method in config.SIMILARITY_THRESHOLDS
        results, error = check_similarity([("x", 0.0001)], method)
        assert results == [] and error is not None

    def test_custom_thresholds(self):
        results, error = check_similarity([("x", 0.5)], "bm25",
                                          thresholds={"bm25": 0.4})
        assert results and error is None

    def test_unknown_method_no_threshold(self):
        results, error = check_similarity([("x", 0.1)], "magic")
        assert results == [("x", 0.1)] and error is None
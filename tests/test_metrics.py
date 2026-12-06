"""M12 unit tests: hand-written evaluation metrics (hand-computed values)."""
import math

import pytest

from eval import metrics as M
from tests.data_utils import has_persian


class TestPrecisionRecallF1:
    def test_precision_basic(self):
        assert M.precision(3, 1) == 0.75

    def test_precision_zero_denominator(self):
        assert M.precision(0, 0) == 0.0

    def test_recall_basic(self):
        assert M.recall(3, 1) == 0.75

    def test_recall_zero_denominator(self):
        assert M.recall(0, 0) == 0.0

    def test_f1_hand_computed(self):
        # P=0.75, R=0.6 -> F1 = 2*0.75*0.6/1.35 = 0.6666...
        assert M.f1_score(3, 1, 2) == pytest.approx(2 / 3)

    def test_f1_zero(self):
        assert M.f1_score(0, 5, 5) == 0.0


class TestAccuracyMacroF1:
    def test_accuracy(self):
        assert M.accuracy(["a", "b", "c"], ["a", "x", "c"]) == pytest.approx(2 / 3)

    def test_accuracy_empty(self):
        assert M.accuracy([], []) == 0.0

    def test_macro_f1_hand_computed(self):
        # label a: tp=1 fp=0 fn=1 -> F1=2/3 ; label b: tp=1 fp=1 fn=0 -> F1=2/3
        value = M.macro_f1(["a", "a", "b"], ["a", "b", "b"])
        assert value == pytest.approx(2 / 3)

    def test_macro_f1_perfect(self):
        labels = ["valid", "repealed", "amended"]
        assert M.macro_f1(labels, labels) == 1.0

    def test_macro_f1_explicit_labels_include_absent(self):
        # absent label "c" contributes F1=0 -> mean over 3 labels
        value = M.macro_f1(["a", "a"], ["a", "a"], labels=["a", "b", "c"])
        assert value == pytest.approx(1 / 3)

    def test_macro_f1_all_wrong(self):
        assert M.macro_f1(["a", "b"], ["b", "a"]) == 0.0

    def test_length_mismatch_persian_error(self):
        with pytest.raises(ValueError) as exc:
            M.macro_f1(["a"], [])
        assert has_persian(str(exc.value))
        with pytest.raises(ValueError):
            M.accuracy(["a"], [])


class TestRankingMetrics:
    def test_recall_at_k(self):
        ranked = ["a", "b", "c", "d"]
        relevant = {"a", "c"}
        assert M.recall_at_k(ranked, relevant, 1) == 0.5
        assert M.recall_at_k(ranked, relevant, 2) == 0.5
        assert M.recall_at_k(ranked, relevant, 3) == 1.0

    def test_recall_at_k_empty_relevant(self):
        assert M.recall_at_k(["a"], set(), 5) == 0.0

    def test_recall_at_k_no_hit(self):
        assert M.recall_at_k(["x", "y"], {"a"}, 2) == 0.0

    def test_mrr_first_hit_rank(self):
        assert M.mrr(["x", "a", "b"], {"a", "b"}) == 0.5
        assert M.mrr(["a"], {"a"}) == 1.0

    def test_mrr_no_hit(self):
        assert M.mrr(["x", "y"], {"a"}) == 0.0


class TestSafetyAndCitation:
    def test_repealed_as_valid_rate(self):
        gold = {"a": "repealed", "b": "repealed", "c": "valid"}
        pred = {"a": "valid", "b": "repealed", "c": "valid"}
        assert M.repealed_as_valid_rate(gold, pred) == 0.5

    def test_repealed_as_valid_rate_ignores_undisplayed(self):
        gold = {"a": "repealed", "b": "repealed"}
        pred = {"a": "repealed"}  # b never displayed -> not "shown as valid"
        assert M.repealed_as_valid_rate(gold, pred) == 0.0

    def test_repealed_as_valid_rate_no_repealed(self):
        assert M.repealed_as_valid_rate({"a": "valid"}, {"a": "valid"}) == 0.0

    def test_citation_accuracy_set_match_order_insensitive(self):
        k1, k2 = ("s", "t", "repeal", "1401/01/01"), ("s2", "t", "amend", "1402/01/01")
        gold = {"a": [k1, k2], "b": []}
        pred = {"a": [k2, k1]}
        assert M.citation_accuracy(gold, pred) == 1.0

    def test_citation_accuracy_partial_match_fails(self):
        k1, k2 = ("s", "t", "repeal", "d"), ("s2", "t", "amend", "d")
        assert M.citation_accuracy({"a": [k1, k2]}, {"a": [k1]}) == 0.0

    def test_citation_accuracy_missing_prediction(self):
        k1 = ("s", "t", "repeal", "d")
        assert M.citation_accuracy({"a": [k1]}, {}) == 0.0

    def test_citation_accuracy_vacuous(self):
        assert M.citation_accuracy({"a": []}, {}) == 1.0

    def test_current_text_accuracy(self):
        gold = {"a": "new", "b": "orig"}
        pred = {"a": "new", "b": "wrong"}
        assert M.current_text_accuracy(gold, pred) == 0.5


class TestMeanStd:
    def test_mean_std_hand_computed(self):
        mean, std = M.mean_std([1.0, 2.0, 3.0])
        assert mean == 2.0
        assert std == pytest.approx(math.sqrt(2 / 3))

    def test_single_value_zero_std(self):
        assert M.mean_std([5.0]) == (5.0, 0.0)

    def test_empty(self):
        assert M.mean_std([]) == (0.0, 0.0)

    def test_confusion_counts(self):
        counts = M.confusion_counts(["a", "a", "b"], ["a", "b", "b"])
        assert counts[("a", "a")] == 1
        assert counts[("a", "b")] == 1
        assert counts[("b", "b")] == 1
"""M4 unit tests: hand-written Naive Bayes (BoW + Laplace smoothing)."""
import math

import pytest

from data_gen import templates as T
from extract.naive_bayes import (
    RELATION_LABELS,
    NaiveBayes,
    RelationClassifier,
    build_training_samples,
    get_relation_classifier,
)


@pytest.fixture(scope="module")
def classifier():
    return get_relation_classifier()


class TestNaiveBayesMath:
    def test_laplace_hand_computed(self):
        nb = NaiveBayes(alpha=1.0).fit([("وام مسکن", "x"), ("وام خودرو", "y")])
        # vocab = {وام, مسکن, خودرو}; each class: 2 tokens, prior 2/4 smoothed
        scores = nb.predict_log_proba("وام")
        expected = math.log(2 / 4) + math.log((1 + 1) / (2 + 3))
        assert scores["x"] == pytest.approx(expected)
        assert scores["x"] == pytest.approx(scores["y"])

    def test_proba_sums_to_one(self):
        nb = NaiveBayes().fit([("وام مسکن", "x"), ("وام خودرو", "y"), ("مرخصی کارکنان", "z")])
        proba = nb.predict_proba("وام خودرو")
        assert sum(proba.values()) == pytest.approx(1.0)
        assert all(0.0 <= p <= 1.0 for p in proba.values())

    def test_unseen_word_ignored(self):
        nb = NaiveBayes().fit([("وام مسکن", "x"), ("وام خودرو", "y")])
        with_unseen = nb.predict_proba("وام فضاپیما")
        without = nb.predict_proba("وام")
        assert with_unseen == pytest.approx(without)

    def test_empty_text_uses_priors(self):
        nb = NaiveBayes().fit([("وام", "x"), ("وام", "x"), ("مرخصی", "y")])
        label, proba = nb.predict("")
        assert label == "x" and proba > 0.5

    def test_alpha_must_be_positive(self):
        with pytest.raises(ValueError, match="لاپلاس"):
            NaiveBayes(alpha=0.0)

    def test_fit_empty_raises(self):
        with pytest.raises(ValueError, match="خالی"):
            NaiveBayes().fit([])

    def test_predict_before_fit_raises(self):
        with pytest.raises(ValueError, match="آموزش"):
            NaiveBayes().predict("وام")

    def test_smoothing_prevents_zero_probability(self):
        nb = NaiveBayes(alpha=1.0).fit([("وام مسکن", "x")])
        proba = nb.predict_proba("مرخصی")
        assert proba["x"] > 0.0


class TestTrainingCorpus:
    def test_labels_cover_all_relations(self):
        samples = build_training_samples()
        labels = {label for _, label in samples}
        assert labels == set(RELATION_LABELS)

    def test_deterministic(self):
        assert build_training_samples() == build_training_samples()

    def test_all_texts_persian(self):
        samples = build_training_samples()
        assert len(samples) >= 60
        assert all(any("\u0600" <= ch <= "\u06ff" for ch in text)
                   for text, _ in samples)


class TestRelationClassifier:
    @pytest.mark.parametrize("relation,renderer", [
        ("repeal", T.repeal_clause_sentence),
        ("repeal", T.repeal_doc_sentence),
        ("supersede", T.supersede_sentence),
        ("supplement", T.supplement_sentence),
        ("exception", T.exception_sentence),
    ])
    def test_template_relations(self, classifier, relation, renderer):
        ref = T.clause_ref_phrase("بند", "2", "1400/201", "1400/02/02")
        label, proba = classifier.classify(renderer(ref))
        assert label == relation
        assert proba >= 0.5

    def test_amend_template(self, classifier):
        ref = T.clause_ref_phrase("ماده", "1", "1399/118", "1399/06/15")
        sentence = T.amend_sentence(ref, "سقف مرخصی ۳۰ روز است.")
        label, _ = classifier.classify(sentence)
        assert label == "amend"

    def test_plain_body_is_none(self, classifier):
        label, _ = classifier.classify("سقف تسهیلات 500 میلیون ریال برای متقاضیان تعیین می‌شود.")
        assert label == "none"

    def test_implicit_phrase_is_none(self, classifier):
        label, _ = classifier.classify(T.IMPLICIT_PHRASE)
        assert label == "none"

    def test_confidence_range(self, classifier):
        _, proba = classifier.classify("متن نمونه")
        assert 0.0 <= proba <= 1.0

    def test_abstention_threshold(self):
        strict = RelationClassifier(min_confidence=2.0)
        label, _ = strict.classify(T.repeal_clause_sentence(
            T.clause_ref_phrase("بند", "1", "1400/201", "1400/02/02")))
        assert label == "none"

    def test_singleton_cached(self):
        assert get_relation_classifier() is get_relation_classifier()
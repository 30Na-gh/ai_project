"""M4: hand-written Multinomial Naive Bayes (BoW + Laplace smoothing).

Trained on labeled Persian relation sentences (template-rendered plus manual
paraphrases). Pure Python + math; no ML library.
"""
from __future__ import annotations

import math
import random
from collections import Counter
from functools import lru_cache

import config
from extract.preprocess import tokenize

RELATION_LABELS = ("repeal", "amend", "supplement", "exception", "supersede", "none")


class NaiveBayes:
    """Multinomial NB over token counts with Laplace (add-alpha) smoothing."""

    def __init__(self, alpha: float = config.NB_LAPLACE_ALPHA):
        if alpha <= 0:
            raise ValueError("پارامتر هموارسازی لاپلاس باید مثبت باشد")
        self.alpha = alpha
        self.class_counts: Counter[str] = Counter()
        self.class_token_counts: dict[str, Counter[str]] = {}
        self.class_total_tokens: dict[str, int] = {}
        self.vocab: set[str] = set()
        self._fitted = False

    def fit(self, samples: list[tuple[str, str]]) -> "NaiveBayes":
        """samples: list of (text, label) pairs."""
        if not samples:
            raise ValueError("مجموعه آموزش خالی است")
        self.class_counts = Counter()
        self.class_token_counts = {}
        self.class_total_tokens = {}
        self.vocab = set()
        for text, label in samples:
            self.class_counts[label] += 1
            counts = self.class_token_counts.setdefault(label, Counter())
            for token in tokenize(text):
                counts[token] += 1
                self.vocab.add(token)
        self.class_total_tokens = {
            label: sum(counts.values())
            for label, counts in self.class_token_counts.items()
        }
        self._fitted = True
        return self

    def predict_log_proba(self, text: str) -> dict[str, float]:
        if not self._fitted:
            raise ValueError("مدل Naive Bayes هنوز آموزش ندیده است")
        tokens = [t for t in tokenize(text) if t in self.vocab]
        n_docs = sum(self.class_counts.values())
        n_classes = len(self.class_counts)
        v = len(self.vocab)
        scores: dict[str, float] = {}
        for label in self.class_counts:
            prior = math.log(
                (self.class_counts[label] + self.alpha)
                / (n_docs + self.alpha * n_classes)
            )
            denom = self.class_total_tokens[label] + self.alpha * v
            counts = self.class_token_counts[label]
            ll = prior + sum(
                math.log((counts[t] + self.alpha) / denom) for t in tokens
            )
            scores[label] = ll
        return scores

    def predict_proba(self, text: str) -> dict[str, float]:
        scores = self.predict_log_proba(text)
        top = max(scores.values())
        exps = {label: math.exp(s - top) for label, s in scores.items()}
        total = sum(exps.values())
        return {label: e / total for label, e in exps.items()}

    def predict(self, text: str) -> tuple[str, float]:
        proba = self.predict_proba(text)
        label = max(proba, key=proba.get)
        return label, proba[label]


def build_training_samples() -> list[tuple[str, str]]:
    """Deterministic labeled corpus: generator templates + manual paraphrases."""
    from data_gen import templates as T

    rng = random.Random(config.SEED)
    samples: list[tuple[str, str]] = []
    refs = [
        T.clause_ref_phrase("بند", "1", "1400/201", "1400/02/02"),
        T.clause_ref_phrase("بند", "3", "1399/118", "1399/06/15"),
        T.clause_ref_phrase("ماده", "2", "1401/144", "1401/04/01"),
        T.clause_ref_phrase("تبصره", "1", "1402/109", "1402/01/20"),
        T.doc_ref_phrase("1398/102", "1398/03/11"),
        T.doc_ref_phrase("1401/230", "1401/09/05"),
    ]
    renderers = {
        "repeal": [T.repeal_clause_sentence, T.repeal_doc_sentence],
        "amend": [lambda r: T.amend_sentence(r, T.render_body(rng, T.TOPICS[0]))],
        "supersede": [T.supersede_sentence],
        "supplement": [T.supplement_sentence],
        "exception": [T.exception_sentence],
    }
    for label, funcs in renderers.items():
        for ref in refs:
            for func in funcs:
                samples.append((func(ref), label))

    manual_variants: dict[str, list[str]] = {
        "repeal": [
            "مفاد بند ۲ بخشنامه شماره ۱۴۰۰/۲۰۱ مورخ ۱۴۰۰/۰۲/۰۲ لغو و بلااثر اعلام می‌گردد.",
            "بخشنامه شماره ۱۳۹۹/۱۱۸ مورخ ۱۳۹۹/۰۶/۱۵ به‌طور کامل نسخ می‌شود.",
            "مقررات مذکور منسوخ است و اعتبار خود را از دست می‌دهد.",
            "این مقررہ ملغی الاثر می‌باشد.",
        ],
        "amend": [
            "بند ۲ بخشنامه شماره ۱۴۰۰/۲۰۱ مورخ ۱۴۰۰/۰۲/۰۲ با متن جدید اصلاح می‌گردد.",
            "اصلاحیه ماده ۱ بخشنامه شماره ۱۴۰۱/۱۴۴ مورخ ۱۴۰۱/۰۴/۰۱ به شرح ذیل ابلاغ می‌شود.",
            "عبارت مذکور در تبصره ۱ بخشنامه شماره ۱۴۰۲/۱۰۹ مورخ ۱۴۰۲/۰۱/۲۰ تصحیح می‌شود.",
            "متن بند ۳ بخشنامه شماره ۱۳۹۹/۱۱۸ مورخ ۱۳۹۹/۰۶/۱۵ به شرح زیر تغییر می‌یابد: «متن جدید»",
        ],
        "supplement": [
            "مفاد این بند به بخشنامه شماره ۱۴۰۱/۲۳۰ مورخ ۱۴۰۱/۰۹/۰۵ الحاق می‌گردد.",
            "این مقرره به‌عنوان متمم بند ۱ بخشنامه شماره ۱۴۰۰/۲۰۱ مورخ ۱۴۰۰/۰۲/۰۲ اضافه می‌شود.",
            "الحاقیه ذیل بدون تغییر اعتبار مقررات قبلی به آن افزوده می‌شود.",
        ],
        "exception": [
            "بند ۲ بخشنامه شماره ۱۴۰۰/۲۰۱ مورخ ۱۴۰۰/۰۲/۰۲ از شمول این لغو خارج است.",
            "موارد ذکرشده در تبصره ۱ بخشنامه شماره ۱۴۰۲/۱۰۹ مورخ ۱۴۰۲/۰۱/۲۰ مستثنا می‌باشند.",
            "این بند استثنا بوده و همچنان به قوت خود باقی است.",
        ],
        "supersede": [
            "این بخشنامه جایگزین بخشنامه شماره ۱۳۹۸/۱۰۲ مورخ ۱۳۹۸/۰۳/۱۱ می‌شود.",
            "متن حاضر به‌طور کامل جایگزین مقررات قبلی در ماده ۲ بخشنامه شماره ۱۴۰۱/۱۴۴ مورخ ۱۴۰۱/۰۴/۰۱ می‌گردد.",
            "مقررات جدید جایگزین ضوابط پیشین شده و متن قبلی را نسخ می‌کند.",
        ],
    }
    for label, sentences in manual_variants.items():
        samples.extend((s, label) for s in sentences)

    # "none": ordinary clause bodies without any reference relation.
    for topic in T.TOPICS:
        for body in topic["bodies"]:
            samples.append((body.format(**T.render_params(rng)), "none"))
    samples.extend([
        ("کلیه مقررات مغایر با این بخشنامه ملغی است.", "none"),
        ("مقررات مغایر با این دستورالعمل ملغی الاثر خواهد بود.", "none"),
        ("ضوابط مغایر با این آیین‌نامه لغو می‌گردد.", "none"),
        ("کلیه بخشنامه‌های مغایر با این مصوبه ملغی است.", "none"),
        ("این بخشنامه از تاریخ ابلاغ لازم‌الاجرا است.", "none"),
        ("مسئولیت حسن اجرای این دستورالعمل بر عهده مدیرکل است.", "none"),
    ])
    return samples


class RelationClassifier:
    """NB wrapper with an abstention threshold (low confidence -> none)."""

    def __init__(self, alpha: float = config.NB_LAPLACE_ALPHA,
                 min_confidence: float = config.NB_MIN_CONFIDENCE):
        self.min_confidence = min_confidence
        self.nb = NaiveBayes(alpha=alpha).fit(build_training_samples())

    def classify(self, sentence: str) -> tuple[str, float]:
        label, proba = self.nb.predict(sentence)
        if label != "none" and proba < self.min_confidence:
            return "none", proba
        return label, proba


@lru_cache(maxsize=1)
def get_relation_classifier() -> RelationClassifier:
    return RelationClassifier()


__all__ = [
    "NaiveBayes", "RelationClassifier", "RELATION_LABELS",
    "build_training_samples", "get_relation_classifier",
]
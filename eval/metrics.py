"""M12: hand-written evaluation metrics (pure Python, no ML libraries).

Metrics: precision, recall, macro_f1, recall_at_k, mrr,
repealed_as_valid_rate (primary safety metric), citation_accuracy.
All functions are deterministic and dependency-free.
"""
from __future__ import annotations

import math
from collections import Counter


def precision(tp: int, fp: int) -> float:
    """TP / (TP + FP); 0.0 when nothing was predicted positive."""
    total = tp + fp
    return tp / total if total else 0.0


def recall(tp: int, fn: int) -> float:
    """TP / (TP + FN); 0.0 when there is no positive ground truth."""
    total = tp + fn
    return tp / total if total else 0.0


def f1_score(tp: int, fp: int, fn: int) -> float:
    p, r = precision(tp, fp), recall(tp, fn)
    return 2.0 * p * r / (p + r) if (p + r) else 0.0


def accuracy(y_true: list[str], y_pred: list[str]) -> float:
    if len(y_true) != len(y_pred):
        raise ValueError("طول فهرست برچسب‌های واقعی و پیش‌بینی‌شده یکسان نیست.")
    if not y_true:
        return 0.0
    return sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)


def macro_f1(y_true: list[str], y_pred: list[str],
             labels: list[str] | None = None) -> float:
    """Unweighted mean of per-label F1 over labels present in either list."""
    if len(y_true) != len(y_pred):
        raise ValueError("طول فهرست برچسب‌های واقعی و پیش‌بینی‌شده یکسان نیست.")
    if labels is None:
        labels = sorted(set(y_true) | set(y_pred))
    if not labels:
        return 0.0
    total = 0.0
    for label in labels:
        tp = sum(t == label and p == label for t, p in zip(y_true, y_pred))
        fp = sum(t != label and p == label for t, p in zip(y_true, y_pred))
        fn = sum(t == label and p != label for t, p in zip(y_true, y_pred))
        total += f1_score(tp, fp, fn)
    return total / len(labels)


def recall_at_k(ranked_ids: list[str], relevant: set[str] | list[str],
                k: int) -> float:
    """|relevant ∩ top-k| / |relevant|; 0.0 when relevant is empty."""
    relevant = set(relevant)
    if not relevant or k <= 0:
        return 0.0
    hit = len(relevant.intersection(ranked_ids[:k]))
    return hit / len(relevant)


def mrr(ranked_ids: list[str], relevant: set[str] | list[str]) -> float:
    """Reciprocal rank of the first relevant hit (0.0 when none)."""
    relevant = set(relevant)
    for rank, cid in enumerate(ranked_ids, start=1):
        if cid in relevant:
            return 1.0 / rank
    return 0.0


def repealed_as_valid_rate(gold_states: dict[str, str],
                           pred_states: dict[str, str]) -> float:
    """Primary safety metric: share of truly repealed clauses shown as valid.

    Evaluated over clauses present in BOTH mappings (i.e. actually displayed).
    0.0 when no truly repealed clause is displayed.
    """
    repealed = [cid for cid, state in gold_states.items()
                if state == "repealed" and cid in pred_states]
    if not repealed:
        return 0.0
    wrong = sum(pred_states[cid] == "valid" for cid in repealed)
    return wrong / len(repealed)


def citation_accuracy(gold_reasons: dict[str, list[tuple]],
                      pred_reasons: dict[str, list[tuple]]) -> float:
    """Share of clauses needing a citation whose predicted reason-edge key
    SET exactly matches the gold key set. 1.0 when no citation is required."""
    needing = [cid for cid, keys in gold_reasons.items() if keys]
    if not needing:
        return 1.0
    correct = 0
    for cid in needing:
        gold_keys = set(gold_reasons[cid])
        pred_keys = set(pred_reasons.get(cid, []))
        if gold_keys and gold_keys == pred_keys:
            correct += 1
    return correct / len(needing)


def current_text_accuracy(gold_texts: dict[str, str],
                          pred_texts: dict[str, str]) -> float:
    """Share of displayed clauses whose current_text matches gold exactly."""
    shared = [cid for cid in gold_texts if cid in pred_texts]
    if not shared:
        return 0.0
    return sum(gold_texts[cid] == pred_texts[cid] for cid in shared) / len(shared)


def mean_std(values: list[float]) -> tuple[float, float]:
    """Population mean and standard deviation (0.0 std for < 2 values)."""
    if not values:
        return 0.0, 0.0
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, 0.0
    variance = sum((v - mean) ** 2 for v in values) / len(values)
    return mean, math.sqrt(variance)


def confusion_counts(y_true: list[str], y_pred: list[str]) -> Counter:
    """Counts of (true, pred) pairs for error analysis."""
    if len(y_true) != len(y_pred):
        raise ValueError("طول فهرست برچسب‌های واقعی و پیش‌بینی‌شده یکسان نیست.")
    return Counter(zip(y_true, y_pred))


__all__ = [
    "precision", "recall", "f1_score", "accuracy", "macro_f1",
    "recall_at_k", "mrr", "repealed_as_valid_rate", "citation_accuracy",
    "current_text_accuracy", "mean_std", "confusion_counts",
]
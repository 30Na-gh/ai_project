"""M12: real experiment runner for E1-E6 (multi-seed, mean & std).

Executes the actual hand-written core modules (no fabricated numbers):
  E1  Relation extraction: Regex / Naive Bayes / Regex+NB / LLM (cached/available)
  E2  Retrieval: TF-IDF / BM25 / LSA / Embedding / RRF + M10 threshold calibration
  E3  Graph expansion: none / one_hop / BFS / DFS / bidirectional / Best-First
  E4  Status inference: Forward / Backward / Greedy / CSP / A* + scaling
  E4T BM25 weight tuning (M15): Genetic Algorithm vs Hill Climbing vs default
  E5  End-to-end: BM25 only / BM25+Greedy / Full System (no-LLM)
  E6  With-LLM vs Without-LLM + ablation (expansion / temporal / partial amend)

Outputs real CSV tables, matplotlib PNG charts, threshold calibration and
>= 10 categorized real error cases into eval/results/.

Run:  python -m eval.run_experiments   (or: python eval/run_experiments.py)
"""
from __future__ import annotations

import csv
import json
import random
import sys
import time
import tracemalloc
from collections import defaultdict
from pathlib import Path

if __package__ in (None, ""):  # direct script execution
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")  # headless / offline rendering
import matplotlib.pyplot as plt

import config
from api.services import induced_subgraph, validity_closure
from data_gen import templates as T
from data_gen.generator import build_dataset
from eval import metrics as M
from extract.extractor import extract_edges
from extract.llm_extractor import extract_llm
from extract.regex_extractor import ReferenceRegistry
from graph.expander import Expander
from graph.ref_graph import STATE_CHANGING, Graph
from inference.engine import infer
from inference.optional.genetic import tune_bm25_ga, tune_bm25_hill_climb
from retrieval.index import RetrievalIndex
from schema import Edge, Status, jalali_le

logger = config.get_logger(__name__)

SEEDS = (config.SEED, config.SEED + 1000, config.SEED + 2000)
AS_OF = config.DEFAULT_AS_OF
K = 10

# Valid Persian queries unrelated to the corpus (negative calibration set).
NEGATIVE_QUERIES = (
    "فضاپیما کهکشان راه شیری",
    "تاریخچه امپراتوری روم باستان",
    "آموزش شنا برای کودکان",
    "قوانین فوتبال در جام جهانی",
    "دستور پخت قورمه سبزی خانگی",
)

_DATA_CACHE: dict[tuple[str, int], dict] = {}


def get_data(name: str, seed: int) -> dict:
    """Disk dataset for the master seed; freshly generated for other seeds."""
    key = (name, seed)
    if key not in _DATA_CACHE:
        if seed == config.SEED and name in config.DATASET_DIRS:
            directory = config.DATASET_DIRS[name]
            data = {}
            for field, filename in (
                ("clauses", config.CLAUSES_FILE), ("edges", config.EDGES_FILE),
                ("gold", config.GOLD_FILE), ("queries", config.QUERIES_FILE),
            ):
                with open(directory / filename, encoding="utf-8") as fh:
                    data[field] = json.load(fh)
            _DATA_CACHE[key] = data
        else:
            _DATA_CACHE[key] = build_dataset(name, seed)
    return _DATA_CACHE[key]


def graph_of(data: dict) -> Graph:
    graph = Graph()
    graph.add_document(data["clauses"], data["edges"])
    return graph


def gold_reason_keys(entry: dict) -> list[tuple]:
    return [(e["source"], e["target"], e["relation_type"],
             e["effective_date"] or e["date"])
            for e in entry.get("reason_edges", [])]


# ---------------------------------------------------------------------------
# Error-case collection (real failures only, categorized)
# ---------------------------------------------------------------------------
class ErrorCollector:
    def __init__(self, per_category: int = 8):
        self.per_category = per_category
        self.cases: list[dict] = []
        self._seen: set[tuple] = set()
        self._counts: dict[str, int] = defaultdict(int)

    def add(self, experiment: str, category: str, dataset: str, seed: int,
            root_cause_en: str, root_cause_fa: str,
            clause_id: str | None = None, query_id: str | None = None,
            gold_state: str | None = None, predicted_state: str | None = None,
            detail: str = "") -> None:
        key = (experiment, category, clause_id, query_id)
        if key in self._seen or self._counts[category] >= self.per_category:
            return
        self._seen.add(key)
        self._counts[category] += 1
        self.cases.append({
            "case_id": f"ERR-{len(self.cases) + 1:03d}",
            "experiment": experiment, "category": category,
            "dataset": dataset, "seed": seed,
            "clause_id": clause_id, "query_id": query_id,
            "gold_state": gold_state, "predicted_state": predicted_state,
            "detail": detail,
            "root_cause_en": root_cause_en, "root_cause_fa": root_cause_fa,
        })

    def report(self) -> dict:
        return {
            "seeds": list(SEEDS),
            "total_cases": len(self.cases),
            "categories": dict(sorted(self._counts.items())),
            "cases": self.cases,
        }


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------
def write_csv(results_dir: Path, name: str, rows: list[dict]) -> Path:
    path = results_dir / f"{name}.csv"
    columns = list(rows[0].keys()) if rows else []
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    return path


def grouped_bars(path: Path, title: str, categories: list[str],
                 series: dict[str, list[float]], ylabel: str,
                 errors: dict[str, list[float]] | None = None) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.8 / max(len(series), 1)
    for i, (label, values) in enumerate(series.items()):
        offsets = [x + i * width - 0.4 + width / 2 for x in range(len(categories))]
        err = errors.get(label) if errors else None
        ax.bar(offsets, values, width, label=label, yerr=err, capsize=3)
    ax.set_xticks(range(len(categories)))
    ax.set_xticklabels(categories, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
# E1: relation extraction
# ---------------------------------------------------------------------------
def run_e1(seeds: tuple[int, ...], collector: ErrorCollector) -> list[dict]:
    rows: list[dict] = []
    for seed in seeds:
        data = get_data("small", seed)
        clauses = data["clauses"]
        clause_ids = {c["clause_id"] for c in clauses}
        doc_ids = {c["doc_id"] for c in clauses}
        truth = data["edges"]
        resolvable = [e for e in truth
                      if (e["target"] in clause_ids or e["target"] in doc_ids)
                      and (e["effective_date"] or e["date"]) == e["date"]]
        truth_pairs: dict[tuple, str] = {}
        for e in resolvable:
            truth_pairs.setdefault((e["source"], e["target"]), e["relation_type"])
        truth_triples = {(e["source"], e["target"], e["relation_type"])
                         for e in resolvable}
        for mode in ("regex", "nb", "regex_nb", "llm"):
            started = time.perf_counter()
            if mode == "llm":
                registry = ReferenceRegistry(clauses)
                pred, status = extract_llm(clauses, registry=registry)
                runtime_ms = (time.perf_counter() - started) * 1000.0
                malformed = status["malformed"]
                available = (not status["offline"]) or status["cache_hits"] > 0
                coverage = status["cache_hits"] / len(clauses) if clauses else 0.0
            else:
                pred = extract_edges(clauses, mode=mode)
                runtime_ms = (time.perf_counter() - started) * 1000.0
                malformed, available, coverage = 0, True, 1.0
            pred_triples = {(e.source, e.target, e.relation_type) for e in pred}
            tp = len(pred_triples & truth_triples)
            fp = len(pred_triples - truth_triples)
            fn = len(truth_triples - pred_triples)
            pred_pairs: dict[tuple, str] = {}
            for e in pred:
                pred_pairs.setdefault((e.source, e.target), e.relation_type)
            pairs = sorted(set(truth_pairs) | set(pred_pairs))
            y_true = [truth_pairs.get(p, "none") for p in pairs]
            y_pred = [pred_pairs.get(p, "none") for p in pairs]
            resolved_pred = [e for e in pred if not e.target.startswith("missing:")]
            target_acc = (sum((e.source, e.target) in truth_pairs
                              for e in resolved_pred) / len(resolved_pred)
                          if resolved_pred else 0.0)
            rows.append({
                "experiment": "E1", "dataset": "small", "seed": seed,
                "method": mode, "available": int(available),
                "cache_coverage": round(coverage, 4),
                "edge_precision": round(M.precision(tp, fp), 4),
                "edge_recall": round(M.recall(tp, fn), 4),
                "edge_f1": round(M.f1_score(tp, fp, fn), 4),
                "relation_macro_f1": round(M.macro_f1(y_true, y_pred), 4),
                "target_accuracy": round(target_acc, 4),
                "runtime_ms": round(runtime_ms, 2),
                "malformed_rate": round(malformed / len(clauses), 4) if clauses else 0.0,
            })
            # -- real error cases -------------------------------------------
            for e in truth:
                if e["target"] not in clause_ids and e["target"] not in doc_ids:
                    collector.add(
                        "E1", "extraction_dangling_target", "small", seed,
                        "S9 synthetic dangling reference cannot be resolved from text",
                        "ارجاع ساختگی S9 به سند موجود نیست؛ از متن قابل بازیابی نیست "
                        "و با نشانگر missing ثبت می‌شود.",
                        clause_id=e["source"], gold_state="valid",
                        detail=f"gold target={e['target']}")
                elif (e["effective_date"] or e["date"]) != e["date"]:
                    collector.add(
                        "E1", "extraction_future_effective_date", "small", seed,
                        "S11 future effective_date is not stated in clause text; "
                        "extractor emits issue date (temporal semantics live in M8)",
                        "تاریخ اجرای آینده در متن بند ذکر نشده است؛ استخراج‌گر تاریخ "
                        "صدور را ثبت می‌کند و معناشناسی زمانی بر عهده لایه استنتاج است.",
                        clause_id=e["source"],
                        detail=f"gold effective={e['effective_date']} vs issue={e['date']}")
            for clause in clauses:
                if T.IMPLICIT_PHRASE in clause["text"]:
                    collector.add(
                        "E1", "implicit_reference_unresolved", "small", seed,
                        "S12 implicit conflicting-regulations phrase yields no explicit "
                        "edge by design (LLM/semantic mode; LLM offline here)",
                        "عبارت ضمنی «کلیه مقررات مغایر ملغی است» ارجاع صریح ندارد؛ "
                        "طبق طراحی تنها در حالت LLM/معنایی بررسی می‌شود.",
                        clause_id=clause["clause_id"], gold_state="valid")
            if mode in ("nb", "regex_nb"):
                for e in pred:
                    pair = (e.source, e.target)
                    if (pair in truth_pairs
                            and truth_pairs[pair] != e.relation_type):
                        collector.add(
                            "E1", "relation_misclassification", "small", seed,
                            f"{mode} classifier assigned wrong relation label",
                            f"برچسب رابطه در حالت {mode} اشتباه تشخیص داده شد.",
                            clause_id=e.source,
                            detail=f"gold={truth_pairs[pair]} pred={e.relation_type}")
    return rows


# ---------------------------------------------------------------------------
# E2: retrieval + M10 threshold calibration
# ---------------------------------------------------------------------------
def _calibrate_threshold(positive: list[float], negative: list[float]) -> float:
    """Maximize Youden's J (TPR - FPR) over midpoint candidates."""
    scores = sorted(set(positive) | set(negative))
    candidates = [0.0] + [(a + b) / 2.0 for a, b in zip(scores, scores[1:])]
    best, best_key = 0.0, None
    for t in candidates:
        tpr = sum(s >= t for s in positive) / len(positive) if positive else 0.0
        fpr = sum(s >= t for s in negative) / len(negative) if negative else 0.0
        key = (tpr - fpr, tpr, -t)
        if best_key is None or key > best_key:
            best, best_key = t, key
    return round(best, 6)


def run_e2(seeds: tuple[int, ...], collector: ErrorCollector,
           results_dir: Path) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    calibration: dict[str, dict[str, list[float]]] = {
        method: {"positive": [], "negative": []}
        for method in config.RETRIEVAL_METHODS
    }
    entries = [("small", s) for s in seeds] + [("medium", config.SEED)]
    for name, seed in entries:
        data = get_data(name, seed)
        started = time.perf_counter()
        index = RetrievalIndex(data["clauses"])
        build_ms = (time.perf_counter() - started) * 1000.0
        queries = data["queries"]
        for method in config.RETRIEVAL_METHODS:
            r1, r5, r10, mrrs, times = [], [], [], [], []
            fallback = False
            for q in queries:
                started = time.perf_counter()
                hits = index.search(q["text"], K, method)
                times.append((time.perf_counter() - started) * 1000.0)
                if index.last_status.get(method):
                    fallback = True
                ranked = [cid for cid, _ in hits]
                relevant = set(q["relevant_clause_ids"])
                r1.append(M.recall_at_k(ranked, relevant, 1))
                r5.append(M.recall_at_k(ranked, relevant, 5))
                r10.append(M.recall_at_k(ranked, relevant, 10))
                mrrs.append(M.mrr(ranked, relevant))
                if hits:
                    calibration[method]["positive"].append(max(s for _, s in hits))
                if r10[-1] < 1.0:
                    missed = sorted(relevant - set(ranked))
                    collector.add(
                        "E2", "retrieval_rank_miss", name, seed,
                        "relevant clause ranked outside top-10 (same-topic distractors)",
                        "بند مرتبط بیرون از ۱۰ نتیجه نخست قرار گرفت "
                        "(اسناد هم‌موضوع distracting).",
                        query_id=q["query_id"],
                        detail=f"missed={missed[:3]} method={method}")
            for nq in NEGATIVE_QUERIES:
                hits = index.search(nq, K, method)
                calibration[method]["negative"].append(
                    max((s for _, s in hits), default=0.0))
            rows.append({
                "experiment": "E2", "dataset": name, "seed": seed,
                "method": method, "fallback_used": int(fallback),
                "recall_at_1": round(M.mean_std(r1)[0], 4),
                "recall_at_5": round(M.mean_std(r5)[0], 4),
                "recall_at_10": round(M.mean_std(r10)[0], 4),
                "mrr": round(M.mean_std(mrrs)[0], 4),
                "query_runtime_ms": round(M.mean_std(times)[0], 3),
                "index_build_ms": round(build_ms, 2),
            })
    thresholds = {
        method: _calibrate_threshold(scores["positive"], scores["negative"])
        for method, scores in calibration.items()
    }
    calib_rows = []
    for method, scores in calibration.items():
        pos_mean, pos_std = M.mean_std(scores["positive"])
        neg_mean, neg_std = M.mean_std(scores["negative"])
        calib_rows.append({
            "method": method,
            "positive_max_score_mean": round(pos_mean, 4),
            "positive_max_score_std": round(pos_std, 4),
            "negative_max_score_mean": round(neg_mean, 4),
            "negative_max_score_std": round(neg_std, 4),
            "calibrated_threshold": thresholds[method],
            "previous_threshold": config.SIMILARITY_THRESHOLDS[method],
        })
    write_csv(results_dir, "e2_threshold_calibration", calib_rows)
    with open(results_dir / "e2_threshold_calibration.json", "w",
              encoding="utf-8") as fh:
        json.dump({"thresholds": thresholds,
                   "negative_queries": list(NEGATIVE_QUERIES),
                   "method": "Youden's J (TPR-FPR) over midpoint candidates"},
                  fh, ensure_ascii=False, indent=1)
    return rows, thresholds


# ---------------------------------------------------------------------------
# E3: graph expansion
# ---------------------------------------------------------------------------
def run_e3(seeds: tuple[int, ...], collector: ErrorCollector) -> list[dict]:
    rows: list[dict] = []
    entries = [("small", s) for s in seeds] + [("medium", config.SEED)]
    for name, seed in entries:
        data = get_data(name, seed)
        graph = graph_of(data)
        index = RetrievalIndex(data["clauses"])
        expander = Expander(graph)
        per_strategy: dict[str, dict[str, list]] = {
            s: {"recall": [], "visited": [], "ms": [], "safety": []}
            for s in config.EXPANSION_STRATEGIES
        }
        for q in data["queries"]:
            hits = index.search(q["text"], K, "bm25")
            seed_ids = [cid for cid, _ in hits]
            required: set[str] = set()
            for cid in seed_ids:
                for e in graph.in_edges.get(cid, []):
                    if (e.relation_type in STATE_CHANGING
                            and jalali_le(e.effective_date or e.date, AS_OF)):
                        required.add(e.source)
            for strategy in config.EXPANSION_STRATEGIES:
                ids, met = expander.expand(seed_ids, strategy, as_of=AS_OF)
                rec = (len(required & ids) / len(required)) if required else 1.0
                bucket = per_strategy[strategy]
                bucket["recall"].append(rec)
                bucket["visited"].append(met["visited_count"])
                bucket["ms"].append(met["elapsed_ms"])
                bucket["safety"].append(met["safety_count"])
                if rec < 1.0:
                    collector.add(
                        "E3", "expansion_missed_repealer", name, seed,
                        f"strategy {strategy} missed an active repealing clause",
                        f"راهبرد {strategy} یک بند لغوکننده فعال را پوشش نداد.",
                        query_id=q["query_id"],
                        detail=f"missed={sorted(required - ids)[:3]}")
        for strategy, bucket in per_strategy.items():
            rows.append({
                "experiment": "E3", "dataset": name, "seed": seed,
                "strategy": strategy,
                "repealing_recall": round(M.mean_std(bucket["recall"])[0], 4),
                "visited_nodes_mean": round(M.mean_std(bucket["visited"])[0], 2),
                "safety_nodes_mean": round(M.mean_std(bucket["safety"])[0], 2),
                "elapsed_ms_mean": round(M.mean_std(bucket["ms"])[0], 3),
            })
    return rows


# ---------------------------------------------------------------------------
# E4: status inference + scaling + optimality assertion
# ---------------------------------------------------------------------------
E4_METHODS = ("forward", "backward", "greedy", "csp", "astar")
E4_OPTIMAL_METHODS = ("forward", "backward", "csp")


def run_e4(seeds: tuple[int, ...], collector: ErrorCollector,
           entries: list[tuple[str, int]] | None = None) -> list[dict]:
    rows: list[dict] = []
    if entries is None:
        entries = ([("small", s) for s in seeds]
                   + [("medium", config.SEED), ("large", config.SEED)])
    for name, seed in entries:
        data = get_data(name, seed)
        graph = graph_of(data)
        gold = data["gold"]
        clause_ids = sorted(graph.clauses)
        y_true = [gold[cid]["state"] for cid in clause_ids]
        for method in E4_METHODS:
            started = time.perf_counter()
            statuses = infer(graph, method, as_of=AS_OF)
            runtime_ms = (time.perf_counter() - started) * 1000.0
            y_pred = [statuses[cid].state for cid in clause_ids]
            f1 = M.macro_f1(y_true, y_pred)
            if method in E4_OPTIMAL_METHODS and f1 != 1.0:
                raise RuntimeError(
                    f"بهینگی نقض شد: روش {method} روی {name} (seed={seed}) "
                    f"به F1=1.0 نرسید (F1={f1:.4f}).")
            gold_states = {cid: gold[cid]["state"] for cid in clause_ids}
            pred_states = {cid: statuses[cid].state for cid in clause_ids}
            rows.append({
                "experiment": "E4", "dataset": name, "seed": seed,
                "method": method, "n_clauses": len(clause_ids),
                "accuracy": round(M.accuracy(y_true, y_pred), 4),
                "macro_f1": round(f1, 4),
                "repealed_as_valid_rate": round(
                    M.repealed_as_valid_rate(gold_states, pred_states), 4),
                "runtime_ms": round(runtime_ms, 2),
            })
            if method in ("greedy", "astar"):
                for cid, true_state in zip(clause_ids, y_true):
                    pred_state = statuses[cid].state
                    if pred_state == true_state:
                        continue
                    tag = gold[cid].get("scenario_tag") or "none"
                    suffix = {
                        "S8": "same_date_conflict",
                        "S10": "cycle_blindness",
                        "S6": "cascade_miss",
                        "S5": "amendment_chain_error",
                    }.get(tag, "other_state_error")
                    cause_en = {
                        "greedy": f"Greedy newest-date-wins ignores {tag or 'global'} semantics",
                        "astar": f"A* cheapest-chain rule ignores {tag or 'global'} semantics",
                    }[method]
                    cause_fa = {
                        "greedy":
                            f"روش حریصانه (جدیدترین تاریخ) معناشناسی {tag or 'کلی'} را "
                            "در نظر نمی‌گیرد: بدون تشخیص حلقه/تعارض/آبشار تبصره.",
                        "astar":
                            f"روش A* (ارزان‌ترین زنجیره ارجاع) معناشناسی {tag or 'کلی'} را "
                            "در نظر نمی‌گیرد: بدون تشخیص حلقه/تعارض/آبشار تبصره.",
                    }[method]
                    collector.add(
                        "E4", f"{method}_{suffix}", name, seed,
                        cause_en, cause_fa,
                        clause_id=cid, gold_state=true_state,
                        predicted_state=pred_state, detail=f"scenario={tag}")
    return rows


# ---------------------------------------------------------------------------
# E4T (M15): BM25 weight tuning — Genetic Algorithm vs Hill Climbing vs default
# ---------------------------------------------------------------------------
def run_e4_tuning(seeds: tuple[int, ...], collector: ErrorCollector) -> list[dict]:
    rows: list[dict] = []
    for seed in seeds:
        data = get_data("small", seed)
        index = RetrievalIndex(data["clauses"])
        queries = data["queries"]
        default_mrr, default_recall = _query_metrics_default(index, queries)
        rows.append({
            "experiment": "E4T", "dataset": "small", "seed": seed,
            "method": "default",
            "k1": round(config.BM25_K1, 4), "b": round(config.BM25_B, 4),
            "mrr": round(default_mrr, 4),
            "recall_at_10": round(default_recall, 4),
            "baseline_mrr": round(default_mrr, 4),
            "baseline_recall_at_10": round(default_recall, 4),
            "evaluations": 0, "runtime_ms": 0.0,
        })
        for tuner, method in ((tune_bm25_ga, "ga"),
                              (tune_bm25_hill_climb, "hill_climb")):
            result = tuner(index, queries, seed=seed)
            rows.append({
                "experiment": "E4T", "dataset": "small", "seed": seed,
                "method": method,
                "k1": result["k1"], "b": result["b"],
                "mrr": result["mrr"],
                "recall_at_10": result["recall_at_10"],
                "baseline_mrr": result["baseline_mrr"],
                "baseline_recall_at_10": result["baseline_recall_at_10"],
                "evaluations": result["evaluations"],
                "runtime_ms": result["runtime_ms"],
            })
            if result["mrr"] < result["baseline_mrr"]:
                collector.add(
                    "E4T", f"tuning_{method}_regression", "small", seed,
                    f"{method} tuning scored below default BM25 parameters",
                    f"تنظیم {method} امتیازی کمتر از پارامترهای پیش‌فرض BM25 گرفت.",
                    detail=f"mrr={result['mrr']} baseline={result['baseline_mrr']}")
    return rows


def _query_metrics_default(index: RetrievalIndex, queries: list[dict]) -> tuple[float, float]:
    mrr_total, recall_total = 0.0, 0.0
    for q in queries:
        hits = index.search(q["text"], K, "bm25")
        relevant = set(q["relevant_clause_ids"])
        ranked = [cid for cid, _ in hits]
        mrr_total += M.mrr(ranked, relevant)
        recall_total += M.recall_at_k(ranked, relevant, K)
    n = len(queries) or 1
    return mrr_total / n, recall_total / n


# ---------------------------------------------------------------------------
# End-to-end pipeline helpers (E5 / E6)
# ---------------------------------------------------------------------------
def _llm_augment(graph: Graph, sub: Graph, ids: set[str]) -> tuple[Graph, dict]:
    registry = ReferenceRegistry(list(graph.clauses.values()))
    clauses = [sub.clauses[cid] for cid in sorted(ids) if cid in sub.clauses]
    llm_edges, status = extract_llm(clauses, registry=registry)
    known = {e.key() for e in sub.edges}
    doc_ids = {c.doc_id for c in sub.clauses.values()}
    extra = [e for e in llm_edges
             if e.key() not in known and e.source in sub.clauses
             and (e.target in sub.clauses or e.target in doc_ids)]
    if extra:
        rebuilt = Graph()
        rebuilt.add_document(list(sub.clauses.values()), list(sub.edges) + extra)
        sub = rebuilt
    return sub, status


def pipeline_cards(graph: Graph, index: RetrievalIndex, query: str,
                   inference: str = "forward", mode: str = "no_llm",
                   expand: bool = True) -> tuple[list, dict[str, Status], dict | None]:
    hits = index.search(query, K, "bm25")
    seeds = [cid for cid, _ in hits]
    ids = validity_closure(graph, seeds, AS_OF) if expand else set(seeds)
    sub = induced_subgraph(graph, ids)
    llm_status = None
    if mode == "llm":
        sub, llm_status = _llm_augment(graph, sub, ids)
    statuses = infer(sub, inference, as_of=AS_OF)
    cards = {cid: statuses[cid] for cid, _ in hits if cid in statuses}
    return hits, cards, llm_status


def evaluate_cards(gold: dict, cards: dict[str, Status]) -> dict:
    y_true, y_pred = [], []
    gold_states, pred_states = {}, {}
    gold_reasons, pred_reasons = {}, {}
    gold_texts, pred_texts = {}, {}
    for cid, status in cards.items():
        if cid not in gold:
            continue
        entry = gold[cid]
        y_true.append(entry["state"])
        y_pred.append(status.state)
        gold_states[cid], pred_states[cid] = entry["state"], status.state
        gold_reasons[cid] = gold_reason_keys(entry)
        pred_reasons[cid] = [e.key() for e in status.reason_edges]
        gold_texts[cid], pred_texts[cid] = entry["current_text"], status.current_text
    return {
        "n_cards": len(y_true),
        "accuracy": M.accuracy(y_true, y_pred) if y_true else 0.0,
        "macro_f1": M.macro_f1(y_true, y_pred),
        "repealed_as_valid_rate": M.repealed_as_valid_rate(gold_states, pred_states),
        "citation_accuracy": M.citation_accuracy(gold_reasons, pred_reasons),
        "current_text_accuracy": M.current_text_accuracy(gold_texts, pred_texts),
        "y_true": y_true, "y_pred": y_pred,
    }


def ablate_temporal(graph: Graph, seed: int) -> Graph:
    """Minus temporal order: seeded permutation of the effective_date multiset
    across edges (chronology destroyed; dates stay valid Jalali values)."""
    dates = [e.effective_date for e in graph.edges]
    random.Random(seed).shuffle(dates)
    edges = [e.model_copy(update={"effective_date": d})
             for e, d in zip(graph.edges, dates)]
    ablated = Graph()
    ablated.add_document(list(graph.clauses.values()), edges)
    return ablated


def ablate_partial_amendment(graph: Graph) -> Graph:
    """Minus partial amendment: partial-scope amend edges are ignored."""
    edges = [e for e in graph.edges
             if not (e.relation_type == "amend" and e.scope == "partial")]
    ablated = Graph()
    ablated.add_document(list(graph.clauses.values()), edges)
    return ablated


# ---------------------------------------------------------------------------
# E5: end-to-end baselines vs full system (no-LLM)
# ---------------------------------------------------------------------------
def run_e5(seeds: tuple[int, ...], collector: ErrorCollector) -> list[dict]:
    rows: list[dict] = []
    entries = [("small", s) for s in seeds] + [("medium", config.SEED)]
    for name, seed in entries:
        data = get_data(name, seed)
        graph = graph_of(data)
        index = RetrievalIndex(data["clauses"])
        gold = data["gold"]
        pooled = {cfg: {"y_true": [], "y_pred": [], "gs": {}, "ps": {},
                        "gr": {}, "pr": {}, "gt": {}, "pt": {}, "ms": []}
                  for cfg in ("bm25_only", "bm25_greedy", "full_no_llm")}
        r10, mrrs = [], []
        for q in data["queries"]:
            hits = index.search(q["text"], K, "bm25")
            ranked = [cid for cid, _ in hits]
            relevant = set(q["relevant_clause_ids"])
            r10.append(M.recall_at_k(ranked, relevant, K))
            mrrs.append(M.mrr(ranked, relevant))
            for cfg in pooled:
                started = time.perf_counter()
                if cfg == "bm25_only":
                    cards = {cid: Status(state="valid",
                                         current_text=graph.clauses[cid].text)
                             for cid, _ in hits}
                elif cfg == "bm25_greedy":
                    _, cards, _ = pipeline_cards(graph, index, q["text"],
                                                 inference="greedy")
                else:
                    _, cards, _ = pipeline_cards(graph, index, q["text"],
                                                 inference="forward")
                pooled[cfg]["ms"].append((time.perf_counter() - started) * 1000.0)
                ev = evaluate_cards(gold, cards)
                bucket = pooled[cfg]
                bucket["y_true"].extend(ev["y_true"])
                bucket["y_pred"].extend(ev["y_pred"])
                for cid, status in cards.items():
                    if cid not in gold:
                        continue
                    entry = gold[cid]
                    bucket["gs"][cid] = entry["state"]
                    bucket["ps"][cid] = status.state
                    bucket["gr"][cid] = gold_reason_keys(entry)
                    bucket["pr"][cid] = [e.key() for e in status.reason_edges]
                    bucket["gt"][cid] = entry["current_text"]
                    bucket["pt"][cid] = status.current_text
                    if cfg != "full_no_llm" and status.state != entry["state"]:
                        collector.add(
                            "E5", f"e2e_{cfg}_state_error", name, seed,
                            f"{cfg} pipeline produced wrong validity state",
                            f"خط لوله {cfg} وضعیت اعتبار را اشتباه نشان داد.",
                            clause_id=cid, query_id=q["query_id"],
                            gold_state=entry["state"], predicted_state=status.state)
        for cfg, bucket in pooled.items():
            rows.append({
                "experiment": "E5", "dataset": name, "seed": seed, "config": cfg,
                "recall_at_10": round(M.mean_std(r10)[0], 4),
                "mrr": round(M.mean_std(mrrs)[0], 4),
                "accuracy": round(M.accuracy(bucket["y_true"], bucket["y_pred"]), 4),
                "macro_f1": round(M.macro_f1(bucket["y_true"], bucket["y_pred"]), 4),
                "repealed_as_valid_rate": round(
                    M.repealed_as_valid_rate(bucket["gs"], bucket["ps"]), 4),
                "citation_accuracy": round(
                    M.citation_accuracy(bucket["gr"], bucket["pr"]), 4),
                "current_text_accuracy": round(
                    M.current_text_accuracy(bucket["gt"], bucket["pt"]), 4),
                "query_runtime_ms": round(M.mean_std(bucket["ms"])[0], 3),
            })
    return rows


# ---------------------------------------------------------------------------
# E6: with-LLM vs without-LLM + ablation (runtime & memory)
# ---------------------------------------------------------------------------
def run_e6(seeds: tuple[int, ...], collector: ErrorCollector) -> list[dict]:
    rows: list[dict] = []
    entries = [("small", s) for s in seeds] + [("medium", config.SEED)]
    for name, seed in entries:
        data = get_data(name, seed)
        graph = graph_of(data)
        index = RetrievalIndex(data["clauses"])
        gold = data["gold"]
        temporal_graph = ablate_temporal(graph, seed)
        partial_graph = ablate_partial_amendment(graph)
        configs = ("full_no_llm", "full_llm", "minus_expansion",
                   "minus_temporal", "minus_partial_amendment")
        for cfg in configs:
            bucket = {"y_true": [], "y_pred": [], "gs": {}, "ps": {},
                      "gr": {}, "pr": {}, "gt": {}, "pt": {}, "ms": []}
            llm_offline = False
            tracemalloc.start()
            for q in data["queries"]:
                started = time.perf_counter()
                if cfg == "full_no_llm":
                    _, cards, _ = pipeline_cards(graph, index, q["text"])
                elif cfg == "full_llm":
                    _, cards, llm_status = pipeline_cards(
                        graph, index, q["text"], mode="llm")
                    if llm_status and llm_status["offline"]:
                        llm_offline = True
                elif cfg == "minus_expansion":
                    _, cards, _ = pipeline_cards(graph, index, q["text"],
                                                 expand=False)
                elif cfg == "minus_temporal":
                    _, cards, _ = pipeline_cards(temporal_graph, index, q["text"])
                else:
                    _, cards, _ = pipeline_cards(partial_graph, index, q["text"])
                bucket["ms"].append((time.perf_counter() - started) * 1000.0)
                ev = evaluate_cards(gold, cards)
                bucket["y_true"].extend(ev["y_true"])
                bucket["y_pred"].extend(ev["y_pred"])
                for cid, status in cards.items():
                    if cid not in gold:
                        continue
                    entry = gold[cid]
                    bucket["gs"][cid] = entry["state"]
                    bucket["ps"][cid] = status.state
                    bucket["gr"][cid] = gold_reason_keys(entry)
                    bucket["pr"][cid] = [e.key() for e in status.reason_edges]
                    bucket["gt"][cid] = entry["current_text"]
                    bucket["pt"][cid] = status.current_text
                    if cfg.startswith("minus_") and (
                            status.state != entry["state"]
                            or status.current_text != entry["current_text"]):
                        cause_en = {
                            "minus_expansion":
                                "without reverse closure the repealing document "
                                "is absent from the inference subgraph",
                            "minus_temporal":
                                "shuffled effective dates break chronological "
                                "event application and as_of filtering",
                            "minus_partial_amendment":
                                "partial-scope amendments ignored: amended text "
                                "and state are lost",
                        }[cfg]
                        cause_fa = {
                            "minus_expansion":
                                "بدون بستار معکوس، سند لغوکننده در زیرگراف "
                                "استنتاج حاضر نیست و بند منسوخ «معتبر» نمایش داده می‌شود.",
                            "minus_temporal":
                                "درهم‌ریختن تاریخ‌های اجرا، ترتیب زمانی رخدادها و "
                                "صافی as_of را از بین می‌برد.",
                            "minus_partial_amendment":
                                "با نادیده‌گرفتن اصلاح‌های جزئی، وضعیت و متن جاری "
                                "بند اصلاح‌شده از دست می‌رود.",
                        }[cfg]
                        collector.add(
                            "E6", f"ablation_{cfg}", name, seed,
                            cause_en, cause_fa,
                            clause_id=cid, query_id=q["query_id"],
                            gold_state=entry["state"], predicted_state=status.state,
                            detail=f"gold_text_match="
                                   f"{status.current_text == entry['current_text']}")
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            rows.append({
                "experiment": "E6", "dataset": name, "seed": seed, "config": cfg,
                "llm_offline": int(llm_offline),
                "accuracy": round(M.accuracy(bucket["y_true"], bucket["y_pred"]), 4),
                "macro_f1": round(M.macro_f1(bucket["y_true"], bucket["y_pred"]), 4),
                "repealed_as_valid_rate": round(
                    M.repealed_as_valid_rate(bucket["gs"], bucket["ps"]), 4),
                "citation_accuracy": round(
                    M.citation_accuracy(bucket["gr"], bucket["pr"]), 4),
                "current_text_accuracy": round(
                    M.current_text_accuracy(bucket["gt"], bucket["pt"]), 4),
                "query_runtime_ms": round(M.mean_std(bucket["ms"])[0], 3),
                "peak_memory_kb": round(peak / 1024.0, 1),
            })
    return rows


# ---------------------------------------------------------------------------
# Aggregation, charts, error analysis
# ---------------------------------------------------------------------------
METHOD_COLUMN = {"E1": "method", "E2": "method", "E3": "strategy",
                 "E4": "method", "E4T": "method", "E5": "config", "E6": "config"}
SKIP_METRICS = {"seed", "n_clauses", "available", "fallback_used",
                "llm_offline", "cache_coverage", "k1", "b", "evaluations"}


def summarize(all_rows: dict[str, list[dict]]) -> list[dict]:
    summary: list[dict] = []
    for experiment, rows in all_rows.items():
        method_col = METHOD_COLUMN[experiment]
        groups: dict[tuple, list[dict]] = defaultdict(list)
        for row in rows:
            groups[(row["dataset"], row[method_col])].append(row)
        for (dataset, method), group in sorted(groups.items()):
            for metric in group[0]:
                if metric in ("experiment", "dataset", method_col) or metric in SKIP_METRICS:
                    continue
                values = [float(r[metric]) for r in group]
                mean, std = M.mean_std(values)
                summary.append({
                    "experiment": experiment, "dataset": dataset,
                    "method": method, "metric": metric,
                    "mean": round(mean, 4), "std": round(std, 4),
                    "n_seeds": len(values),
                })
    return summary


def _series(rows: list[dict], method_col: str, metric: str,
            methods: list[str], dataset: str | None = None) -> tuple[list, list]:
    values, errors = [], []
    for method in methods:
        selected = [float(r[metric]) for r in rows
                    if r[method_col] == method
                    and (dataset is None or r["dataset"] == dataset)]
        mean, std = M.mean_std(selected)
        values.append(mean)
        errors.append(std)
    return values, errors


def make_charts(results_dir: Path, all_rows: dict[str, list[dict]]) -> None:
    e1 = all_rows["E1"]
    methods = ["regex", "nb", "regex_nb", "llm"]
    f1, f1_err = _series(e1, "method", "edge_f1", methods)
    rel, rel_err = _series(e1, "method", "relation_macro_f1", methods)
    grouped_bars(results_dir / "e1_extraction_f1.png",
                 "E1: Relation Extraction (small, mean over seeds)",
                 methods, {"Edge F1": f1, "Relation Macro-F1": rel},
                 "score", {"Edge F1": f1_err, "Relation Macro-F1": rel_err})

    e2 = all_rows["E2"]
    methods = list(config.RETRIEVAL_METHODS)
    series, errors = {}, {}
    for metric, label in (("recall_at_1", "Recall@1"), ("recall_at_5", "Recall@5"),
                          ("recall_at_10", "Recall@10"), ("mrr", "MRR")):
        values, err = _series(e2, "method", metric, methods, dataset="small")
        series[label], errors[label] = values, err
    grouped_bars(results_dir / "e2_retrieval.png",
                 "E2: Retrieval (small, mean over seeds)", methods, series,
                 "score", errors)

    e3 = all_rows["E3"]
    strategies = list(config.EXPANSION_STRATEGIES)
    rec, _ = _series(e3, "strategy", "repealing_recall", strategies)
    visited, _ = _series(e3, "strategy", "visited_nodes_mean", strategies)
    ms, _ = _series(e3, "strategy", "elapsed_ms_mean", strategies)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(strategies, rec, color="tab:green")
    axes[0].set_title("E3: Repealing-clause Recall (safety closure)")
    axes[0].set_ylim(0, 1.05)
    axes[0].tick_params(axis="x", rotation=25)
    axes[1].bar(strategies, visited, color="tab:blue", label="visited nodes")
    axes[1].set_title("E3: Mean visited nodes / runtime")
    ax2 = axes[1].twinx()
    ax2.plot(strategies, ms, "o-", color="tab:red", label="elapsed ms")
    ax2.set_ylabel("ms")
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(results_dir / "e3_expansion.png", dpi=130)
    plt.close(fig)

    e4 = all_rows["E4"]
    scaling = [r for r in e4 if r["seed"] == config.SEED]
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, color in (("forward", "tab:green"), ("backward", "tab:blue"),
                          ("greedy", "tab:red"), ("csp", "tab:purple"),
                          ("astar", "tab:orange")):
        points = sorted((r["n_clauses"], r["runtime_ms"]) for r in scaling
                        if r["method"] == method)
        ax.plot([p[0] for p in points], [p[1] for p in points], "o-",
                label=method, color=color)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("clause count")
    ax.set_ylabel("inference runtime (ms)")
    ax.set_title("E4: Inference Scaling (100 / 1,000 / 10,000 clauses)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results_dir / "e4_scaling.png", dpi=130)
    plt.close(fig)

    datasets = ["small", "medium", "large"]
    series = {}
    for method in E4_METHODS:
        series[method] = [M.mean_std([float(r["macro_f1"]) for r in e4
                                      if r["method"] == method
                                      and r["dataset"] == d])[0]
                          for d in datasets]
    grouped_bars(results_dir / "e4_status_f1.png",
                 "E4: Status Macro-F1 vs Gold", datasets, series, "Macro-F1")

    e4t = all_rows["E4T"]
    tuning_methods = ["default", "ga", "hill_climb"]
    series, errors = {}, {}
    for metric, label in (("mrr", "MRR"), ("recall_at_10", "Recall@10")):
        values, err = _series(e4t, "method", metric, tuning_methods)
        series[label], errors[label] = values, err
    grouped_bars(results_dir / "e4_ga_tuning.png",
                 "E4T (M15): BM25 Tuning — GA vs Hill Climbing (small)",
                 tuning_methods, series, "score", errors)

    e5 = all_rows["E5"]
    configs = ["bm25_only", "bm25_greedy", "full_no_llm"]
    series, errors = {}, {}
    for metric, label in (("macro_f1", "Status Macro-F1"),
                          ("repealed_as_valid_rate", "Repealed-as-Valid Rate"),
                          ("citation_accuracy", "Citation Accuracy")):
        values, err = _series(e5, "config", metric, configs)
        series[label], errors[label] = values, err
    grouped_bars(results_dir / "e5_end_to_end.png",
                 "E5: End-to-End (mean over datasets/seeds)", configs, series,
                 "score", errors)

    e6 = all_rows["E6"]
    configs = ["full_no_llm", "full_llm", "minus_expansion",
               "minus_temporal", "minus_partial_amendment"]
    series, errors = {}, {}
    for metric, label in (("macro_f1", "Status Macro-F1"),
                          ("repealed_as_valid_rate", "Repealed-as-Valid Rate"),
                          ("current_text_accuracy", "Current-Text Accuracy")):
        values, err = _series(e6, "config", metric, configs)
        series[label], errors[label] = values, err
    grouped_bars(results_dir / "e6_ablation.png",
                 "E6: With/Without-LLM + Ablation", configs, series,
                 "score", errors)
    runtime, _ = _series(e6, "config", "query_runtime_ms", configs)
    memory, _ = _series(e6, "config", "peak_memory_kb", configs)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(configs, runtime, color="tab:blue")
    axes[0].set_title("E6: Mean query runtime (ms)")
    axes[0].tick_params(axis="x", rotation=25)
    axes[1].bar(configs, memory, color="tab:purple")
    axes[1].set_title("E6: Peak traced memory (KB)")
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(results_dir / "e6_runtime_memory.png", dpi=130)
    plt.close(fig)


def write_error_analysis(results_dir: Path, collector: ErrorCollector) -> dict:
    report = collector.report()
    with open(results_dir / "error_analysis.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=1)
    lines = [
        "# تحلیل خطا (Error Analysis)",
        "",
        f"تعداد کل موارد ثبت‌شده: **{report['total_cases']}** "
        f"(حداقل ۱۰ مورد واقعی الزامی است).",
        "",
        "## دسته‌بندی خطاها",
        "",
        "| دسته | تعداد |",
        "| --- | --- |",
    ]
    for category, count in report["categories"].items():
        lines.append(f"| {category} | {count} |")
    lines += ["", "## نمونه‌های واقعی", ""]
    for case in report["cases"]:
        lines += [
            f"### {case['case_id']} — {case['category']}",
            f"- آزمایش: {case['experiment']} | مجموعه‌داده: {case['dataset']} "
            f"| seed: {case['seed']}",
            f"- بند: `{case['clause_id'] or '-'}` | پرس‌وجو: `{case['query_id'] or '-'}`",
            f"- وضعیت واقعی: `{case['gold_state'] or '-'}` | "
            f"پیش‌بینی: `{case['predicted_state'] or '-'}`",
            f"- جزئیات: {case['detail'] or '-'}",
            f"- ریشه خطا: {case['root_cause_fa']}",
            "",
        ]
    with open(results_dir / "error_analysis.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return report


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def run_all(results_dir: Path | str = config.EVAL_RESULTS_DIR,
            seeds: tuple[int, ...] = SEEDS) -> dict:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    collector = ErrorCollector()
    all_rows: dict[str, list[dict]] = {}

    logger.info("E1: استخراج روابط (seeds=%s)", seeds)
    all_rows["E1"] = run_e1(seeds, collector)
    write_csv(results_dir, "e1_extraction", all_rows["E1"])

    logger.info("E2: بازیابی + کالیبراسیون آستانه شباهت")
    e2_rows, thresholds = run_e2(seeds, collector, results_dir)
    all_rows["E2"] = e2_rows
    write_csv(results_dir, "e2_retrieval", e2_rows)

    logger.info("E3: گسترش گراف")
    all_rows["E3"] = run_e3(seeds, collector)
    write_csv(results_dir, "e3_expansion", all_rows["E3"])

    logger.info("E4: استنتاج وضعیت + مقیاس‌پذیری")
    all_rows["E4"] = run_e4(seeds, collector)
    write_csv(results_dir, "e4_inference", all_rows["E4"])
    scaling = [{"n_clauses": r["n_clauses"], "method": r["method"],
                "runtime_ms": r["runtime_ms"]}
               for r in all_rows["E4"] if r["seed"] == config.SEED]
    write_csv(results_dir, "e4_scaling", scaling)

    logger.info("E4T (M15): تنظیم وزن BM25 با الگوریتم ژنتیک و تپه‌نوردی")
    all_rows["E4T"] = run_e4_tuning(seeds, collector)
    write_csv(results_dir, "e4_ga_tuning", all_rows["E4T"])

    logger.info("E5: سرتاسری (پایه‌ها در برابر سامانه کامل)")
    all_rows["E5"] = run_e5(seeds, collector)
    write_csv(results_dir, "e5_end_to_end", all_rows["E5"])

    logger.info("E6: با/بدون LLM + حذف اجزا (Ablation)")
    all_rows["E6"] = run_e6(seeds, collector)
    write_csv(results_dir, "e6_ablation", all_rows["E6"])

    summary = summarize(all_rows)
    write_csv(results_dir, "summary", summary)
    make_charts(results_dir, all_rows)
    report = write_error_analysis(results_dir, collector)
    if report["total_cases"] < 10:
        raise RuntimeError(
            f"تحلیل خطا ناکافی است: {report['total_cases']} مورد (حداقل ۱۰ لازم است).")

    logger.info("آستانه‌های کالیبره‌شده E2: %s", thresholds)
    logger.info("نتایج در %s ذخیره شد (%d مورد خطا).",
                results_dir, report["total_cases"])
    print("آستانه‌های پیشنهادی M10 (از E2):")
    for method, value in thresholds.items():
        print(f"  {method}: {value}")
    print(f"مجموع موارد تحلیل خطا: {report['total_cases']}")
    return {"rows": all_rows, "thresholds": thresholds, "error_report": report}


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    run_all()
"""M12/M13: experiment artifacts, optimality records and runner smoke tests.

The CSV/PNG artifacts are REAL outputs of `python -m eval.run_experiments`
(bundled in eval/results/). These tests verify their presence and integrity.
"""
from __future__ import annotations

import csv
import json

import pytest
from fastapi.testclient import TestClient

import config
from api.app import create_app
from eval import metrics as M
from eval.run_experiments import (ErrorCollector, _calibrate_threshold,
                                  run_e4, write_csv)
from tests.data_utils import has_persian

RESULTS = config.EVAL_RESULTS_DIR

EXPECTED_CSVS = [
    "e1_extraction", "e2_retrieval", "e2_threshold_calibration",
    "e3_expansion", "e4_inference", "e4_scaling", "e4_ga_tuning",
    "e5_end_to_end", "e6_ablation", "summary",
]
EXPECTED_PNGS = [
    "e1_extraction_f1", "e2_retrieval", "e3_expansion", "e4_scaling",
    "e4_status_f1", "e4_ga_tuning", "e5_end_to_end", "e6_ablation",
    "e6_runtime_memory",
]


def read_csv(name: str) -> list[dict]:
    with open(RESULTS / f"{name}.csv", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


class TestArtifacts:
    @pytest.mark.parametrize("name", EXPECTED_CSVS)
    def test_csv_exists_and_nonempty(self, name):
        rows = read_csv(name)
        assert rows, f"{name}.csv must contain real measurement rows"

    @pytest.mark.parametrize("name", EXPECTED_PNGS)
    def test_chart_exists(self, name):
        path = RESULTS / f"{name}.png"
        assert path.is_file() and path.stat().st_size > 5000

    def test_error_analysis_at_least_10_real_cases(self):
        with open(RESULTS / "error_analysis.json", encoding="utf-8") as fh:
            report = json.load(fh)
        assert report["total_cases"] >= 10
        assert len(report["cases"]) == report["total_cases"]
        assert len(report["categories"]) >= 5
        for case in report["cases"]:
            assert case["root_cause_en"] and has_persian(case["root_cause_fa"])
            assert case["experiment"] in ("E1", "E2", "E3", "E4", "E4T", "E5", "E6")

    def test_error_analysis_markdown_summary(self):
        text = (RESULTS / "error_analysis.md").read_text(encoding="utf-8")
        assert has_persian(text) and "ERR-001" in text

    def test_e4_optimality_recorded(self):
        rows = read_csv("e4_inference")
        optimal = [r for r in rows
                   if r["method"] in ("forward", "backward", "csp")]
        assert optimal
        for row in optimal:
            assert float(row["macro_f1"]) == 1.0
            assert float(row["accuracy"]) == 1.0
            assert float(row["repealed_as_valid_rate"]) == 0.0

    def test_e4_includes_optional_competitors(self):
        rows = read_csv("e4_inference")
        methods = {r["method"] for r in rows}
        assert {"forward", "backward", "greedy", "csp", "astar"} <= methods
        astar = [r for r in rows if r["method"] == "astar"]
        assert astar and all(0.0 < float(r["macro_f1"]) < 1.0 for r in astar)

    def test_e4_scaling_covers_three_sizes(self):
        rows = read_csv("e4_scaling")
        sizes = {int(r["n_clauses"]) for r in rows}
        assert sizes == {100, 1000, 10000}
        assert {r["method"] for r in rows} == {
            "forward", "backward", "greedy", "csp", "astar"}

    def test_e4t_tuning_artifact(self):
        rows = read_csv("e4_ga_tuning")
        assert {r["method"] for r in rows} == {"default", "ga", "hill_climb"}
        by_seed = {}
        for row in rows:
            by_seed.setdefault(row["seed"], {})[row["method"]] = row
        for seed, group in by_seed.items():
            baseline = float(group["default"]["mrr"])
            for method in ("ga", "hill_climb"):
                assert float(group[method]["mrr"]) >= baseline
                assert float(group[method]["evaluations"]) > 0

    def test_summary_mean_std_multi_seed(self):
        rows = read_csv("summary")
        assert {"mean", "std", "n_seeds"} <= set(rows[0])
        small_e4 = [r for r in rows if r["experiment"] == "E4"
                    and r["dataset"] == "small" and r["method"] == "forward"]
        assert small_e4 and all(int(r["n_seeds"]) >= 3 for r in small_e4)

    def test_e2_calibration_artifact(self):
        with open(RESULTS / "e2_threshold_calibration.json", encoding="utf-8") as fh:
            payload = json.load(fh)
        assert set(payload["thresholds"]) == set(config.RETRIEVAL_METHODS)
        for value in payload["thresholds"].values():
            assert value > 0.0

    def test_api_eval_results_serves_artifacts(self):
        with TestClient(create_app("small")) as client:
            body = client.get("/eval/results").json()
        names = {t["name"] for t in body["tables"]}
        assert set(EXPECTED_CSVS) <= names
        assert len(body["charts"]) >= len(EXPECTED_PNGS)
        for chart in body["charts"]:
            assert chart["url"].startswith("/eval/files/")
        assert body["error_analysis"]["total_cases"] >= 10
        assert body["message_fa"] is None


class TestRunnerSmoke:
    def test_e4_small_optimality_and_csv(self, tmp_path):
        collector = ErrorCollector()
        rows = run_e4((config.SEED,), collector, entries=[("small", config.SEED)])
        assert len(rows) == 5
        for row in rows:
            if row["method"] in ("forward", "backward", "csp"):
                assert row["macro_f1"] == 1.0
        path = write_csv(tmp_path, "smoke", rows)
        assert path.is_file()

    def test_threshold_calibration_separates(self):
        threshold = _calibrate_threshold([5.0, 6.0, 7.0], [0.0, 0.1, 0.2])
        assert 0.2 < threshold <= 5.0

    def test_threshold_calibration_perfect_scores(self):
        assert _calibrate_threshold([1.0], [0.0]) == 0.5

    def test_metrics_module_pure_python(self):
        assert M.macro_f1(["a"], ["a"]) == 1.0
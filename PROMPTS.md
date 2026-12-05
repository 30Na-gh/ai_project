# Step-by-Step Prompts for Antigravity & Qoder (A/B Comparison Ready)

> **Golden Workflow:**
> 1. Open a **brand new chat/session** for EVERY phase below.
> 2. Paste the exact same prompt into both **Antigravity** and **Qoder** (in two separate folders).
> 3. After each phase finishes, run `./verify_phase.ps1` (Windows) or `./verify_phase.sh` (Linux) and commit with Git (`git add . && git commit -m "phase X"`).

---

## Phase 1 Prompt — Infrastructure, Schema & Data Generator (M0, M1, M2)
```text
Read `AGENTS.md`, `SPEC.md`, and `PROGRESS.md` carefully.
Implement ONLY Phase 1 (M0, M1, M2):
1. Create the full project directory structure from `SPEC.md`, `config.py` (centralized paths, fixed SEED, parameters, logging), `requirements.txt` (pinned allowed packages ONLY — zero forbidden libraries), and `docs/semantics.md` (complete authoritative semantic rules table).
2. Create `schema.py` using Pydantic (`Clause`, `Edge`, `Query`, `Gold`, `Status`) with Jalali date validation and tuple comparison helpers.
3. Implement `data_gen/` in pure Python (`random.Random(SEED)`) generating:
   - `data/small/` (~100 clauses)
   - `data/medium/` (~1,000 clauses with >= 5 samples for EVERY scenario S1 through S14)
   - `data/large/` (~10,000 clauses)
   - `data/manual_20/` (20 manually crafted Persian circulars with independent manual Gold labels)
   - 40 to 60 labeled Persian queries in `queries.json`
   - CRITICAL: `gold.json` MUST be derived directly from the ground-truth generator structure, NEVER from inference code.
4. Run the generator so the actual JSON datasets exist on disk, and write thorough `pytest` unit tests verifying schema validation, dataset sizes, S1–S14 coverage (>=5 each in medium), Jalali date comparisons, and anti-circularity.

Run `pytest -v` until all tests pass, then update `PROGRESS.md`. Do NOT start Phase 2.
```

---

## Phase 2 Prompt — Graph, Core Inference & Explanations (M5, M8, M9)
```text
Read `AGENTS.md`, `SPEC.md`, and `PROGRESS.md` carefully.
Implement ONLY Phase 2 (M5, M8, M9 + S1–S14 tests):
1. `graph/ref_graph.py` (M5): Hand-written `Graph` (`dataclass`, NO `networkx`) with `out_edges` and `in_edges`, UTF-8 JSON load/save, automatic expansion of full-circular repeal (S2) to all clauses of that circular, incremental `add_document()` / `remove_document()`, `validate_health()` (detecting dangling edges S9, cycles S10, invalid dates), and `stats()`.
2. `inference/engine.py` (M8): Hand-written pure Python:
   - Temporal `Forward Chaining` to fixed point (main method)
   - Goal-driven `Backward Chaining` with memoization, active-path cycle detection, and `ProofTree`
   - `Greedy` baseline (newest date wins)
   Enforce EVERY semantic rule from `docs/semantics.md`: `allow_revival=False` default (configurable), S1–S11 (including S6 tabsera cascade & exception, S7 supplement neutrality, S8 same-date mutual repeal -> `unknown`, S10 cycle -> `unknown`, S11 `as_of` filtering, S3/S5 partial & multi-step amendment `current_text` + `version_chain`).
3. `inference/explainer.py` (M9): Implement `explain(status, graph) -> dict` producing clear Persian reason sentences, `version_chain`, and structured JSON for UI.
4. Write unit tests for M5/M9 and a parameterized `pytest` suite covering S1 through S14 on M8, verifying exact `F1 = 1.0` on deterministic Gold scenarios for BOTH Forward Chaining and Backward Chaining.

Run `pytest -v` until 100% pass, then update `PROGRESS.md`. Do NOT start Phase 3.
```

---

## Phase 3 Prompt — Preprocessing, Extraction, Retrieval, Expansion & Validation (M3, M4, M6, M7, M10)
```text
Read `AGENTS.md`, `SPEC.md`, and `PROGRESS.md` carefully.
Implement ONLY Phase 3 (M3, M4, M6, M7, M10):
1. `extract/preprocess.py` (M3): Hand-written Persian normalizer (`ي/ی`, `ك/ک`, Persian/Arabic/Latin digits, ZWNJ, diacritics), tokenizer, manual Persian stop-words list, number & Jalali date normalizer, clause/article/tabsera Regex splitter, optional lightweight stemmer.
2. `extract/` (M4): Unified `extract(doc, mode) -> list[Edge]`:
   - No-LLM default: hand-written Persian Regex extractor + hand-written `Naive Bayes` (BoW + Laplace smoothing) relation classifier.
   - LLM mode (`extract/llm_extractor.py`): local Ollama client supporting >=2 models (e.g. `qwen2.5:7b`, `gemma3:4b`), JSON Schema locked output, Persian few-shot prompt, `temperature=0`, persistent cache in `cache/extract/`, and clean offline/cache fallback if Ollama is unreachable.
   - Hybrid mode merging Regex+NB and LLM with `low_confidence_flag=True` on disagreement.
3. `retrieval/` (M6): Unified `search(query, k, method) -> list[tuple[str, float]]` indexing clause text + parent circular title context (NO `rank_bm25`, NO `scikit-learn`):
   - Hand-written `TF-IDF` (`numpy` + inverted index)
   - Hand-written `BM25` (inverted index, configurable `k1`, `b`)
   - Hand-written `LSA` (`numpy.linalg.svd`)
   - `Embedding` (`sentence-transformers` ONLY for vectors, cached in `cache/embeddings/*.npy`, manual `numpy` cosine similarity, graceful offline fallback)
   - Hand-written `RRF`
   - Must support incremental indexing when a new circular is added.
4. `graph/expander.py` (M7): Hand-written `expand(seeds, strategy, as_of=None, node_budget=None)` supporting `none`, `one_hop`, `bfs` (`deque`), `dfs` (stack), `bidirectional`, `best_first` (`heapq` + score decay), tracking visited nodes & timing, and enforcing full reverse expansion for validity safety (budget pruning only for display ranking).
5. `retrieval/validator.py` (M10): Pydantic + manual validation rejecting empty, too-short, non-Persian, gibberish queries, invalid Jalali dates, and below-threshold similarity matches. Invalid input MUST return empty results and a clear Persian error message.
6. Write comprehensive unit tests for M3, M4, M6, M7, and M10 (including dedicated invalid-input tests).

Run `pytest -v` until 100% pass, then update `PROGRESS.md`. Do NOT start Phase 4.
```

---

## Phase 4 Prompt — Thin FastAPI Layer & Offline RTL Web UI (M16, M11)
```text
Read `AGENTS.md`, `SPEC.md`, and `PROGRESS.md` carefully.
Implement ONLY Phase 4 (M16, M11):
1. `api/` (M16): Thin FastAPI application calling core modules ONLY (no business logic in routes), serving `ui/static/` via `StaticFiles`, with automatic OpenAPI docs:
   - `POST /search` (runs M10 validator first; invalid input returns `[]` + Persian error)
   - `GET /clause/{id}`
   - `GET /graph?ids=...`
   - `POST /compare` (Baseline vs Full System side-by-side)
   - `POST /documents` (incrementally updates graph M5 and retrieval index M6 without retraining)
   - `GET /eval/results`
2. `ui/static/` (M11): Pure RTL Persian HTML/CSS/JS with ZERO CDN or external HTTP links (local CSS variables for green/red/yellow/gray/unknown statuses, local font setup, local zero-dependency interactive SVG/Canvas subgraph viewer). Three views:
   - Search view: query box, mode toggle (`بدون LLM` default / `با LLM`), retrieval method selector, Jalali `as_of` date, clickable sample demo queries, color-coded cards with badges, `current_text` + version chain for amended clauses, expandable reasoning path + subgraph visualization, and "Add New Circular" form.
   - Side-by-side comparison view (Baseline vs Full System).
   - Evaluation results view reading from `GET /eval/results`.
3. Write FastAPI integration tests using `TestClient` covering all endpoints, invalid query behavior, and verifying `POST /documents` immediately updates validity of an existing clause without retraining.

Run `pytest -v` until 100% pass, then update `PROGRESS.md`. Do NOT start Phase 5.
```

---

## Phase 5 Prompt — Experiments E1–E6, E2E Tests & Final Docs (M12, M13, M14)
```text
Read `AGENTS.md`, `SPEC.md`, and `PROGRESS.md` carefully.
Implement ONLY Phase 5 (M12, M13, M14):
1. `eval/metrics.py` & `eval/run_experiments.py` (M12): Hand-written metrics (NO `scikit-learn`): `Precision`, `Recall`, `Macro-F1`, `Recall@k`, `MRR`, `Repealed-as-Valid Rate`, `Citation Accuracy`.
   - Execute real experiments **E1 through E6** across multiple fixed seeds (mean & std), saving real CSVs and `matplotlib` PNG charts in `eval/results/`:
     - E1: Extraction (`Regex`, `Naive Bayes`, `Regex+NB`, `LLM` cached/available)
     - E2: Retrieval (`TF-IDF`, `BM25`, `LSA`, `Embedding`, `RRF`) + calibrate M10 similarity threshold
     - E3: Graph Expansion (`none`, `one_hop`, `BFS`, `DFS`, `bidirectional`, `Best-First`)
     - E4: Status Inference (`Forward`, `Backward`, `Greedy`) + scaling runtime chart (100, 1,000, 10,000 clauses) + assert `F1 = 1.0` optimality on deterministic Gold
     - E5: End-to-End (`BM25 only`, `BM25 + Greedy`, `Full System no-LLM`)
     - E6: With-LLM vs Without-LLM + Ablation (minus expansion, minus temporal order, minus partial amendment) with runtime & memory
   - Generate `eval/results/error_analysis.json` (and Markdown summary) with at least 10 categorized real error cases and root causes.
2. Add full End-to-End tests in `tests/` (M13) covering both no-LLM (default) and LLM-cached modes.
3. Finalize `run.sh`, `run.bat`, `README.md` (exact one-line launch, offline checklist, demo guide), and `docs/report_template.md` (problem formulation, results, charts, Limitations section, and "Applicant Conditions Input" strictly under Future Work).

ACTUALLY RUN `eval/run_experiments.py` so real CSVs and PNG charts exist in `eval/results/`, run full `pytest -v`, and update `PROGRESS.md`. Do NOT start Phase 6.
```

---

## Phase 6 Prompt (Optional) — CSP, Genetic Algorithm & A* (M15)
```text
Read `AGENTS.md`, `SPEC.md`, and `PROGRESS.md` carefully.
Implement ONLY Phase 6 (M15 optional extensions) in `inference/optional/`:
1. Hand-written CSP solver (`Backtracking + MRV + AC-3`) as an M8 competitor.
2. Hand-written Genetic Algorithm (NO `DEAP`) for BM25/Embedding weight tuning and/or inference comparison.
3. Hand-written A* search over reference chains with real path cost (and optional Hill Climbing).
Add unit tests, include optional methods in E4 comparison, re-run `eval/run_experiments.py` and `pytest -v`, and update `PROGRESS.md`.
```

---

## Phase 7 Prompt — Strict QA Audit (Run in a Fresh Chat at the End)
```text
Act as a strict QA engineer. Read `AGENTS.md` and `SPEC.md` Section 8 (Definition of Done) and audit the entire repository:
1. Search all `.py` files and `requirements.txt` to confirm ZERO forbidden libraries (`networkx`, `rank_bm25`, `langchain`, `llama_index`, `sklearn`, `scikit-learn`, `deap`) exist.
2. Search all files in `ui/` to confirm ZERO external CDN or `http://`/`https://` asset links exist.
3. Run the entire `pytest -v` suite and confirm 0 failures and 0 errors.
4. Verify `eval/results/` contains non-empty real CSVs and PNG charts for E1–E6, scaling chart (100–10,000), and >=10 error analysis cases.
5. Verify the FastAPI app starts cleanly and `/search`, `/clause/{id}`, `/graph`, `/compare`, `/documents`, `/eval/results`, and invalid-query validation all work as specified.
6. Verify `docs/report_template.md` includes Limitations and lists "Applicant Conditions Input" only as Future Work.

List any gaps found, fix every single one immediately, re-run `pytest -v`, and update `PROGRESS.md`.
```

---

## Emergency Fix Prompt (Paste if any test/phase fails)
```text
The following error occurred during verification. Fix the root cause cleanly WITHOUT weakening any test, WITHOUT using forbidden libraries, and WITHOUT breaking any rule in `AGENTS.md` or `SPEC.md`. Then re-run `pytest -v`:

[PASTE TERMINAL ERROR HERE]
```

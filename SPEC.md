# SPEC: Circular Search Engine with Validity Detection (موتور جستجوی بخشنامه با تشخیص اعتبار)

## 1. Project Overview & Problem Formulation
- **Target Users & Problem:** Experts in regulation-heavy organizations (banks, universities, government offices) who face mixed old and new circular versions during search and risk acting upon repealed clauses.
- **Product:** A Persian circular search engine that displays color-coded validity status, current effective text (for amended clauses), exact citation to repealing/amending documents, and a transparent reasoning path for each clause.
- **AI Problem Definition:**
  - **Input:** Clauses with Jalali dates and references + Persian text query (+ optional `as_of` reference date).
  - **Output:** Relevant clauses with validity status, current text, citation, and reasoning path.
  - **Goal:** Accurately determine the validity status of every clause.
  - **Primary Metrics:** Status Macro-F1, **Repealed-as-Valid Rate** (primary safety metric: share of truly repealed clauses wrongly shown as valid), `Recall@k`, `MRR`, and Citation Accuracy.
- **Core Algorithm:** Logical inference (**Forward Chaining** and **Backward Chaining**) over a directed reference graph.
- **Baselines & Comparisons:** Simple `BM25`, `BM25 + Greedy` (newest date wins), and `With-LLM` vs `Without-LLM` + Ablation studies.
- **Known Limitations (must be documented in the report):** Synthetic/templated data, implicit references ("کلیه مقررات مغایر ملغی است") handled only partially, and the default "no revival" design assumption.
- **Out of Scope / Future Work:** "Applicant Conditions Input" (ورودی شرایط متقاضی) MUST NOT be implemented in the current scope; it must only be documented as Future Work in the report.

---

## 2. Hard Constraints (Non-Negotiable)
1. **Language & Encoding:**
   - Python **3.11**.
   - All files encoded in **UTF-8**.
   - **Code naming (files, classes, functions, variables, technical comments):** English.
   - **Data, text templates, Persian explanations, error messages, UI:** Persian (`dir="rtl"`).
2. **100% Hand-Written Core (Pure Python + `numpy` where noted):**
   - Reference Graph (`Clause`, `Edge`, `Graph`)
   - Inference: `Forward Chaining`, `Backward Chaining`, `Greedy`
   - Retrieval: `TF-IDF`, `BM25` (inverted index), `LSA` (`numpy.linalg.svd`), `RRF` (Reciprocal Rank Fusion)
   - Classifier: `Naive Bayes` (Bag-of-Words + Laplace smoothing)
   - Graph Expansion: `none`, `one_hop`, `BFS`, `DFS`, `Bidirectional BFS`, `Best-First`
   - All Evaluation Metrics (`Precision`, `Recall`, `Macro-F1`, `MRR`, `Recall@k`, `Repealed-as-Valid Rate`, `Citation Accuracy`)
3. **Allowed Libraries Only:**
   - `numpy`
   - `sentence-transformers` (**ONLY** for computing dense embeddings; cosine similarity must be computed manually with `numpy`)
   - `Ollama` (local LLM for 4B–7B Q4 models fitting 6GB VRAM such as `qwen2.5:7b` or `gemma3:4b`, with disk caching)
   - `FastAPI` + `uvicorn` + `Pydantic`
   - Plain `HTML/CSS/JavaScript` with NO build step (local Persian font + local graph visualization library or local zero-dependency SVG/Canvas graph renderer)
   - `pytest`
   - `matplotlib`
4. **STRICTLY FORBIDDEN Libraries (MUST NOT appear in `requirements.txt` or any import):**
   - `networkx`
   - `rank_bm25`
   - `LangChain`
   - `LlamaIndex`
   - `scikit-learn` (`sklearn`)
   - `DEAP`
5. **Dual End-to-End Modes & 100% Offline Portability:**
   - **Without-LLM mode** (`Regex + Naive Bayes`) is the **default** and must work completely standalone.
   - **With-LLM mode** (`Ollama` + disk cache in `cache/extract/`) must also work end-to-end; if Ollama is unavailable/offline, the app must NOT crash (read from cache or gracefully fall back with a clear status message).
   - **ZERO CDN links** in HTML/CSS/JS. All fonts, CSS, JS, and graph rendering must be 100% local in `ui/static/`.
   - Embedding vectors (`cache/embeddings/*.npy`) and LLM extraction outputs (`cache/extract/`) must be cached on disk and bundled with the project so the app runs offline on a laptop without GPU and without internet.
6. **Reproducibility:** Centralized fixed `SEED` in `config.py` for data generation and all multi-seed experiments.

---

## 3. Repository Structure (M0)
```text
project_root/
├── config.py                  # Centralized paths, SEED, parameters, logging
├── schema.py                  # Pydantic models (Clause, Edge, Query, Gold, Status)
├── requirements.txt           # Pinned allowed packages only
├── run.sh                     # One-line startup script (Linux/macOS)
├── run.bat                    # One-line startup script (Windows)
├── README.md                  # Full setup, offline run, architecture, demo guide
├── api/                       # Thin FastAPI layer (M16)
├── data_gen/                  # Synthetic generator + manual_20 + queries (M2)
├── data/                      # Generated datasets (small, medium, large, manual_20)
├── extract/                   # Persian preprocessing (M3) & extractors (M4)
├── graph/                     # Reference graph (M5) & graph expansion (M7)
├── inference/                 # Status inference (M8), explainer (M9), optional (M15)
├── retrieval/                 # TF-IDF, BM25, LSA, Embedding, RRF (M6) & validator (M10)
├── ui/                        # Offline RTL HTML/CSS/JS + local assets (M11)
│   └── static/
├── cache/                     # Bundled offline caches
│   ├── extract/
│   └── embeddings/
├── eval/                      # Hand-written metrics & E1-E6 runner (M12)
│   └── results/               # CSV tables, PNG charts, error_analysis.json
├── tests/                     # Unit, S1-S14, invalid input, API, E2E tests (M13)
└── docs/                      # Documentation (M1, M14)
    ├── semantics.md           # Authoritative semantic rules table
    └── report_template.md     # Final report with results, limitations, future work
```

---

## 4. Data Schemas & Semantic Rules (M1)

### 4.1 Pydantic Models in `schema.py` (Single Source of Truth)
- **`Clause`:** `clause_id` (str), `doc_id` (str, parent circular ID), `title` (str, circular title), `number` (str, clause/article/tabsera number), `date` (str, Jalali date `"YYYY/MM/DD"` with helper `parse_jalali_tuple(date_str) -> tuple[int, int, int]`), `topic` (str), `clause_type` (`"بند" | "تبصره" | "ماده"`), `parent_clause_id` (Optional[str] for tabsera attached to parent clause), `text` (str).
- **`Edge`:** `source` (str, source clause_id), `target` (str, target clause_id or doc_id), `relation_type` (`"repeal" | "amend" | "supplement" | "exception" | "supersede"`), `date` (str, Jalali issue date), `effective_date` (str, defaults to `date`), `scope` (`"full" | "partial"`), `new_text` (Optional[str]), `confidence` (float, 0.0–1.0), `low_confidence_flag` (bool, default False).
- **`Query` & `Gold`:**
  - `queries.json`: `query_id`, `text`, `as_of` (Optional[str]), `relevant_clause_ids` (list[str]), `scenario_tag` (Optional[str]).
  - `gold.json`: mapping `clause_id -> {state, current_text, reason_edges, scenario_tag}`.
- **`Status`:**
  - `state`: `"valid"` (معتبر - green), `"repealed"` (منسوخ - red), `"amended"` (اصلاح‌شده - yellow), `"superseded"` (جایگزین‌شده - gray), `"unknown"` (نامشخص - purple/orange for cycles or same-date mutual repeal).
  - `reason_edges`: `list[Edge]`
  - `current_text`: `str`
  - `version_chain`: `list[dict]` (chronological text versions for amended clauses)
  - `confidence`: `float`
  - `explanation_text`: `str` (Persian human-readable reason)

### 4.2 Authoritative Semantic Rules (Document in `docs/semantics.md` and enforce in M5/M8)
1. **Explicit Clause Repeal (S1):** Target clause transitions to `repealed` on `effective_date`.
2. **Full Circular Repeal (S2):** A repeal edge targeting a `doc_id` (or full-circular scope) expands in the graph layer into repeal edges targeting every clause of that circular.
3. **Partial & Multi-Step Amendment (S3, S5):** Target clause transitions to `amended`; `new_text` updates are applied chronologically to compute `current_text` and populate `version_chain`. A later repeal overrides earlier amendments (`repealed`).
4. **Supersede:** Full replacement transitions the older clause to `superseded` (gray).
5. **No-Revival Default (S4):** Repealing a repealing clause does **NOT** revive the original repealed clause (`allow_revival=False` by default). Must be controllable via the `allow_revival: bool` parameter.
6. **Sub-Clause / Tabsera Cascade (S6):** When a parent clause becomes `repealed`, its attached `تبصره` sub-clauses also become `repealed` (unless explicitly exempted by an active `exception` edge), citing the parent repeal in their reasoning path.
7. **Supplement Edge (S7):** A `supplement` edge does NOT alter the target's validity (`valid` remains `valid`), but is recorded for display/context.
8. **Same-Date Mutual Repeal (S8):** Two clauses with identical `effective_date` mutually repealing each other -> both get state `unknown` (نامشخص) with explicit conflict explanation.
9. **Dangling / Missing Target Reference (S9):** Referencing a non-existent `clause_id`/`doc_id` must NOT crash; flagged in graph health report (`validate_health()`).
10. **Cyclic References (S10):** Cycles in active effective edges are detected and affected nodes receive state `unknown` (نامشخص) without infinite loops.
11. **Future Effective Date & `as_of` Filtering (S11):** Any edge with `effective_date > as_of` is inactive as of `as_of` and ignored during inference.
12. **Implicit Conflicting Regulations (S12):** Clauses containing "کلیه مقررات مغایر ملغی است" are modeled as implicit references primarily evaluated in LLM/semantic mode (and explicitly documented in limitations).

---

## 5. Module Interface Contracts & API Endpoints

### Core Function Signatures
- Data files produced by M2 (UTF-8 JSON): `clauses.json`, `edges.json`, `gold.json`, `queries.json`
- `extract(doc, mode) -> list[Edge]` (M4; `mode` in `{"regex", "nb", "regex_nb", "llm", "hybrid"}`)
- `search(query, k, method) -> list[tuple[str, float]]` (M6; returns `[(clause_id, score), ...]`)
- `expand(seeds, strategy, as_of=None, node_budget=None) -> tuple[set[str], dict]` (M7; returns expanded `clause_id` set + metrics `{visited_count, elapsed_ms}`)
- `infer(subgraph, method, as_of=None, allow_revival=False) -> dict[str, Status]` (M8)
- `explain(status, graph) -> dict` (M9; structured JSON + Persian explanation sentence)

### FastAPI Endpoints (M16 — Thin Wrapper Only, No Core Logic)
Serve `ui/static/` via `StaticFiles` and expose automatic OpenAPI docs:
- `POST /search` — query, retrieval method, mode (`no_llm` default / `llm`), `as_of`, `k`, expansion strategy, inference method. Runs M10 validation first; invalid input returns empty results + clear Persian error.
- `GET /clause/{id}` — full clause details, validity status, `current_text`, `version_chain`, reasoning path.
- `GET /graph?ids=...` — subgraph nodes & edges JSON for UI visualization.
- `POST /compare` — side-by-side comparison of Baseline (`BM25` / `Greedy`) vs Full System for the same query.
- `POST /documents` — add a new circular without retraining: extracts references, incrementally updates graph (M5) and retrieval index (M6).
- `GET /eval/results` — serves saved experiment tables & chart metadata from `eval/results/`.

---

## 6. Detailed Module Requirements

### M2: Synthetic Data Generator with Gold (`data_gen/`)
- Pure Python with `random.Random(SEED)` and dataset version metadata.
- **Anti-Circularity Rule:** Build the ground-truth graph first -> render Persian clause text from diverse templates -> compute `gold.json` **directly from the ground-truth generator structure, NEVER by running M8 inference code**.
- **Topics:** 10 to 15 realistic Persian institutional topics (banking loans, HR leave, academic regulations, research grants, procurement, payroll, disciplinary rules, tax, IT security, welfare, etc.).
- **Scenarios S1–S14:**
  - `S1`: Explicit single-clause repeal
  - `S2`: Full circular repeal
  - `S3`: Partial amendment (number or condition)
  - `S4`: Chained repeal (revoker itself repealed -> no revival)
  - `S5`: Multi-step amendment chain (final version + version history)
  - `S6`: Tabsera & exception (tabsera status after parent repeal)
  - `S7`: Supplement without changing validity
  - `S8`: Same-date mutual repeal -> `unknown`
  - `S9`: Dangling edge (reference to non-existent document)
  - `S10`: Cyclic reference -> `unknown`
  - `S11`: Repeal with future `effective_date` (tests `as_of`)
  - `S12`: Implicit conflicting regulations ("مقررات مغایر ملغی است")
  - `S13`: Same-topic distractor documents (tests retrieval precision)
  - `S14`: Orthographic noise (`ي/ی`, `ك/ک`, ZWNJ, diacritics) and mixed Persian/Arabic/Latin digits (tests M3 & Regex)
- **Dataset Sizes:**
  - `small`: ~100 clauses
  - `medium`: ~1,000 clauses (**>= 5 samples for every scenario S1–S14**)
  - `large`: ~10,000 clauses (for scalability testing)
- **Independent Validation Set (`data/manual_20/`):** 20 manually crafted Persian documents with manual Gold labels.
- **Queries (`queries.json`):** 40 to 60 Persian queries with labeled `relevant_clause_ids`.
- Optional hook for LLM paraphrasing when enabled.

### M3: Persian Preprocessing (`extract/preprocess.py`)
- Hand-written with `re` and `unicodedata`:
  - Character normalization (`ي/ى -> ی`, `ك -> ک`, remove Tatweel & diacritics, normalize hamza forms).
  - Digit normalization (Persian/Arabic digits <-> Latin digits).
  - ZWNJ (نیم‌فاصله) normalization.
  - Reference number and Jalali date extraction/normalization (`YYYY/MM/DD`).
  - Tokenization on whitespace & punctuation + hand-written Persian stop-words list.
  - Clause / Article / Tabsera splitter via Regex.
  - Optional lightweight stemmer.

### M4: Structure Extraction (`extract/`)
- **No-LLM Version (Hand-written, Default):**
  - Explicit reference extraction (clause number, circular ID, date, replacement text) via Persian Regex patterns.
  - Hand-written **Naive Bayes** classifier (Bag-of-Words + Laplace smoothing) trained on labeled relation sentences to classify relation type (`repeal`, `amend`, `supplement`, `exception`, `supersede`, `none`).
- **LLM Version (`extract/llm_extractor.py`):**
  - Local Ollama API client supporting comparison of >=2 models (e.g., `qwen2.5:7b`, `gemma3:4b`).
  - JSON Schema locked output, Persian Few-shot prompt, `temperature=0`.
  - Persistent disk cache in `cache/extract/` keyed by content hash + model name.
  - Must gracefully read from cache or report offline status if Ollama is not running.
- **Hybrid Merger:** Combines Regex+NB and LLM outputs and sets `low_confidence_flag=True` whenever they disagree.

### M5: Reference Graph (`graph/ref_graph.py`)
- Hand-written Python (`dataclass`), NO `networkx`.
- Adjacency dicts: `out_edges` (forward) and `in_edges` (reverse).
- UTF-8 JSON load & save.
- Automatic expansion of full-circular repeal to all clauses of that circular.
- Incremental `add_document()` and `remove_document()`.
- `validate_health()` reporting dangling edges (S9), cycles (S10), and invalid dates.
- `stats()` reporting node count, edge count, relation distribution, max/average chain length.

### M6: Retrieval (`retrieval/`)
- Clause-level indexing combining parent circular `title` (context) + clause `text`.
- Unified `search(query, k, method)` supporting all 5 methods:
  1. Hand-written `TF-IDF` (`numpy` + inverted index).
  2. Hand-written `BM25` (inverted index, configurable `k1` and `b`).
  3. Hand-written `LSA` (`numpy` TF-IDF matrix + `numpy.linalg.svd`).
  4. `Embedding` (`sentence-transformers` ONLY, configurable lightweight model such as `intfloat/multilingual-e5-small` or `BAAI/bge-m3`, cached in `cache/embeddings/*.npy`, manual `numpy` cosine similarity, graceful fallback if model weights aren't cached offline).
  5. Hand-written `RRF` (`sum(1 / (c + rank))`) fusing retrieval methods.
- Supports incremental document addition without retraining.

### M7: Graph Expansion (`graph/expander.py`)
- Hand-written pure Python (`deque`, `heapq`).
- Uniform signature across all 6 strategies: `none`, `one_hop`, `bfs`, `dfs`, `bidirectional`, `best_first` (with score decay).
- **Validity Safety Rule:** Perform **full reverse expansion** over incoming edges (`in_edges`) to ensure no repealing/amending document is missed; apply node-budget pruning ONLY to display/ranking expansion.
- Supports `as_of` filtering, stopping criteria, `node_budget`, and returns visited node count + elapsed time for E3.

### M8: Status Inference (`inference/engine.py`)
- Hand-written pure Python:
  1. **Forward Chaining (Main):** Temporal sorting by Jalali tuple, iterative propagation to fixed point, tracking reason edges, cycle detection, same-date mutual repeal, tabsera cascade, supplement neutrality, multi-step amendment current text, `allow_revival` toggle.
  2. **Backward Chaining:** Goal-driven recursive inference with memoization and active-path cycle detection returning a `ProofTree`.
  3. **Greedy Baseline:** Simple newest-date-wins rule.

### M9: Explanation & Reasoning Path (`inference/explainer.py`)
- Transforms Forward/Backward proof into:
  - Clear Persian sentence (e.g., `«لغو شده توسط بند ۳ بخشنامه‌ی ۱۴۰۲/۱۰۵ مورخ ۱۴۰۲/۰۸/۱۲»`).
  - Complete `version_chain` for amended clauses.
  - Structured JSON for UI rendering.

### M10: Input Validation (`retrieval/validator.py`)
- Pydantic schema checks + manual rules:
  - Reject empty, too-short, non-Persian, or gibberish/repeated-char queries.
  - Reject invalid Jalali dates (strict month/day validation).
  - Similarity threshold check (calibrated from E2 for BM25/Embedding): if max score < threshold, treat as no valid match.
- **Hard Rule:** Invalid input MUST return an empty result list (`[]`) and a clear Persian error message.

### M11: Offline Web UI (`ui/static/`)
- Plain RTL Persian HTML/CSS/JS, NO build step, **ZERO CDN links**.
- Local CSS variables for status colors (valid=green, repealed=red, amended=yellow, superseded=gray, unknown=purple/orange).
- Local Persian font fallback + local interactive SVG/Canvas subgraph renderer (or locally bundled `vis-network` if present, with zero remote URLs).
- Three views:
  1. **Search View:** Query box, mode selector (`بدون LLM` default / `با LLM`), retrieval method selector, Jalali `as_of` input, clickable sample demo queries, color-coded result cards with status badge, `current_text` + version chain for amended clauses, expandable reasoning path + subgraph visualization, and "Add New Circular" form (`POST /documents`).
  2. **Side-by-Side Comparison View:** Baseline vs Full System (`POST /compare`).
  3. **Evaluation Results View:** Loads and displays E1–E6 tables and charts from `GET /eval/results`.

### M12: Evaluation & Experiments E1–E6 (`eval/`)
- Hand-written metrics in `eval/metrics.py` (NO `scikit-learn`): `precision`, `recall`, `macro_f1`, `recall_at_k`, `mrr`, `repealed_as_valid_rate`, `citation_accuracy`.
- Runner (`eval/run_experiments.py`) executing across multiple fixed seeds, reporting mean & std, saving CSVs and `matplotlib` PNG charts in `eval/results/`:
  - **E1 (Relation Extraction):** `Regex` vs `Naive Bayes` vs `Regex+NB` vs `LLM` (1–2 models / cached) -> relation F1, target accuracy, runtime, malformed output rate.
  - **E2 (Retrieval):** `TF-IDF` vs `BM25` vs `LSA` vs `Embedding` vs `RRF` -> `Recall@k`, `MRR`, runtime + calibrated similarity threshold for M10.
  - **E3 (Graph Expansion):** `none` vs `one_hop` vs `BFS` vs `DFS` vs `bidirectional` vs `Best-First` -> repealing-clause Recall, visited nodes, runtime.
  - **E4 (Inference & Scaling):** `Forward` vs `Backward` vs `Greedy` (+ optional M15) -> accuracy, Status F1 + **scaling runtime chart (100, 1,000, 10,000 clauses)**.
  - **E5 (End-to-End):** `BM25 only` vs `BM25 + Greedy` vs `Full System (no-LLM)` -> Status F1, Repealed-as-Valid Rate, Citation Accuracy.
  - **E6 (With-LLM vs Without-LLM + Ablation):** Full system vs minus expansion vs minus temporal order vs minus partial amendment -> metrics + runtime & memory.
- **Optimality Check:** Assert `Forward` and `Backward` achieve `F1 = 1.0` on deterministic Gold scenarios.
- **Failure / Error Analysis:** Generate at least 10 categorized error examples with root causes in `eval/results/error_analysis.json` and Markdown summary.

### M13: Tests (`tests/`)
- Unit tests for every module (M2–M10, M16).
- Parameterized `pytest` suite covering **S1 through S14** on M8 (asserting `F1 = 1.0` on S1–S7 & S11 and exact defined behavior on S8, S9, S10).
- Dedicated invalid-input test suite (M10).
- End-to-end pipeline tests (both no-LLM and LLM-cached modes).
- Incremental `POST /documents` test verifying immediate validity updates without retraining.

### M14: Documentation & Launch Scripts
- `run.sh` and `run.bat` for one-line offline launch.
- Final `README.md` with setup, commands, offline checklist, and demo scenario.
- `docs/report_template.md` containing problem formulation, algorithm justification, E1–E6 tables/charts references, error analysis, **Limitations** section, and **Applicant Conditions Input** explicitly listed as **Future Work**.

### M15: Optional Extensions (ONLY After Phases 1–5 Pass 100%)
Implement in `inference/optional/`:
1. Hand-written **CSP solver** (`Backtracking + MRV + AC-3`) as M8 competitor.
2. Hand-written **Genetic Algorithm** (NO `DEAP`) for BM25/Embedding weight tuning and/or inference comparison.
3. Hand-written **Hill Climbing** (optional baseline) and **A*** search over reference chains with real edge cost.

---

## 7. Phased Execution Plan
- **Phase 1:** M0, M1, M2 + Phase 1 tests
- **Phase 2:** M5, M8, M9 + parameterized S1–S14 tests (`F1 = 1.0` verification)
- **Phase 3:** M3, M4, M6, M7, M10 + Phase 3 tests
- **Phase 4:** M16 (FastAPI) + M11 (Offline RTL UI) + API integration tests
- **Phase 5:** M12 (real E1–E6 runs, CSVs, PNGs, >=10 error cases), M13 (E2E tests), M14 (`README.md`, `run.sh`, `run.bat`, `docs/report_template.md`)
- **Phase 6 (Optional):** M15 (`CSP`, `Genetic Algorithm`, `A*`) + E4 update

---

## 8. Final Definition of Done (DoD)
- [ ] Zero forbidden libraries (`networkx`, `rank_bm25`, `LangChain`, `LlamaIndex`, `scikit-learn`, `DEAP`) anywhere in code or `requirements.txt`.
- [ ] Full `pytest` suite passes with 0 failures (unit, S1–S14, invalid input, incremental add-doc, E2E).
- [ ] Forward & Backward Chaining achieve `F1 = 1.0` on deterministic Gold scenarios.
- [ ] Both no-LLM (default) and LLM (Ollama + cache) modes work end-to-end without crashing offline.
- [ ] Invalid input returns `[]` and a clear Persian error message.
- [ ] Adding a new circular via UI/API updates graph & index immediately without retraining.
- [ ] E1–E6 CSVs, PNG charts, scaling plot (100–10,000), and >=10 error analysis cases exist in `eval/results/`.
- [ ] Zero external CDN/HTTP asset links in `ui/`; runs 100% offline with one-line `run.sh` / `run.bat`.
- [ ] Report includes Limitations section and lists "Applicant Conditions Input" strictly under Future Work.

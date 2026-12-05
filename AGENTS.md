# Mandatory Agent Rules (READ BEFORE EVERY ACTION)

1. **Always read `SPEC.md` and `PROGRESS.md` first** before planning or editing any file.
2. **Strict Phase Isolation:** Implement **ONLY** the phase requested in the current prompt. Do NOT jump ahead to future phases.
3. **Python & Encoding:** Target **Python 3.11**. Use **UTF-8** for all files. Write code identifiers, file names, and comments in **English**; write Persian data, UI text, reasoning explanations, and user-facing error messages in **Persian**.
4. **Forbidden Libraries (Zero Tolerance):** NEVER install, list in `requirements.txt`, or import any of:
   - `networkx`
   - `rank_bm25`
   - `langchain` / `LangChain`
   - `llama_index` / `LlamaIndex`
   - `scikit-learn` / `sklearn`
   - `deap` / `DEAP`
   All core algorithms (Graph, Forward/Backward Chaining, Greedy, TF-IDF, BM25, LSA via `numpy.linalg.svd`, RRF, Naive Bayes, BFS/DFS/Bidirectional/Best-First, and all Evaluation Metrics) MUST be hand-written.
5. **100% Offline & Zero CDN:** NEVER add `<script src="http...">`, `<link href="http...">`, Google Fonts, or CDN links in `ui/`. Everything must run offline without GPU and without internet.
6. **Anti-Circularity in Data Generation:** `gold.json` MUST be generated from the ground-truth structure inside `data_gen/`, NEVER by running `inference/` code.
7. **No Silent Shortcuts or Fake Results:**
   - Never weaken or delete tests to make `pytest` pass.
   - Never fabricate experiment CSVs or charts; actually run `eval/run_experiments.py` to generate real measurements.
   - If Ollama or a HuggingFace embedding model is not available locally during tests/runs, handle it via persistent cache or clean graceful fallback without crashing.
8. **Mandatory Phase Completion Ritual:**
   - Run `pytest -v` and confirm **100% pass** (0 failures, 0 errors).
   - Verify no forbidden library is imported anywhere.
   - Update `PROGRESS.md` with: completed modules, created/modified files, exact function signatures/paths, and test counts.

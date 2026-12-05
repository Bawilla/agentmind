# CLAUDE.md

Guidance for Claude Code working in this repository.

## What this is

AgentMind: an agentic RAG API over a small set of AI research papers (`papers.txt`).
It's a LangGraph corrective-RAG graph: retrieve, grade, rewrite or fall back to web search,
answer with inline `[n]` citations, or refuse. It runs on FastAPI with SSE streaming and
uses Groq LLMs (`openai/gpt-oss-20b`).
It's a portfolio project, so honest, measured numbers matter more than impressive ones.

- Live: https://agentmind-h2h5.onrender.com. The domain `agentmind.onrender.com` belongs to someone else.
- Hosting: Render free tier, Docker, 512 MB RAM, 0.1 CPU. Render auto-deploys `main` once CI passes (`render.yaml`).
- Repo: `Bawilla/agentmind`, default branch `main`.

## Layout

```
src/rag/            the package (src-layout; api.py at the root is a shim for `uvicorn api:app`)
  config.py         pydantic-settings Settings; every knob is an env var (TOP_K, USE_BM25, ...)
  ingestion/        PDF loading, recursive and section-aware chunking
  indexing/         ONNX MiniLM embeddings, Chroma index, deterministic chunk ids, index manifest
  retrieval/        dense, bm25, hybrid (RRF), rerank (ONNX int8 cross-encoder), web, rewrite
  generation/       LLM client (throttle, TPM budget, 429/5xx retry), prompts, grading, citations
  pipeline.py       the LangGraph graph, including the refusal gate
  runtime.py        builds the retriever stack (dense -> hybrid -> rerank) from settings
  observability.py  JSON request logs, LangSmith tracing (opt-in), answer cache
  api/              FastAPI app and schemas
evals/              eval harness: golden.jsonl, run_eval.py, configs/, results/, RESULTS.md, REFUSAL.md
tests/unit, tests/integration   pytest; conftest provides FakeChat and HashEmbeddings
archive/            old prototype scripts (main1-8.py); don't modify
```

`ARCHITECTURE.md` has the long-form design; `evals/README.md` explains the harness.

## Commands

The Makefile needs GNU make: on Linux/macOS, or Git Bash/WSL on Windows.

```bash
make dev-install        # runtime + dev deps, editable install, pre-commit hooks
make lint               # ruff check + format check (line length 100)
make typecheck          # mypy src (new package code is strict)
make test               # pytest
make run                # uvicorn on :10000 with reload
make eval-retrieval CONFIG=default EVAL_ARGS=--include-unverified   # no LLM calls
make eval CONFIG=baseline EVAL_ARGS=--include-unverified            # full; uses the eval venv
make docker-build docker-run   # image Render deploys, capped at 512 MB
```

First run, before the app or evals work:

```bash
python scripts/download_papers.py
python -m rag.indexing.index
python -m rag.retrieval.rerank   # fetches the reranker model
```

Two virtualenvs:
- `.venv` (app, numpy 1.x).
- `.venv-eval`, for Ragas 0.4.4. It needs `numpy>=2`, `pyarrow>=24` and `huggingface-hub<2`. Point the Makefile at it with `EVAL_PYTHON=.venv-eval/bin/python`.

## Ground rules (from the project owner)

- **Secrets.** Never print, log or commit secrets. `GROQ_API_KEY` comes from `.env`, which is gitignored; see `.env.example`. `run_eval.py` loads `.env` with override, so a stale shell variable can't win.
- **Git and PRs.**
  - Work on a branch and open a PR into `main`.
  - Run lint, typecheck and tests before committing.
  - Show the owner each push or create command before running it.
  - **Never merge PRs.** The owner merges.
- **Memory budget.** The live app must stay under about 450 MB RAM.
  - After adding any runtime dependency or model, re-measure with `docker run --memory=512m` and `docker stats`, and report the number.
  - No PyTorch at runtime: embeddings and the reranker run on onnxruntime.
  - On Apple silicon, build with `--platform linux/amd64` for numbers that match Render.
- **Groq free tier.** Limits are 30 RPM, 8K TPM and 200K tokens per day, per model.
  - Throttle and back off on 429.
  - LLM-judge and pipeline results are cached on disk in `evals/.cache/` (gitignored, keyed by config + question + answer). Don't delete it.
  - A full generation eval uses most of a day's quota, so run one config per day.
- **Honesty.**
  - Every number in the README or docs must come from a saved run in `evals/results/`.
  - Flat or negative results get reported as they are.
  - `evals/golden.jsonl` is LLM-drafted and **not hand-checked** (`"verified": false`). Never describe it as hand-checked until the owner confirms they've checked it.
- **Code.** Type hints on everything new. Mock the LLM in unit tests and use the conftest fakes; tests must never call Groq.

## Conventions

- **Index.** Chunk ids are `sha256(source|page|text)[:32]` and upserts are idempotent. `index_version` hashes `papers.txt`, the chunking settings and the embedding model; the CI eval gate caches the index by it.
- **Eval configs.** Each file in `evals/configs/*.json` pins all its retrieval flags, so changing a default never silently changes an old config. `default.json` is the shipped config.
- **Statistics.** Results carry bootstrap 95% CIs, and config comparisons use a paired bootstrap.
- **Refusal.** The threshold is `REFUSAL_THRESHOLD=0.70`, chosen by `evals/sweep_refusal.py`. Re-run the sweep whenever the retriever changes.
- **CI eval gate.** `evals/check_thresholds.py` enforces the floors in `evals/thresholds.json`. It scores verified golden items only, so it's a no-op until the golden set is verified.

## Status (Dec 2026)

- **PRs.** Phases 1-6 are stacked PRs: #4 -> #5 -> #6 -> #7 -> #8 -> #9, each based on the previous one. The owner merges them in that order. `phase-6-docs` has everything.
- **Shipped retrieval** on the draft golden set (54 answerable questions): hybrid BM25 + dense with RRF, plus the cross-encoder rerank, on 800/100 chunks. recall@5 went from 0.648 to 0.926 and MRR from 0.565 to 0.903.
- **Open items:**
  1. The owner verifies the golden set.
  2. Confirm Docker memory on amd64. The arm64 build peaks at 304 MiB (cgroup) with the reranker, see `evals/results/2026-12-05_docker_memory.md`; amd64 under Rosetta was too slow to measure locally. `.github/workflows/memory.yml` measures it on an x86 runner for PRs that touch the image.
  3. Finish the baseline generation (Ragas) eval; the cache resumes it. The Phase 3 cache entries don't match current settings (Phase 4 changed the prompt and added the gate), so this is a full run.
  4. Latency on real Render hardware. At `--cpus=0.1` on arm64 a warm answer takes ~27 s, ~23 s of it retrieval (`evals/results/2026-12-05_latency_arm64.md`).
  5. Check the fresh-clone quickstart.
  6. Add a `GROQ_API_KEY` repo secret if the owner wants `eval-weekly.yml` (the memory workflow also uses it for real LLM calls when present).
  7. The refusal gate refuses "How does CRAG decide when to fall back to web search?" (best score 0.57). Consider adding such phrasings to the golden set.

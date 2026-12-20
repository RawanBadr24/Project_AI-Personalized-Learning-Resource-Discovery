# AI Personalized Learning Resource Discovery

An intelligent, end-to-end learning path generator and resource discovery system powered by a **5-agent peer-to-peer LangGraph Swarm**, **Groq Cloud LLMs**, deterministic domain guardrails, persistent **SQLite** session storage, and a **Streamlit** web interface.

## Live Demo

Try the hosted web application directly in your browser without any local setup:

Live App: https://projectai-personalized-learning-resource-discovery-nmaawkaeucq.streamlit.app/

## What This Project Does

Self-directed learners often struggle with fragmented tutorials, outdated courses, and unstructured study plans. This application solves that problem by taking a learner's specific goal, current experience level, weekly time commitment, target timeline, and preferred platforms (YouTube, GitHub, Web Docs, or Hugging Face) and orchestrating an autonomous multi-agent workflow to build a tailored curriculum.

Key capabilities include:
- **Multi-Source Resource Discovery:** Aggregates learning materials across YouTube, GitHub, Hugging Face, and technical web documentation.
- **Automated Quality & Coverage Evaluation:** Scores every discovered resource against the learner's skill level and goal, automatically triggering a targeted search refinement loop if topic coverage falls short.
- **Anti-Hallucination & Workload Guardrails:** Enforces strict domain rules that strip unverified URLs, align recommendations with approved candidates, and balance weekly study hours across stages.
- **Multi-Topic Session Persistence:** Supports learner accounts and isolated conversation threads in SQLite (`data/learners.db`) so learners can manage multiple distinct learning tracks and follow up on existing roadmaps.
- **Interactive Web UI & Clean PDF Export:** Provides a pastel impressionist-styled Streamlit interface with saved roadmap history and one-click downloadable PDF study guides.

---

## Swarm Workflow & Architecture

Instead of relying on a single monolithic prompt, the backend uses a **LangGraph Swarm** where five specialized agents collaborate through explicit `Command` handoffs and structured Pydantic outputs:

```text
  [ Learner Profile & Goal ]
               │
               ▼
 ┌───────────────────────────┐
 │   1. Information Agent    │  Clarifies profile constraints & builds search queries
 └─────────────┬─────────────┘
               │ Command handoff
               ▼
 ┌───────────────────────────┐
 │    2. Searching Agent     │  Queries YouTube, GitHub & Web; deduplicates candidates
 └─────────────┬─────────────┘
               │ Command handoff
               ▼
 ┌───────────────────────────┐
 │   3. Evaluation Agent     │  Scores relevance, level fit & overall topic coverage
 └──────┬─────────────┬──────┘
        │             │
        │             └── (Coverage insufficient & retries left) ──┐
        │                                                          ▼
        │                                            [ Refine Queries & Re-Search ]
        │ (Approved)
        ▼
 ┌───────────────────────────┐
 │     4. Ranking Agent      │  Ranks top resources & strips unverified/hallucinated URLs
 └─────────────┬─────────────┘
               │ Command handoff
               ▼
 ┌───────────────────────────┐
 │     5. Roadmap Agent      │  Builds weekly stages, saves to SQLite & exports PDF
 └─────────────┬─────────────┘
               │
               ▼
  [ Structured Roadmap + Execution Trace + PDF ]
```

### Project Structure

```text
Milestone2_ProProject/
├── Agents/
│   ├── swarm.py          # Compiled LangGraph StateGraph, MemorySaver, entry router & trace extractor
│   ├── tools.py          # Async SQLite persistence, multi-source search & FPDF2 PDF generator
│   └── workers.py        # 5 Swarm agent nodes, shared SwarmState & structured LLM calls
├── core/
│   ├── models.py         # Pydantic schemas (LearnerProfile, Roadmap, EvaluationReport, etc.)
│   └── rules.py          # Domain guardrails (URL verification, workload caps, retry logic)
├── infra/
│   ├── config.py         # Centralized pydantic-settings configuration loader
│   └── llm.py            # Groq Cloud LLM factory with automatic backup model fallback
├── data/                 # Persistent SQLite database (data/learners.db)
├── outputs/              # Exported PDF learning roadmaps
├── app.py                # Streamlit web UI (accounts, saved sessions, roadmap viewer & PDF download)
├── main.py               # Core entry point (start_learning_journey & CLI runner)
├── test_project.py       # End-to-end async verification suite
├── requirements.txt      # Python dependencies
├── Dockerfile            # Container build specification
└── .dockerignore         # Docker build context exclusions
```

---

## Prerequisites

- **Python 3.13+**
- **Groq API Key** (powers `openai/gpt-oss-20b` as the primary model and `qwen/qwen3.8-27b` as the automatic fallback)
- *(Optional)* **Tavily API Key** for enriched web search results
- *(Optional)* **LangSmith API Key** for run observability

---

## Local Setup & Running

1. **Activate your virtual environment:**
   ```powershell
   .\Echointern_milestone2\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**
   Create a `.env` file in the project root containing your `GROQ_API_KEY` (and optional `TAVILY_API_KEY` or `LANGSMITH_*` keys) without quotes. All runtime defaults—including Groq model names, the SQLite database path (`data/learners.db`), output directory (`outputs`), and maximum Swarm step limit (`12`)—are preconfigured in `infra/config.py`.

4. **Run the Streamlit web application:**
   ```powershell
   streamlit run app.py
   ```
   Open `http://localhost:8501` in your browser to create an account or continue as a guest, select your target platforms, generate a personalized roadmap, inspect the Swarm execution trace, and download your PDF study guide.

---

## Running with Docker

1. Create a `.env` file in your working directory with your unquoted API keys (`GROQ_API_KEY=...`).
2. Start the container with port `8501` exposed and host volumes mounted for persistent SQLite storage and PDF exports:

   **Windows (PowerShell):**
   ```powershell
   docker run --rm --pull always -p 8501:8501 --env-file .env -v "${PWD}/outputs:/app/outputs" -v "${PWD}/data:/app/data" rawan4/learningdiscovery:latest
   ```

   **macOS / Linux (Bash):**
   ```bash
   docker run --rm --pull always -p 8501:8501 --env-file .env -v "$(pwd)/outputs:/app/outputs" -v "$(pwd)/data:/app/data" rawan4/learningdiscovery:latest
   ```

3. Open `http://localhost:8501` in your browser. Your SQLite database (`data/learners.db`) and generated PDFs (`outputs/`) remain saved on your machine across container restarts.


## Evaluation & Benchmark Results (LangSmith)

Evaluated across a 10-case golden dataset (`learning-discovery-eval-v2` / `v3`) covering beginner-to-advanced topics, tight time budgets, and vague goals using deterministic checks and an independent LLM-as-a-Judge (`qwen/qwen3.8-27b`).

### Aggregate Results (Run A — 9 Completed Roadmaps / 10 Runs)

| Metric | Result | Notes |
| :--- | :---: | :--- |
| **Run Success (`schema_pass`)** | **0.90 (9/10)** | PyTorch CV failed on a soft-hyphen key in model output |
| **Topic Coverage (Recall)** | **0.78** | Missing topics were mostly 1 per case |
| **Prerequisite Order** | **1.00** | Scored on pairs where both topics were found |
| **Week Consistency** | **0.89 (8/9)** | `sum(stage weeks) == total_weeks` (LangGraph: 14w vs 12w) |
| **Link Validity (Live URLs)** | **0.97** | Concurrent `HEAD` → `GET` check (2 dead URLs: markaicode, indiehackers) |
| **Judge: Relevance** | **0.80** | Normalized 1–5 score (`score / 5`) |
| **Judge: Ordering** | **0.73** | Lowest: SQL (`0.40`), AI automation & LangGraph (`0.60`) |
| **Judge: Level Fit** | **0.76** | Lowest: SQL (`0.40`) |
| **Agent Hops** | **5.4 avg.** | 2 of 9 runs triggered a search retry (`7` hops) |
| **Latency / Tokens per Run** | **49.6s / 8,613** | Averaged across all 10 runs |

### Sanity Check (Run B — Single Completed Case)

*Git and GitHub Actions CI/CD with `target_duration_weeks = 8` (1 completed case due to Groq free-tier daily quota; treated as a sanity check rather than an aggregate result).*

| Metric | Score |
| :--- | :---: |
| **Week Target Adherence** (requested 8w, got 8w) | **1.00** |
| **Week Consistency** | **1.00** |
| **Groundedness** (URLs sourced from `ranked_resources`) | **1.00** |
| **Used-Resource Relevance** | **0.96** |
| **Resource Uniqueness** | **0.71** |
| **Topic Coverage / Prerequisite Order** | **1.00 / 1.00** |
| **Link Validity** | **1.00** |
| **LLM-as-a-Judge Avg.** (rel. `1.0`, ord. `1.0`, lvl `0.8`, time `0.8`) | **0.90** |
| **Agent Hops** | **5** |

### Per-Case Breakdown (Run A)

| Case | Schema | Topic Cov. | Prereq | Weeks OK | Links | Rel. | Order | Level | Hops | Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| AI automation | 1 | 0.80 | 1.00 | 1 | 1.00 | 0.80 | 0.60 | 0.80 | 7 | 30 |
| ML with scikit-learn | 1 | 0.80 | 1.00 | 1 | 1.00 | 0.80 | 0.80 | 0.80 | 5 | 27 |
| Learn Python fast | 1 | 0.80 | 1.00 | 1 | 1.00 | 0.80 | 0.80 | 0.80 | 7 | 63 |
| SQL and relational DBs | 1 | 0.80 | 1.00 | 1 | 1.00 | 0.60 | 0.40 | 0.40 | 5 | 46 |
| Fine-tuning LLMs with LoRA | 1 | 0.80 | 1.00 | 1 | 0.90 | 0.80 | 0.80 | 0.80 | 5 | 62 |
| PyTorch computer vision | **0** | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 0 | 60 |
| FastAPI for REST APIs | 1 | 0.80 | 1.00 | 1 | 1.00 | 0.80 | 0.80 | 0.80 | 5 | 42 |
| LangGraph multi-agent | 1 | 0.60 | 1.00 | **0** | 1.00 | 0.80 | 0.60 | 0.80 | 5 | 58 |
| Docker for Python web apps | 1 | 0.80 | 1.00 | 1 | 0.83 | 0.80 | 0.80 | 0.80 | 5 | 52 |
| Git and GitHub Actions | 1 | 0.80 | 1.00 | 1 | 1.00 | 1.00 | 1.00 | 0.80 | 5 | 57 |

### Methodology

**Dataset.** 10 golden cases (beginner to advanced, a tight 2 h/week budget, and a vague goal). Each case defines expected topics with keyword aliases and prerequisite pairs. Run A used `learning-discovery-eval-v2`. Run B used `-v3`, where some cases also request a specific `target_duration_weeks`.

**Metrics.**
- **Topic coverage:** share of expected topics found in at least one stage. Matching uses stage title, skills and milestone only, never URLs.
- **Prerequisite order:** share of prerequisite pairs where the first topic appears in the same or an earlier stage. Only pairs where both topics were found are scored.
- **Week consistency:** `sum(stage weeks) == total_weeks`.
- **Link validity:** share of resource URLs that respond (HEAD, then GET fallback).
- **LLM-as-a-judge:** `qwen/qwen3.8-27b` at temperature 0 scores relevance, ordering and level fit from 1 to 5 (reported as score / 5).
- **Agent hops:** number of agent steps in the trace. A value above 5 means the search retry loop ran.
- **Run B only:** week target adherence, groundedness (roadmap URLs come from `ranked_resources`), resource uniqueness, and used-resource relevance (the evaluation agent's `relevance_score` for resources used in the roadmap).

**Baseline only.** Every case ran once (`n = 1`), so the results show a baseline, not run-to-run variance.

### Excluded Metrics

- **Run B:** all 10-run averages. 9 of 10 runs hit Groq's free-tier daily request quota (`429`) and were scored as zeros. Only the Git case completed, so it is reported as a sanity check.

### Limitations

- Topic coverage and prerequisite order depend on hand-written keyword aliases. Prerequisite order checks only 2 pairs per case, so its 1.00 is a weak signal.
- The judge scores cluster around 0.8. It catches clear outliers (such as the SQL case) but does not separate good roadmaps from mediocre ones.
- Run B is a single case. It confirms that explicit durations are honored and that `ranked_resources` is available for evaluation, but it says nothing about the other cases.
- Link validity checks that a URL responds, not that its content is relevant.

### Known Issues Found by the Evaluation

- **Parse crash:** the roadmap agent occasionally emits an invisible soft hyphen inside a JSON key, which causes a parsing failure (1 of 10 in Run A).
- **Duplicate resources:** the same URL is reused across stages (resource uniqueness 0.71 in Run B; up to 12 slots for 7 unique URLs in Run A).
- **Irrelevant resources:** the SQL roadmap included C# and Java resources that the evaluation agent approved.
- **Week mismatch:** one roadmap's stage weeks did not add up to its `total_weeks` (14 vs 12).

### Reproduce

```bash
# .env must contain GROQ_API_KEY and LANGSMITH_API_KEY
python langsmith_eval.py

# Small API quota: run in batches (keep repetitions at 1)
EVAL_LIMIT=3 EVAL_OFFSET=0 python langsmith_eval.py
EVAL_LIMIT=3 EVAL_OFFSET=3 python langsmith_eval.py

# Variance across repetitions (needs a paid or higher-quota tier)
EVAL_REPETITIONS=3 python langsmith_eval.py
```

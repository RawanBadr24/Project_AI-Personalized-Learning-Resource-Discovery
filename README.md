# AI Personalized Learning Resource Discovery

An intelligent, end-to-end learning path generator and resource discovery system powered by a **5-agent peer-to-peer LangGraph Swarm**, **Groq Cloud LLMs**, deterministic domain guardrails, persistent **SQLite** session storage, and a **Streamlit** web interface.

## Live Demo

Try the hosted web application directly in your browser without any local setup:

Live App:https://projectai-personalized-learning-resource-discovery-nmaawkaeucq.streamlit.app/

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

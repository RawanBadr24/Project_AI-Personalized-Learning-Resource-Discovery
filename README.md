# AI Personalized Learning Resource Discovery

An intelligent, end-to-end learning path generator and resource discovery system powered by a **5-agent peer-to-peer LangGraph Swarm**, **Groq Cloud LLMs**, deterministic domain guardrails, and persistent **SQLite** session storage.

## What This Project Does

Self-directed learners often struggle with fragmented tutorials, outdated courses, and unstructured study plans. This application solves that problem by taking a learner's specific goal, current experience level, weekly time commitment, target timeline, and preferred learning formats (such as YouTube videos, GitHub repositories, or official documentation) and orchestrating an autonomous multi-agent workflow to build a tailored curriculum.

Key capabilities include:
- **Multi-Source Resource Discovery:** Aggregates learning materials across YouTube, GitHub, and technical web documentation.
- **Automated Quality & Coverage Evaluation:** Scores every discovered resource against the learner's skill level and goal, automatically triggering a targeted search refinement loop if topic coverage falls short.
- **Anti-Hallucination & Workload Guardrails:** Enforces strict domain rules that strip unverified URLs, align recommendations with approved candidates, and balance weekly study hours across stages.
- **Multi-Topic Session Persistence:** Supports learner accounts and isolated conversation threads in SQLite so learners can manage multiple distinct learning tracks and follow up on existing roadmaps.
- **Clean PDF Roadmap Export:** Generates a formatted, downloadable PDF study guide containing stage objectives, curated links, and hands-on milestone projects.

---

## Swarm Workflow & Architecture

Instead of relying on a single monolithic prompt, the backend uses a **LangGraph Swarm** where five specialized agents collaborate through explicit `Command` handoffs and structured Pydantic outputs:

```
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
├── outputs/              # Exported PDF learning roadmaps
├── main.py               # Application entry point (start_learning_journey & CLI runner)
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
   Create a `.env` file in the project root containing your `GROQ_API_KEY` (and optional `TAVILY_API_KEY` or `LANGSMITH_*` keys). All runtime defaults—including Groq model names, the SQLite database path (`learners.db`), output directory (`outputs`), and maximum Swarm step limit (`12`)—are preconfigured in `infra/config.py` and can be overridden in `.env` if needed.

4. **Run the application:**
   ```terminal
   streamlit run app.py
   ```
   This registers or logs in a learner profile, runs the 5-agent Swarm workflow, prints the readable agent execution trace, saves the session to `learners.db`, and exports a clean PDF roadmap to `outputs/`.

---

## Running with Docker
## Windows (PowerShell): :

docker run --rm --pull always -p 8501:8501 --env-file .env -v "${PWD}/outputs:/app/outputs" -v "${PWD}/data:/app/data" rawan4/learningdiscovery:latest

## macOS / Linux (Bash):

docker run --rm --pull always -p 8501:8501 --env-file .env -v "$(pwd)/outputs:/app/outputs" -v "$(pwd)/data:/app/data" rawan4/learningdiscovery:latest

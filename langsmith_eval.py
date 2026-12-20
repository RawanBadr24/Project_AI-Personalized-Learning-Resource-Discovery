"""LangSmith evaluation harness for the 5-agent Learning Discovery Swarm.

Changes vs. the first version:
  * Dataset keys are consistent (`weekly_hours`) and the dataset is versioned (v2).
  * Topics have aliases and are matched per *stage* (title / skills / milestone),
    never against URLs or raw JSON. Ordering is only scored for pairs where both
    topics were found, so coverage and ordering are no longer double-penalised.
  * Duration is tested properly: cases request `target_duration_weeks` (some leave it
    unset to exercise the profile default of 12), roadmaps must honour it, and
    sum(stage weeks) must equal total_weeks.
  * New: groundedness / resource_uniqueness / used_resource_relevance, computed from the
    swarm's ranked_resources.
  * Judge: compact text input (no truncated JSON), small max_tokens (Groq counts it
    against the OTPM limit), retries on 429, and returns score=None on failure
    instead of 0 so errors don't pollute averages.
  * Link check: concurrent, HEAD then GET fallback, lists dead URLs.
  * New: platform_adherence, agent_hops, per-criterion judge scores,
    optional repetitions for variance (EVAL_REPETITIONS=3).
"""
import asyncio
import os
import re
from urllib.parse import urlparse

import httpx
from langchain_groq import ChatGroq
from langsmith import Client
from langsmith.evaluation import aevaluate
from pydantic import BaseModel, Field

from core.models import LearnerProfile
from infra.config import get_settings
from main import start_learning_journey

settings = get_settings()
DATASET_NAME = "learning-discovery-eval-v3"
# LearnerProfile has no `preferred_platforms` field (pydantic silently ignores extras), so the
# swarm never sees platform preferences. Platform checks and judge hints are skipped until you
# add the field (and use it in the search/rank agents).
PLATFORMS_SUPPORTED = "preferred_platforms" in LearnerProfile.model_fields
REPETITIONS = int(os.getenv("EVAL_REPETITIONS", "1"))  
MAX_AGENT_HOPS = 15  # loop guard for the swarm
LOW_RELEVANCE = 3  # your MIN_RELEVANCE_SCORE: resources scored <= this passed only barely

# --------------------------------------------------------------------------- #
# 1. Golden dataset
#    topics:        {topic: [aliases]}  (prefix-matched on word start, so "deploy"
#                   matches "deployment"; avoid very short aliases like "pr")
#    prerequisites: [[earlier_topic, later_topic], ...]
#    target_weeks:  (inputs, optional) -> LearnerProfile.target_duration_weeks. Cases without
#                   it exercise the profile default (12).
# --------------------------------------------------------------------------- #
EXAMPLES = [
    {
        "inputs": {"goal": "FastAPI for REST APIs", "current_level": "beginner",
                   "weekly_hours": 6, "preferred_platforms": ["YouTube", "GitHub"]},
        "outputs": {
            "topics": {
                "routes": ["route", "endpoint", "path operation", "router"],
                "pydantic": ["pydantic", "data validation", "request model"],
                "async": ["async", "await", "asynchronous", "concurren"],
                "database": ["database", "sqlalchemy", "sqlmodel", "orm", "postgres", "sql"],
                "deployment": ["deploy", "docker", "production", "hosting"],
            },
            "prerequisites": [["routes", "pydantic"], ["pydantic", "database"]],
        },
    },
    {
        "inputs": {"goal": "LangGraph Multi-Agent Systems", "current_level": "intermediate",
                   "weekly_hours": 8, "preferred_platforms": ["GitHub", "Web"]},
        "outputs": {
            "topics": {
                "state": ["state", "stategraph", "typeddict"],
                "nodes": ["node"],
                "edges": ["edge", "conditional routing", "routing"],
                "tools": ["tool", "function calling"],
                "memory": ["memory", "checkpoint", "persistence"],
            },
            "prerequisites": [["state", "nodes"], ["nodes", "edges"]],
        },
    },
    {
        "inputs": {"goal": "Docker for Python Web Apps", "current_level": "beginner",
                   "weekly_hours": 5, "target_weeks": 6, "preferred_platforms": ["YouTube", "Web"]},
        "outputs": {
            "topics": {
                "image": ["image"],
                "container": ["container"],
                "dockerfile": ["dockerfile"],
                "volume": ["volume", "persistent data", "bind mount"],
                "compose": ["compose", "multi-container"],
            },
            "prerequisites": [["image", "container"], ["dockerfile", "compose"]],
        },
    },
    {
        "inputs": {"goal": "Machine Learning with Scikit-Learn", "current_level": "beginner",
                   "weekly_hours": 7, "preferred_platforms": ["YouTube", "GitHub", "Hugging Face"]},
        "outputs": {
            "topics": {
                "preprocessing": ["preprocess", "scaling", "encoding", "data cleaning"],
                "split": ["split", "train-test", "train/test"],
                "classification": ["classif", "logistic regression", "random forest", "decision tree"],
                "evaluation": ["evaluat", "metric", "accuracy", "confusion matrix"],
                "tuning": ["tuning", "hyperparameter", "grid search", "gridsearch"],
            },
            "prerequisites": [["preprocessing", "classification"], ["classification", "evaluation"]],
        },
    },
    {
        "inputs": {"goal": "Fine-tuning LLMs with LoRA", "current_level": "advanced",
                   "weekly_hours": 10, "target_weeks": 4, "preferred_platforms": ["Hugging Face", "GitHub"]},
        "outputs": {
            "topics": {
                "dataset": ["dataset", "data preparation", "data prep"],
                "tokenizer": ["tokeniz"],
                "lora": ["lora", "peft", "low-rank", "qlora"],
                "training": ["train", "sft"],
                "evaluation": ["evaluat", "benchmark", "perplexity"],
            },
            "prerequisites": [["tokenizer", "lora"], ["lora", "evaluation"]],
        },
    },
    {
        "inputs": {"goal": "SQL and Relational Databases", "current_level": "beginner",
                   "weekly_hours": 4, "preferred_platforms": ["YouTube", "Web"]},
        "outputs": {
            "topics": {
                "select": ["select", "querying", "query"],
                "join": ["join"],
                "group by": ["group by", "aggregat"],
                "index": ["index"],
                "normalization": ["normaliz", "schema design", "database design"],
            },
            "prerequisites": [["select", "join"], ["join", "normalization"]],
        },
    },
    {
        "inputs": {"goal": "PyTorch Computer Vision", "current_level": "intermediate",
                   "weekly_hours": 8, "preferred_platforms": ["GitHub", "YouTube"]},
        "outputs": {
            "topics": {
                "tensor": ["tensor"],
                "dataset": ["dataset", "dataloader", "data loading"],
                "cnn": ["cnn", "convolution"],
                "transfer learning": ["transfer learning", "pretrained", "pre-trained"],
                "metrics": ["metric", "accuracy", "evaluat", "confusion matrix"],
            },
            "prerequisites": [["tensor", "cnn"], ["cnn", "transfer learning"]],
        },
    },
    {
        "inputs": {"goal": "Git and GitHub Actions CI/CD", "current_level": "beginner",
                   "weekly_hours": 3, "target_weeks": 8, "preferred_platforms": ["GitHub", "Web"]},
        "outputs": {
            "topics": {
                "commit": ["commit"],
                "branch": ["branch"],
                "pull request": ["pull request", "merge request", "code review"],
                "workflow": ["workflow", "github actions", "yaml", "ci/cd"],
                "secret": ["secret", "environment variable", "credential"],
            },
            "prerequisites": [["commit", "branch"], ["branch", "pull request"]],
        },
    },
    # Edge case: very tight time budget
    {
        "inputs": {"goal": "Learn Python from scratch fast", "current_level": "beginner",
                   "weekly_hours": 2, "target_weeks": 20, "preferred_platforms": ["YouTube"]},
        "outputs": {
            "topics": {
                "variables": ["variable", "data type"],
                "loops": ["loop", "while", "iteration", "control flow"],
                "functions": ["function"],
                "lists": ["list", "dictionar", "data structure", "tuple"],
                "oop": ["oop", "object-oriented", "object oriented", "class"],
            },
            "prerequisites": [["variables", "functions"], ["functions", "oop"]],
        },
    },
    # Edge case: vague goal
    {
        "inputs": {"goal": "AI automation", "current_level": "intermediate",
                   "weekly_hours": 6, "preferred_platforms": ["Web", "GitHub"]},
        "outputs": {
            "topics": {
                "api": ["api", "webhook", "http"],
                "workflow": ["workflow", "automation", "n8n", "zapier", "pipeline"],
                "llm": ["llm", "language model", "gpt", "prompt"],
                "agent": ["agent"],
                "deployment": ["deploy", "production", "hosting", "schedul"],
            },
            "prerequisites": [["api", "workflow"], ["llm", "agent"]],
        },
    },
]


def ensure_dataset(client: Client) -> None:
    """Create the dataset if missing. Set RESET_DATASET=1 to rebuild it from EXAMPLES."""
    exists = client.has_dataset(dataset_name=DATASET_NAME)
    if exists and os.getenv("RESET_DATASET") == "1":
        client.delete_dataset(dataset_name=DATASET_NAME)
        exists = False
    if not exists:
        dataset = client.create_dataset(
            dataset_name=DATASET_NAME,
            description="Golden evaluation set for the 5-agent Learning Discovery Swarm",
        )
        client.create_examples(dataset_id=dataset.id, examples=EXAMPLES)


# --------------------------------------------------------------------------- #
# 2. Helpers
# --------------------------------------------------------------------------- #
def _stages(outputs: dict) -> list[dict]:
    roadmap = outputs.get("roadmap")
    if isinstance(roadmap, dict) and isinstance(roadmap.get("stages"), list):
        return roadmap["stages"]
    return []


def _stage_text(stage: dict) -> str:
    """Only the fields that describe *what is learned*; URLs are deliberately excluded."""
    skills = stage.get("objective_skills", [])
    skills = skills if isinstance(skills, list) else [str(skills)]
    parts = [str(stage.get("stage_title", "")), str(stage.get("milestone_project", "")), *map(str, skills)]
    return " ".join(parts).lower()


def _first_stage_with(stage_texts: list[str], aliases: list[str]) -> int | None:
    patterns = [re.compile(r"\b" + re.escape(a.lower())) for a in aliases]
    for i, text in enumerate(stage_texts):
        if any(p.search(text) for p in patterns):
            return i
    return None


def _urls(outputs: dict) -> list[str]:
    seen: dict[str, None] = {}
    for s in _stages(outputs):
        for url in s.get("resource_urls", []) or []:
            if url:
                seen[url] = None
    return list(seen)


def render_roadmap(outputs: dict) -> str:
    """Compact text version for the judge (no JSON syntax, no truncation mid-stage)."""
    roadmap = outputs.get("roadmap") or {}
    lines = [f"Total weeks: {roadmap.get('total_weeks')}"]
    for s in _stages(outputs):
        skills = s.get("objective_skills", [])
        skills = "; ".join(map(str, skills)) if isinstance(skills, list) else str(skills)
        title = str(s.get("stage_title", ""))
        label = title if title.lower().startswith("stage") else f"Stage {s.get('stage_number')}: {title}"
        lines.append(
            f"{label} ({s.get('duration_weeks')}w)\n"
            f"  skills: {skills}\n"
            f"  milestone: {s.get('milestone_project') or '-'}\n"
            f"  resources: {', '.join(s.get('resource_urls', []) or []) or '-'}"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# 3. Target wrapper around the swarm
# --------------------------------------------------------------------------- #
async def target(inputs: dict) -> dict:
    extra: dict = {}
    if inputs.get("target_weeks"):
        extra["target_duration_weeks"] = inputs["target_weeks"]
    if PLATFORMS_SUPPORTED:
        extra["preferred_platforms"] = inputs["preferred_platforms"]
    profile = LearnerProfile(
        learner_id="langsmith_eval",
        goal=inputs["goal"],
        current_level=inputs["current_level"],
        hours_per_week=inputs["weekly_hours"],
        **extra,
    )
    try:
        result = await start_learning_journey(profile)
    except Exception as e:  # keep the experiment going; schema_pass will score 0
        return {"thread_id": "", "roadmap": None, "ranked_resources": [], "trace": [],
                "error": f"{type(e).__name__}: {e}"}

    # start_learning_journey returns (thread_id, state_dict)
    if isinstance(result, tuple):
        thread_id = result[0]
        state = result[1] if len(result) > 1 and isinstance(result[1], dict) else {}
    elif isinstance(result, dict):
        thread_id, state = result.get("thread_id", ""), result
    else:
        thread_id, state = "", {"roadmap": result}

    def dump(x):
        return x.model_dump() if hasattr(x, "model_dump") else x

    return {
        "thread_id": str(thread_id),
        "roadmap": dump(state.get("roadmap")),
        "ranked_resources": [dump(r) for r in state.get("ranked_resources") or []],
        "trace": state.get("trace", []),
    }


# --------------------------------------------------------------------------- #
# 4. Deterministic evaluators
# --------------------------------------------------------------------------- #
def schema_pass(outputs: dict) -> dict:
    stages = _stages(outputs)
    ok = bool(stages) and all(
        s.get("stage_title") and isinstance(s.get("resource_urls"), list) for s in stages
    )
    return {"key": "schema_pass", "score": 1.0 if ok else 0.0, "comment": outputs.get("error", "")}


def topic_coverage(outputs: dict, reference_outputs: dict) -> dict:
    """Share of expected topics that appear in at least one stage."""
    topics = reference_outputs.get("topics", {})
    texts = [_stage_text(s) for s in _stages(outputs)]
    if not texts:
        return {"key": "topic_coverage", "score": 0.0}
    found = {t: _first_stage_with(texts, al) for t, al in topics.items()}
    missing = [t for t, idx in found.items() if idx is None]
    return {
        "key": "topic_coverage",
        "score": round((len(topics) - len(missing)) / len(topics), 3),
        "comment": f"missing: {missing}" if missing else "all topics found",
    }


def prereq_order(outputs: dict, reference_outputs: dict) -> dict:
    """Share of prerequisite pairs in correct order. Only pairs where both topics
    were found are scored (missing topics are topic_coverage's job)."""
    topics = reference_outputs.get("topics", {})
    texts = [_stage_text(s) for s in _stages(outputs)]
    if not texts:
        return {"key": "prereq_order", "score": 0.0}
    scored = ok = 0
    violations = []
    for first, second in reference_outputs.get("prerequisites", []):
        i1 = _first_stage_with(texts, topics.get(first, [first]))
        i2 = _first_stage_with(texts, topics.get(second, [second]))
        if i1 is None or i2 is None:
            continue
        scored += 1
        if i1 <= i2:
            ok += 1
        else:
            violations.append(f"{second}(stage {i2 + 1}) before {first}(stage {i1 + 1})")
    if scored == 0:
        return {"key": "prereq_order", "score": None, "comment": "no pair fully found"}
    return {
        "key": "prereq_order",
        "score": round(ok / scored, 3),
        "comment": "; ".join(violations) or f"{ok}/{scored} pairs ok",
    }


def week_consistency(outputs: dict) -> dict:
    """Stage durations must add up to the roadmap's own total_weeks."""
    roadmap = outputs.get("roadmap")
    stages = _stages(outputs)
    if not stages or not isinstance(roadmap, dict) or roadmap.get("total_weeks") is None:
        return {"key": "week_consistency", "score": 0.0, "comment": "missing stages/total_weeks"}
    stage_sum = sum(s.get("duration_weeks", 0) for s in stages)
    total = roadmap["total_weeks"]
    return {"key": "week_consistency", "score": 1.0 if stage_sum == total else 0.0,
            "comment": f"sum={stage_sum}w, total_weeks={total}w"}


def week_target_adherence(inputs: dict, outputs: dict) -> dict:
    """total_weeks must equal the requested target_duration_weeks (skipped for default cases)."""
    want = inputs.get("target_weeks")
    if want is None:
        return {"key": "week_target_adherence", "score": None, "comment": "default case (no target)"}
    roadmap = outputs.get("roadmap")
    got = roadmap.get("total_weeks") if isinstance(roadmap, dict) else None
    return {"key": "week_target_adherence", "score": 1.0 if got == want else 0.0,
            "comment": f"requested {want}w, got {got}w"}


async def _is_live(http: httpx.AsyncClient, url: str) -> bool:
    try:
        r = await http.head(url)
        if r.status_code < 400:
            return True
        async with http.stream("GET", url) as r2:  # many sites reject HEAD
            return r2.status_code < 400
    except httpx.HTTPError:
        return False


async def link_validity(outputs: dict) -> dict:
    urls = _urls(outputs)
    if not urls:
        return {"key": "link_validity", "score": 0.0, "comment": "no resource URLs"}
    sem = asyncio.Semaphore(5)
    headers = {"User-Agent": "Mozilla/5.0 (compatible; roadmap-eval/1.0)"}
    async with httpx.AsyncClient(timeout=8.0, follow_redirects=True, headers=headers) as http:
        async def check(u: str) -> bool:
            async with sem:
                return await _is_live(http, u)
        alive = await asyncio.gather(*(check(u) for u in urls))
    dead = [u for u, ok in zip(urls, alive) if not ok]
    return {"key": "link_validity", "score": round(sum(alive) / len(urls), 3),
            "comment": f"{sum(alive)}/{len(urls)} live" + (f"; dead: {dead}" if dead else "")}


PLATFORM_DOMAINS = {"youtube": ("youtube.com", "youtu.be"), "github": ("github.com",),
                    "hugging face": ("huggingface.co",)}


def platform_adherence(inputs: dict, outputs: dict) -> dict:
    """Share of resources hosted on a preferred platform (skipped if 'Web' = anything goes)."""
    if not PLATFORMS_SUPPORTED:
        return {"key": "platform_adherence", "score": None,
                "comment": "LearnerProfile has no preferred_platforms field"}
    prefs = [p.lower() for p in inputs["preferred_platforms"]]
    if "web" in prefs:
        return {"key": "platform_adherence", "score": None, "comment": "'Web' allows any domain"}
    domains = tuple(d for p in prefs for d in PLATFORM_DOMAINS.get(p, ()))
    urls = _urls(outputs)
    if not urls:
        return {"key": "platform_adherence", "score": 0.0, "comment": "no resource URLs"}
    def match(u: str) -> bool:
        host = urlparse(u).netloc.lower()
        return any(host == d or host.endswith("." + d) for d in domains)
    hits = sum(match(u) for u in urls)
    return {"key": "platform_adherence", "score": round(hits / len(urls), 3),
            "comment": f"{hits}/{len(urls)} on {prefs}"}


def agent_hops(outputs: dict) -> dict:
    """Swarm health: number of agent steps, and a loop guard."""
    n = len(outputs.get("trace", []) or [])
    return {"key": "agent_hops", "score": float(n),
            "comment": "OK" if n <= MAX_AGENT_HOPS else f"exceeds loop guard ({MAX_AGENT_HOPS})"}


def groundedness(outputs: dict) -> dict:
    """Roadmap URLs must come from the swarm's ranked resources (no hallucinated links)."""
    ranked = outputs.get("ranked_resources") or []
    urls = _urls(outputs)
    if not ranked:
        return {"key": "groundedness", "score": None, "comment": "no ranked_resources in state"}
    if not urls:
        return {"key": "groundedness", "score": 0.0, "comment": "no resource URLs"}
    known = {r.get("url") for r in ranked}
    bad = [u for u in urls if u not in known]
    return {"key": "groundedness", "score": round((len(urls) - len(bad)) / len(urls), 3),
            "comment": f"ungrounded: {bad}" if bad else "all URLs come from ranked_resources"}


def resource_uniqueness(outputs: dict) -> dict:
    """Unique URLs / total URL slots across stages (duplicates pad the roadmap)."""
    slots = [u for s in _stages(outputs) for u in (s.get("resource_urls") or []) if u]
    if not slots:
        return {"key": "resource_uniqueness", "score": 0.0, "comment": "no resource URLs"}
    return {"key": "resource_uniqueness", "score": round(len(set(slots)) / len(slots), 3),
            "comment": f"{len(set(slots))} unique of {len(slots)}"}


def used_resource_relevance(outputs: dict) -> dict:
    """Mean evaluation-agent relevance_score (1-5, scaled to 0-1) of resources used in the roadmap."""
    by_url = {r.get("url"): r for r in outputs.get("ranked_resources") or []}
    used = [u for u in _urls(outputs) if u in by_url and by_url[u].get("relevance_score") is not None]
    if not used:
        return {"key": "used_resource_relevance", "score": None, "comment": "no matched resources"}
    scores = [by_url[u]["relevance_score"] for u in used]
    low = [u for u in used if by_url[u]["relevance_score"] <= LOW_RELEVANCE]
    return {"key": "used_resource_relevance", "score": round(sum(scores) / (5 * len(scores)), 3),
            "comment": f"borderline-relevance used: {low}" if low else f"{len(scores)} resources scored"}


# --------------------------------------------------------------------------- #
# 5. LLM-as-a-judge (backup Groq model)
# --------------------------------------------------------------------------- #
class JudgeScore(BaseModel):
    relevance: int = Field(ge=1, le=5, description="Relevance of the resources to the goal")
    ordering: int = Field(ge=1, le=5, description="Logical progression of stages")
    level_fit: int = Field(ge=1, le=5, description="Fit for the learner's current level")
    time_fit: int = Field(ge=1, le=5, description="Realistic for the learner's weekly hours and total weeks")
    reasoning: str = Field(description="One sentence, max 25 words")


# max_tokens matters: Groq checks it against the output-tokens-per-minute limit,
# so a small cap avoids "Request too large" 429s. If the model supports it, also try
# model_kwargs={"reasoning_effort": "none"} to skip hidden thinking tokens.
judge_llm = ChatGroq(
    model=settings.backup_groq_model,
    api_key=settings.groq_api_key,
    temperature=0.0,
    max_tokens=300,
).with_structured_output(JudgeScore)


async def llm_judge(inputs: dict, outputs: dict) -> dict:
    if not _stages(outputs):
        return {"key": "llm_judge_avg", "score": None, "comment": "no roadmap to judge"}
    ctx = f"Weekly hours: {inputs['weekly_hours']}\n"
    ctx += (f"Requested duration: {inputs['target_weeks']} weeks\n"
            if inputs.get("target_weeks") else "Requested duration: not specified\n")
    if PLATFORMS_SUPPORTED:  # don't penalise the swarm for a preference it was never given
        ctx += f"Preferred platforms: {', '.join(inputs['preferred_platforms'])}\n"
    prompt = (
        "You are a strict reviewer of learning roadmaps. Score each criterion 1-5.\n"
        f"Goal: {inputs['goal']}\nLevel: {inputs['current_level']}\n"
        f"{ctx}\n"
        f"Roadmap:\n{render_roadmap(outputs)}"
    )
    last_error = ""
    for attempt in range(4):
        try:
            v = await judge_llm.ainvoke(prompt)
            scores = {"relevance": v.relevance, "ordering": v.ordering,
                      "level_fit": v.level_fit, "time_fit": v.time_fit}
            results = [{"key": f"judge_{k}", "score": round(s / 5, 3)} for k, s in scores.items()]
            results.append({"key": "llm_judge_avg",
                            "score": round(sum(scores.values()) / 20, 3),
                            "comment": v.reasoning})
            return {"results": results}
        except Exception as e:
            last_error = str(e)
            if "429" in last_error:
                await asyncio.sleep(20 * (attempt + 1))  # per-minute limit: wait it out
                continue
            break
    # score=None -> LangSmith shows the failure but it does not count as a 0 in averages
    return {"key": "llm_judge_avg", "score": None, "comment": f"Judge failed: {last_error[:300]}"}


# --------------------------------------------------------------------------- #
# 6. Run
# --------------------------------------------------------------------------- #
async def main() -> None:
    client = Client()
    ensure_dataset(client)
    results = await aevaluate(
        target,
        data=DATASET_NAME,
        evaluators=[
            schema_pass, topic_coverage, prereq_order, week_consistency, week_target_adherence,
            link_validity, platform_adherence, groundedness, resource_uniqueness,
            used_resource_relevance, agent_hops, llm_judge,
        ],
        experiment_prefix="swarm-primary-vs-qwen-judge",
        num_repetitions=REPETITIONS,
        max_concurrency=1,  # gentle on Groq rate limits
    )
    print("Experiment complete:", results.experiment_name)


if __name__ == "__main__":
    asyncio.run(main())
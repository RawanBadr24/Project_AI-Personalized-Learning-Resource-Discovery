"""
LangGraph Swarm workers containing:
1. SwarmState TypedDict & AgentName routing types
2. Primary (openai/gpt-oss-20b) + backup (qwen/qwen3.8-27b) structured LLM helper
3. Five peer-to-peer Command agent nodes:
   information_agent -> searching_agent <-> evaluation_agent -> ranking_agent -> roadmap_agent
"""

import uuid
from typing import Annotated, Literal
from typing_extensions import TypedDict
from langgraph.graph import END
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph.message import add_messages
from langgraph.types import Command
from pydantic import BaseModel, Field
from Agents.tools import save_learner_session, search_all_sources
from core.models import (
    DiscoveryResult,
    EvaluatedResource,
    EvaluationReport,
    LearnerProfile,
    LearnerSession,
    LearningRoadmap,
    OutputBySearch,
    RankedResource,
)
from core.rules import (
    Approval_Consistency,
    Enforce_Stage_Workload,
    Resolve_Fallback_Queries,
    Should_Retry_Search,
    Strip_Hallucinated_Urls,
    Top_Ranked_Resources,
)

from infra.llm import get_structured_llm
# =====================================================================
# 1. SWARM STATE & ROUTING TYPES
# =====================================================================

AgentName = Literal[
    "information_agent",
    "searching_agent",
    "evaluation_agent",
    "ranking_agent",
    "roadmap_agent",
]


class SwarmState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    active_agent: AgentName
    thread_id: str
    profile: LearnerProfile
    search_queries: list[str]
    search_attempts: int
    candidate_resources: list[OutputBySearch]
    evaluation: EvaluationReport | None
    evaluated_resources: list[EvaluatedResource]
    ranked_resources: list[RankedResource]
    roadmap: LearningRoadmap | None
    trace: list[str]


# =====================================================================
# 2. OLLAMA PRIMARY + BACKUP STRUCTURED OUTPUT HELPER
# =====================================================================



class SearchPlan(BaseModel):
    updated_goal: str = Field(..., description="Clarified learning goal")
    search_queries: list[str] = Field(
        ..., min_length=1, max_length=4, description="Targeted search queries"
    )


class RankedOutput(BaseModel):
    ranked_resources: list[RankedResource] = Field(default_factory=list)


# =====================================================================
# 3. FIVE PEER-TO-PEER SWARM AGENT NODES
# =====================================================================

async def information_agent(state: SwarmState) -> Command[Literal["searching_agent"]]:
    """Clarifies the learner's goal/follow-up intent and builds targeted search queries."""
    profile = state["profile"]
    latest_user_msg = ""
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            latest_user_msg = str(msg.content)
            break

    planner = get_structured_llm(SearchPlan)
    prompt = [
        SystemMessage(
            content=(
                "You are the Information & Query Planning Agent. Given a learner's profile and "
                "latest message, produce 2 to 4 concise, high-signal search queries tailored to their "
                "level and preferred formats."
            )
        ),
        HumanMessage(
            content=(
                f"Learner Profile: {profile.model_dump_json()}\n"
                f"Latest Request: {latest_user_msg or profile.goal}"
            )
        ),
    ]

    plan: SearchPlan = await planner.ainvoke(prompt)
    updated_profile = profile.model_copy(update={"goal": plan.updated_goal or profile.goal})
    trace = [*state.get("trace", []), "information_agent"]

    return Command(
        goto="searching_agent",
        update={
            "active_agent": "searching_agent",
            "profile": updated_profile,
            "search_queries": plan.search_queries,
            "search_attempts": 0,
            "candidate_resources": [],
            "evaluation": None,
            "evaluated_resources": [],
            "ranked_resources": [],
            "roadmap": None,
            "trace": trace,
            "messages": [AIMessage(content=f"[information_agent] Planned queries: {plan.search_queries}")],
        },
    )


async def searching_agent(state: SwarmState) -> Command[Literal["evaluation_agent"]]:
    """Runs async multi-source search and deduplicates candidate_resources."""
    queries = state.get("search_queries", [])
    attempts = state.get("search_attempts", 0) + 1
    existing = state.get("candidate_resources", [])

    fresh_results = await search_all_sources(queries)

    seen_urls = {res.url.rstrip("/") for res in existing}
    merged_candidates = list(existing)
    for res in fresh_results:
        norm = res.url.rstrip("/")
        if norm not in seen_urls:
            seen_urls.add(norm)
            merged_candidates.append(res)

    trace = [*state.get("trace", []), f"searching_agent(attempt={attempts})"]

    return Command(
        goto="evaluation_agent",
        update={
            "active_agent": "evaluation_agent",
            "search_attempts": attempts,
            "candidate_resources": merged_candidates,
            "trace": trace,
            "messages": [
                AIMessage(
                    content=f"[searching_agent] Attempt {attempts}: collected {len(merged_candidates)} total candidates."
                )
            ],
        },
    )


async def evaluation_agent(
    state: SwarmState,
) -> Command[Literal["searching_agent", "ranking_agent"]]:
    """Scores candidate resources, enforces Approval_Consistency, and decides whether to retry search."""
    profile = state["profile"]
    candidates = state.get("candidate_resources", [])
    attempts = state.get("search_attempts", 1)

    evaluator = get_structured_llm(EvaluationReport)
    candidates_payload = [
        {
            "platform": c.platform,
            "title": c.title,
            "url": c.url,
            "description": c.description[:220],
        }
        for c in candidates[:12]
    ]

    prompt = [
        SystemMessage(
            content=(
                "You are the Quality Evaluation Agent. Score each candidate resource (1-5) for relevance "
                "to the learner's goal and level, set is_approved accurately, compute overall coverage_score (1-5), "
                "and indicate if more_search_needed is required along with refined_queries."
            )
        ),
        HumanMessage(
            content=(
                f"Learner Profile: {profile.model_dump_json()}\n"
                f"Candidate Resources: {candidates_payload}"
            )
        ),
    ]

    raw_report: EvaluationReport = await evaluator.ainvoke(prompt)

    by_url = {c.url.rstrip("/"): c for c in candidates}
    hydrated_items: list[EvaluatedResource] = []
    for item in raw_report.evaluated_resources:
        orig = by_url.get(item.url.rstrip("/"))
        if orig:
            hydrated_items.append(
                item.model_copy(
                    update={
                        "platform": orig.platform,
                        "title": orig.title,
                        "url": orig.url,
                        "description": orig.description,
                    }
                )
            )
        else:
            hydrated_items.append(item)

    hydrated_report = raw_report.model_copy(update={"evaluated_resources": hydrated_items})
    clean_report = Approval_Consistency(hydrated_report)
    trace = [*state.get("trace", []), "evaluation_agent"]

    if Should_Retry_Search(clean_report.coverage_score, clean_report.more_search_needed, attempts):
        next_queries = Resolve_Fallback_Queries(clean_report, profile)
        return Command(
            goto="searching_agent",
            update={
                "active_agent": "searching_agent",
                "evaluation": clean_report,
                "evaluated_resources": clean_report.evaluated_resources,
                "search_queries": next_queries,
                "trace": trace,
                "messages": [
                    AIMessage(
                        content=f"[evaluation_agent] Coverage {clean_report.coverage_score}/5 -> retrying search with {next_queries}"
                    )
                ],
            },
        )

    return Command(
        goto="ranking_agent",
        update={
            "active_agent": "ranking_agent",
            "evaluation": clean_report,
            "evaluated_resources": clean_report.evaluated_resources,
            "trace": trace,
            "messages": [
                AIMessage(
                    content=f"[evaluation_agent] Approved {sum(r.is_approved for r in clean_report.evaluated_resources)} resources -> handing off to ranking_agent."
                )
            ],
        },
    )


async def ranking_agent(state: SwarmState) -> Command[Literal["roadmap_agent"]]:
    """Ranks approved resources and applies Top_Ranked_Resources."""
    profile = state["profile"]
    approved = [r for r in state.get("evaluated_resources", []) if r.is_approved]

    if not approved:
        trace = [*state.get("trace", []), "ranking_agent(empty)"]
        return Command(
            goto="roadmap_agent",
            update={
                "active_agent": "roadmap_agent",
                "ranked_resources": [],
                "trace": trace,
            },
        )

    ranker = get_structured_llm(RankedOutput)
    prompt = [
        SystemMessage(
            content=(
                "You are the Resource Ranking Agent. Order the approved resources from rank=1 (best starting point) "
                "upwards based on learner level, preferred formats, and logical progression, providing a clear "
                "ranking_reason for each."
            )
        ),
        HumanMessage(
            content=(
                f"Learner Profile: {profile.model_dump_json()}\n"
                f"Approved Resources: {[r.model_dump() for r in approved]}"
            )
        ),
    ]

    ranked_resp: RankedOutput = await ranker.ainvoke(prompt)

    approved_by_url = {r.url.rstrip("/"): r for r in approved}
    verified_ranked: list[RankedResource] = []
    for item in ranked_resp.ranked_resources:
        orig = approved_by_url.get(item.url.rstrip("/"))
        if orig:
            verified_ranked.append(
                RankedResource(
                    **orig.model_dump(),
                    rank=item.rank,
                    ranking_reason=item.ranking_reason,
                )
            )

    top_ranked = Top_Ranked_Resources(verified_ranked)
    trace = [*state.get("trace", []), "ranking_agent"]

    return Command(
        goto="roadmap_agent",
        update={
            "active_agent": "roadmap_agent",
            "ranked_resources": top_ranked,
            "trace": trace,
            "messages": [
                AIMessage(content=f"[ranking_agent] Selected top {len(top_ranked)} ranked resources.")
            ],
        },
    )


async def roadmap_agent(state: SwarmState) -> Command[Literal["__end__"]]:
    """Builds the week-by-week roadmap, enforces URL & workload rules, and saves the session."""
    profile = state["profile"]
    ranked = state.get("ranked_resources", [])

    architect = get_structured_llm(LearningRoadmap)
    prompt = [
        SystemMessage(
            content=(
                "You are the Curriculum Roadmap Agent. Organize the provided ranked_resources into a structured "
                "week-by-week LearningRoadmap matching target_duration_weeks and hours_per_week. "
                "Only include exact URLs from ranked_resources inside each stage's resource_urls."
            )
        ),
        HumanMessage(
            content=(
                f"Learner Profile: {profile.model_dump_json()}\n"
                f"Ranked Resources: {[r.model_dump() for r in ranked]}"
            )
        ),
    ]

    raw_roadmap: LearningRoadmap = await architect.ainvoke(prompt)

    no_fake_urls = Strip_Hallucinated_Urls(raw_roadmap, ranked)
    paced_roadmap = Enforce_Stage_Workload(no_fake_urls, profile)
    trace = [*state.get("trace", []), "roadmap_agent"]

    thread_id = state.get("thread_id") or str(uuid.uuid4())
    evaluation = state.get("evaluation") or EvaluationReport(
        evaluated_resources=[],
        coverage_score=1,
        missing_topics=[],
        more_search_needed=False,
        refined_queries=[],
    )

    discovery_result = DiscoveryResult(
        profile=profile,
        evaluation=evaluation,
        ranked_resources=ranked,
        roadmap=paced_roadmap,
        trace=trace,
    )

    await save_learner_session(
        LearnerSession(
            thread_id=thread_id,
            learner_id=profile.learner_id,
            topic_title=profile.goal,
            result=discovery_result,
        )
    )

    return Command(
        goto=END,
        update={
            "roadmap": paced_roadmap,
            "trace": trace,
            "messages": [
                AIMessage(content=f"[roadmap_agent] Completed roadmap: {paced_roadmap.title}")
            ],
        },
    )
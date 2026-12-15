"""
End-to-end verification script for:
1. core/models.py  (Pydantic validation & URL checks)
2. core/rules.py   (Deterministic business rules & workload enforcement)
3. Agents/tools.py (Async SQLite auth, multi-topic sessions, live search, fpdf2 PDF export)
4. Agents/worker.py & main.py (Full 5-agent Swarm flow with mocked structured LLM outputs)
"""

import asyncio
from pathlib import Path
from unittest.mock import patch

from pydantic import ValidationError
from infra.llm import get_structured_llm
from Agents.workers import RankedOutput, SearchPlan
from Agents.tools import (
    generate_roadmap_pdf,
    init_db,
    list_learner_sessions,
    load_learner_session,
    login_learner,
    register_learner,
    save_learner_profile,
    search_all_sources,
)
from core.models import (
    EvaluatedResource,
    EvaluationReport,
    LearnerProfile,
    LearningRoadmap,
    OutputBySearch,
    RankedResource,
    RoadmapStage,
)
from core.rules import (
    Approval_Consistency,
    Enforce_Stage_Workload,
    Resolve_Fallback_Queries,
    Should_Retry_Search,
    Strip_Hallucinated_Urls,
    Top_Ranked_Resources,
)
from main import start_learning_journey


# =====================================================================
# TEST 1: PYDANTIC MODELS (core/models.py)
# =====================================================================
def test_models() -> LearnerProfile:
    print("=== 1. Testing core/models.py ===")
    profile = LearnerProfile(
        learner_id="test_user_001",
        goal="Learn Machine Learning from scratch",
        current_level="beginner",
        preferred_formats=["GitHub", "YouTube", "Web"],
        hours_per_week=6,
        target_duration_weeks=4,
        current_skills=["Python"],
        language="English",
    )
    assert profile.hours_per_week == 6

    # Verify invalid URL is rejected
    try:
        OutputBySearch(
            platform="Web",
            title="Bad Link",
            url="not-a-valid-url",
            description="Should fail",
        )
        raise AssertionError("Expected ValidationError for invalid URL!")
    except ValidationError:
        print("  [PASS] Invalid URL rejected by OutputBySearch.")

    print("  [PASS] LearnerProfile & OutputBySearch validated.\n")
    return profile


# =====================================================================
# TEST 2: DETERMINISTIC RULES (core/rules.py)
# =====================================================================
def test_rules(profile: LearnerProfile) -> None:
    print("=== 2. Testing core/rules.py ===")

# 2a. Approval_Consistency (strict gate: is_approved AND relevance_score >= MIN_RELEVANCE_SCORE)
    res_high_approved = EvaluatedResource(
        platform="GitHub",
        title="scikit-learn/scikit-learn",
        url="https://github.com/scikit-learn/scikit-learn",
        description="ML in Python",
        relevance_score=5,
        level_fit="beginner",
        reason="Core library",
        is_approved=True,
    )
    res_low_approved = EvaluatedResource(
        platform="Web",
        title="Unrelated Blog",
        url="https://example.com/unrelated",
        description="Cooking recipes",
        relevance_score=1,
        level_fit="beginner",
        reason="Off topic",
        is_approved=True,  # Score < MIN_RELEVANCE_SCORE -> rule should flip to False
    )
    res_high_rejected = EvaluatedResource(
        platform="Web",
        title="Advanced Research Paper",
        url="https://example.com/phd-paper",
        description="Dense theory",
        relevance_score=5,
        level_fit="advanced",
        reason="Too advanced for beginner",
        is_approved=False,  # Intentionally rejected by evaluator -> rule should keep False
    )
    report = EvaluationReport(
        evaluated_resources=[res_high_approved, res_low_approved, res_high_rejected],
        coverage_score=2,
        missing_topics=["neural networks"],
        more_search_needed=True,
        refined_queries=[],
    )
    fixed_report = Approval_Consistency(report)
    assert fixed_report.evaluated_resources[0].is_approved is True
    assert fixed_report.evaluated_resources[1].is_approved is False
    assert fixed_report.evaluated_resources[2].is_approved is False
    print("  [PASS] Approval_Consistency enforced strict approval gate.")



    # 2b. Should_Retry_Search & Resolve_Fallback_Queries
    assert Should_Retry_Search(coverage_score=2, more_search_needed=True, attempts=1) is True
    assert Should_Retry_Search(coverage_score=2, more_search_needed=True, attempts=2) is False
    fallback_qs = Resolve_Fallback_Queries(fixed_report, profile)
    assert len(fallback_qs) >= 1
    print(f"  [PASS] Should_Retry_Search & Resolve_Fallback_Queries -> {fallback_qs}")

    # 2c. Strip_Hallucinated_Urls & Enforce_Stage_Workload
    valid_ranked = [
        RankedResource(
            platform="GitHub",
            title="ML Repo",
            url="https://github.com/scikit-learn/scikit-learn",
            description="Repo",
            relevance_score=5,
            level_fit="beginner",
            reason="Great",
            is_approved=True,
            rank=1,
            ranking_reason="Start here",
        )
    ]
    top = Top_Ranked_Resources(valid_ranked)
    assert len(top) == 1

    raw_roadmap = LearningRoadmap(
        title="ML 4-Week Plan",
        summary="Hands-on ML",
        total_weeks=4,
        stages=[
            RoadmapStage(
    stage_number=1,
    stage_title="Foundations",
    duration_weeks=1,
    objective_skills=["Learn supervised learning"],
    resource_urls=[
        "https://github.com/scikit-learn/scikit-learn",
        "https://fake-hallucinated-site.com/ghost",
    ],
    milestone_project="Train Iris classifier",
    )
        ],
    )
    clean_roadmap = Strip_Hallucinated_Urls(raw_roadmap, valid_ranked)
    assert "https://fake-hallucinated-site.com/ghost" not in clean_roadmap.stages[0].resource_urls
    paced_roadmap = Enforce_Stage_Workload(clean_roadmap, profile)
    assert paced_roadmap.total_weeks >= 1
    print("  [PASS] Strip_Hallucinated_Urls & Enforce_Stage_Workload enforced.\n")


# =====================================================================
# TEST 3: SQLITE AUTH, MULTI-TOPIC SESSIONS & LIVE SEARCH (Agents/tools.py)
# =====================================================================
async def test_tools(profile: LearnerProfile) -> None:
    print("=== 3. Testing Agents/tools.py ===")
    test_db = "test_learners.db"
    if Path(test_db).exists():
        Path(test_db).unlink()

    await init_db(test_db)

    # Register & Login
    registered = await register_learner("MomenaTest", "Secret123!", profile, db_path=test_db)
    logged_in = await login_learner("momenatest", "Secret123!", db_path=test_db)
    assert logged_in is not None and logged_in.learner_id == registered.learner_id
    wrong_pw = await login_learner("momenatest", "WrongPass", db_path=test_db)
    assert wrong_pw is None
    print("  [PASS] SQLite register_learner & login_learner verified.")

    # Update Profile
    updated = registered.model_copy(update={"hours_per_week": 10})
    await save_learner_profile(updated, db_path=test_db)
    reloaded = await login_learner("momenatest", "Secret123!", db_path=test_db)
    assert reloaded is not None and reloaded.hours_per_week == 10
    print("  [PASS] save_learner_profile updated hours_per_week.")

    # Live Search (GitHub + Hugging Face work even without API keys; YouTube/Tavily use .env if set)
    live_results = await search_all_sources(["scikit-learn tutorial"])
    print(f"  [PASS] search_all_sources returned {len(live_results)} deduplicated live resources.")
    for item in live_results[:3]:
        print(f"         - [{item.platform}] {item.title} ({item.url})")

    # Clean up temporary test DB
    if Path(test_db).exists():
        Path(test_db).unlink()
    print()


# =====================================================================
# TEST 4: FULL 5-AGENT SWARM GRAPH WITH MOCKED LLMs (Agents/worker.py + main.py)
# =====================================================================
async def test_swarm_end_to_end(profile: LearnerProfile) -> None:
    print("=== 4. Testing 5-Agent Swarm Graph (Mocked LLMs + Real Rules/DB/PDF) ===")

    # Clean up default DB/PDF after test
    test_pdf = "outputs/test_ml_roadmap.pdf"

    class FakeStructuredLLM:
        def __init__(self, schema):
            self.schema = schema

        async def ainvoke(self, prompt):
            if self.schema is SearchPlan:
                return SearchPlan(
                    updated_goal=profile.goal,
                    search_queries=["scikit-learn beginner tutorial"],
                )
            if self.schema is EvaluationReport:
                return EvaluationReport(
                    evaluated_resources=[
                        EvaluatedResource(
                            platform="GitHub",
                            title="scikit-learn/scikit-learn",
                            url="https://github.com/scikit-learn/scikit-learn",
                            description="Machine learning in Python",
                            relevance_score=5,
                            level_fit="beginner",
                            reason="Official repository with tutorials",
                            is_approved=True,
                        )
                    ],
                    coverage_score=4,
                    missing_topics=[],
                    more_search_needed=False,
                    refined_queries=[],
                )
            if self.schema is RankedOutput:
                return RankedOutput(
                    ranked_resources=[
                        RankedResource(
                            platform="GitHub",
                            title="scikit-learn/scikit-learn",
                            url="https://github.com/scikit-learn/scikit-learn",
                            description="Machine learning in Python",
                            relevance_score=5,
                            level_fit="beginner",
                            reason="Official repository with tutorials",
                            is_approved=True,
                            rank=1,
                            ranking_reason="Essential starting point for Python ML",
                        )
                    ]
                )
            if self.schema is LearningRoadmap:
                return LearningRoadmap(
                    title="4-Week Machine Learning Roadmap",
                    summary="Structured introduction to Python ML.",
                    total_weeks=4,
                    stages=[
                        RoadmapStage(
                        stage_number=1,
                        stage_title="Supervised Learning Basics",
                        duration_weeks=2,
                        objective_skills=["Build classification and regression pipelines"],
                        resource_urls=["https://github.com/scikit-learn/scikit-learn"],
                        milestone_project="Predict housing prices and classify Iris flowers",
                        )
                                    ],
                )
            raise ValueError(f"Unexpected schema: {self.schema}")

    async def fake_search(queries):
        return [
            OutputBySearch(
                platform="GitHub",
                title="scikit-learn/scikit-learn",
                url="https://github.com/scikit-learn/scikit-learn",
                description="Machine learning in Python",
            )
        ]

    with (
        patch("Agents.workers.get_structured_llm", side_effect=lambda schema: FakeStructuredLLM(schema)),
        patch("Agents.workers.search_all_sources", side_effect=fake_search),
    ):
        tid_ml, state_ml, pdf_path, _ = await start_learning_journey(
            profile=profile,
            user_message="Build me an ML roadmap",
            export_pdf_path=test_pdf,
        )

        # Start a SECOND distinct topic under the SAME learner_id
        da_profile = profile.model_copy(update={"goal": "Master SQL and Pandas for Data Analysis"})
        tid_da, state_da, _, _ = await start_learning_journey(
            profile=da_profile,
            user_message="Build me a Data Analysis roadmap",
        )

    assert tid_ml != tid_da
    assert state_ml["trace"] == [
        "information_agent",
        "searching_agent(attempt=1)",
        "evaluation_agent",
        "ranking_agent",
        "roadmap_agent",
    ]
    assert pdf_path and Path(pdf_path).exists()

    # Verify both separate topic sessions were saved under the same learner_id
    sessions = await list_learner_sessions(profile.learner_id)
    assert len(sessions) >= 2
    loaded = await load_learner_session(tid_ml)
    assert loaded is not None and loaded.result is not None and loaded.result.roadmap is not None

    print(f"  [PASS] Swarm Trace: {' -> '.join(state_ml['trace'])}")
    print(f"  [PASS] Multi-Topic Isolation: saved {len(sessions)} separate threads for {profile.learner_id}")
    print(f"  [PASS] PDF generated at: {pdf_path}\n")


async def run_all_tests() -> None:
    profile = test_models()
    test_rules(profile)
    await test_tools(profile)
    await test_swarm_end_to_end(profile)
    print("ALL TESTS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    asyncio.run(run_all_tests())
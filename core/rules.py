"""
Deterministic project rules.
Keeping business rules and thresholds in pure Python,
therefore they cannot be hallucinated and can be tested in milliseconds.
"""
#imports
import math
from core.models import EvaluationReport, LearnerProfile, LearningRoadmap, RankedResource
# --- Thresholds & Constants ---
MAX_REFINED_QUERIES = 3
ESTIMATED_HOURS_PER_RESOURCE = 3 
MIN_COVERAGE_SCORE = 3
MIN_RELEVANCE_SCORE = 3
MAX_SEARCH_ATTEMPTS = 2
TOP_RANKED_RESOURCES = 10


################ Rules for the learning-resource discovery swarm ################


def Should_Retry_Search(coverage_score: int, more_search_needed: bool, attempts: int) -> bool:
    """Determine if the search agent should run again based on coverage score, search needs, and attempts."""
    if attempts >= MAX_SEARCH_ATTEMPTS:
        return False
    return more_search_needed or coverage_score < MIN_COVERAGE_SCORE


def Approval_Consistency(evaluation: EvaluationReport) -> EvaluationReport:
    """Enforce that resources are only approved if their relevance_score meets MIN_RELEVANCE_SCORE."""
    updated_resources = []
    for res in evaluation.evaluated_resources:
        consistent_approval = res.is_approved and (res.relevance_score >= MIN_RELEVANCE_SCORE)
        updated_resources.append(
            res.model_copy(update={"is_approved": consistent_approval})
        )
    return evaluation.model_copy(update={"evaluated_resources": updated_resources})


def Top_Ranked_Resources(ranked_resources: list[RankedResource]) -> list[RankedResource]:
    """Sort approved ranked resources by rank and cap the list at TOP_RANKED_RESOURCES."""
    approved = [res for res in ranked_resources if res.is_approved]
    approved.sort(key=lambda res: res.rank)
    return approved[:TOP_RANKED_RESOURCES]


def Resolve_Fallback_Queries(
    report: EvaluationReport,
    profile: LearnerProfile,
) -> list[str]:
    """
    Guarantees non-empty search queries whenever more_search_needed is True.
    Priority:
      1. LLM-generated refined_queries (stripped & non-empty)
      2. Targeted queries built from missing_topics + learner's current_level
      3. Learner's original goal + current_level
    """
    if not report.more_search_needed:
        return []

    # 1. Use valid refined queries if Ollama provided them
    clean_refined = [q.strip() for q in report.refined_queries if q.strip()]
    if clean_refined:
        return clean_refined[:MAX_REFINED_QUERIES]

    # 2. Fall back to missing_topics if available
    clean_topics = [t.strip() for t in report.missing_topics if t.strip()]
    if clean_topics:
        return [
            f"{topic} {profile.current_level} tutorial"
            for topic in clean_topics[:MAX_REFINED_QUERIES]
        ]

    # 3. Last-resort fallback to the learner's original goal
    return [f"{profile.goal} {profile.current_level} hands-on guide"]


def Strip_Hallucinated_Urls(
    roadmap: LearningRoadmap,
    valid_resources: list[RankedResource],
) -> LearningRoadmap:
    """Remove any URL from roadmap stages that was not present in valid_resources."""
    allowed_urls = {res.url for res in valid_resources}
    cleaned_stages = []

    for stage in roadmap.stages:
        verified_urls = [url for url in stage.resource_urls if url in allowed_urls]
        cleaned_stages.append(
            stage.model_copy(update={"resource_urls": verified_urls})
        )

    return roadmap.model_copy(update={"stages": cleaned_stages})


def Enforce_Stage_Workload(
    roadmap: LearningRoadmap,
    profile: LearnerProfile,
    hours_per_resource: int = ESTIMATED_HOURS_PER_RESOURCE,
) -> LearningRoadmap:
    """
    Caps the number of resources per stage based on the learner's weekly study budget:
      max_resources = max(1, floor((hours_per_week * stage.duration_weeks) / hours_per_resource))
    """
    adjusted_stages = []

    for stage in roadmap.stages:
        stage_hours_budget = profile.hours_per_week * stage.duration_weeks
        max_resources = max(1, math.floor(stage_hours_budget / hours_per_resource))
        trimmed_urls = stage.resource_urls[:max_resources]

        adjusted_stages.append(
            stage.model_copy(update={"resource_urls": trimmed_urls})
        )

    return roadmap.model_copy(update={"stages": adjusted_stages})
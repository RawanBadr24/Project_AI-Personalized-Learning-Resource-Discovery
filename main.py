"""
Application entry point for the AI Personalized Learning Resource Discovery Swarm.
Wires together:
- infra.config (Settings & max_agent_steps recursion limit)
- Agents.swarm (compiled 5-agent Swarm graph + extract_trace)
- Agents.tools (SQLite persistence, multi-topic session management & PDF export)
"""

import asyncio
import uuid
from typing import Any

from langchain_core.messages import HumanMessage

from Agents.swarm import extract_trace, swarm_graph
from Agents.tools import (
    generate_roadmap_pdf,
    init_db,
    list_learner_sessions,
    load_learner_session,
    login_learner,
    register_learner,
)
from Agents.workers import SwarmState
from core.models import AgentStepTrace, LearnerProfile
from infra.config import get_settings


async def start_learning_journey(
    profile: LearnerProfile,
    user_message: str | None = None,
    thread_id: str | None = None,
    export_pdf_path: str | None = None,
) -> tuple[str, dict[str, Any], str | None, list[AgentStepTrace]]:
    """
    Execute a new learning topic or follow-up turn inside an isolated thread_id.

    Returns:
        (thread_id, final_state, pdf_path, readable_steps)
    """
    await init_db()
    settings = get_settings()

    active_thread_id = thread_id or str(uuid.uuid4())
    prompt_text = user_message or profile.goal

    config = {
        "configurable": {"thread_id": active_thread_id},
        "recursion_limit": settings.max_agent_steps,
    }

    input_state: SwarmState = {
        "messages": [HumanMessage(content=prompt_text)],
        "active_agent": "information_agent",
        "thread_id": active_thread_id,
        "profile": profile,
        "search_queries": [],
        "search_attempts": 0,
        "candidate_resources": [],
        "evaluation": None,
        "evaluated_resources": [],
        "ranked_resources": [],
        "roadmap": None,
        "trace": [],
    }

    final_state = await swarm_graph.ainvoke(input_state, config=config)
    readable_steps: list[AgentStepTrace] = extract_trace(final_state["messages"])

    pdf_path: str | None = None
    if export_pdf_path:
        saved_session = await load_learner_session(active_thread_id)
        if saved_session and saved_session.result:
            pdf_path = generate_roadmap_pdf(
                saved_session.result,
                output_path=export_pdf_path,
            )

    return active_thread_id, final_state, pdf_path, readable_steps


async def _demo_cli() -> None:
    """Quick CLI smoke test demonstrating Groq Swarm execution, trace readout, and PDF export."""
    settings = get_settings()
    await init_db()

    learner_id = "demo_learner_01"
    username = "demo_learner"
    password = "secret123"

    profile = LearnerProfile(
        learner_id=learner_id,
        goal="Build end-to-end Machine Learning pipelines with Python and scikit-learn",
        current_level="beginner",
        hours_per_week=6,
        target_duration_weeks=4,
        preferred_formats=["video", "documentation", "github"],
    )

    try:
        profile = await register_learner(username, password, profile)
    except ValueError:
        profile = await login_learner(username, password)

    default_pdf = str(settings.outputs_dir / "demo_ml_roadmap.pdf")
    tid, state, pdf_file, steps = await start_learning_journey(
        profile=profile,
        user_message="Create a practical 4-week Machine Learning roadmap for me.",
        export_pdf_path=default_pdf,
    )

    print(f"\nThread ID: {tid}")
    print("\n--- Swarm Execution Trace ---")
    for step in steps:
        print(f"[{step.speaker}] ({step.step_type}): {step.content}")

    roadmap = state.get("roadmap")
    if roadmap:
        print(f"\nGenerated Roadmap: {roadmap.title} ({len(roadmap.stages)} stages)")
    if pdf_file:
        print(f"Exported PDF: {pdf_file}")

    sessions = await list_learner_sessions(profile.learner_id)
    print(f"Total Saved Sessions for {profile.learner_id}: {len(sessions)}")
    print(f"\nLangSmith Project: {settings. langsmith_project} | Run ID: {tid}")



if __name__ == "__main__":
    asyncio.run(_demo_cli())
    
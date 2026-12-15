"""
Compiles the 5-agent peer-to-peer LangGraph Swarm with MemorySaver checkpointer.
"""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, StateGraph
from langchain_core.messages import BaseMessage
from core.models import AgentStepTrace
from Agents.workers import (
    AgentName,
    SwarmState,
    evaluation_agent,
    information_agent,
    ranking_agent,
    roadmap_agent,
    searching_agent,
)


def route_entry(state: SwarmState) -> AgentName:
    """Route incoming turns to active_agent (defaults to information_agent for new topics)."""
    return state.get("active_agent", "information_agent")


def build_swarm_graph():
    """Compile the 5-agent peer-to-peer Swarm with MemorySaver checkpointer."""
    builder = StateGraph(SwarmState)

    builder.add_node("information_agent", information_agent)
    builder.add_node("searching_agent", searching_agent)
    builder.add_node("evaluation_agent", evaluation_agent)
    builder.add_node("ranking_agent", ranking_agent)
    builder.add_node("roadmap_agent", roadmap_agent)

    builder.add_conditional_edges(START, route_entry)

    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)


swarm_graph = build_swarm_graph()



def extract_trace(messages: list[BaseMessage]) -> list[AgentStepTrace]:
    """Convert LangGraph Swarm messages into a clean, readable trace for UI/CLI."""
    trace: list[AgentStepTrace] = []

    for msg in messages:
        content = str(msg.content).strip()
        tool_calls = getattr(msg, "tool_calls", None) or []

        # Resolve speaker: check msg.name first, then "[agent_name]" prefix, else msg.type
        speaker = getattr(msg, "name", None)
        if not speaker and content.startswith("[") and "]" in content:
            speaker, content = content[1:].split("]", 1)
            speaker = speaker.strip()
            content = content.strip()
        if not speaker:
            speaker = msg.type

        if tool_calls:
            calls_desc = ", ".join(f"{tc['name']}({tc.get('args', {})})" for tc in tool_calls)
            trace.append(AgentStepTrace(speaker=speaker, step_type="tool_call", content=calls_desc))
        elif content:
            trace.append(AgentStepTrace(speaker=speaker, step_type=msg.type, content=content))

    return trace
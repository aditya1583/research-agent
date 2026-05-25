"""
AI Research & Advisory Agent — Built with LangGraph
=====================================================
An autonomous multi-agent system that automates the research and
drafting phase of enterprise RFP/RFI responses.

PROBLEM:
    Responding to a government or enterprise RFP means answering
    50-200 technical questions on architecture, security, compliance,
    and pricing. Today this takes a team of architects, product
    managers, and engineers several weeks per response, most of it
    spent gathering evidence from documentation and prior responses
    and drafting it into a structured deliverable.

    This agent automates the heavy lifting: it decomposes a topic,
    gathers supporting evidence, synthesizes findings, drafts a
    structured report, and self-evaluates quality before handing
    off to a human reviewer.

ARCHITECTURE:
    START → Planner → Researcher → Analyzer → Writer → Quality Check
                ↑                                           |
                └───────── retry (if quality < 0.7) ────────┘

    - Planner       decomposes the topic into sub-questions
    - Researcher    gathers evidence via tool calling (Tavily)
    - Analyzer      synthesizes findings (themes, gaps, contradictions)
    - Writer        produces a structured report
    - Quality Check scores the output; routes back to Planner if
                    below threshold, capped at 3 retries

DESIGN NOTES:
    - State is a schema-enforced TypedDict; reducers control how each
      field accumulates across iterations.
    - Each node makes its own LLM call, so the system is model-agnostic.
      Reasoning-heavy nodes can use frontier models while lighter nodes
      use cheaper models to optimize cost.
    - The retry cap and quality threshold act as guardrails against
      runaway loops.
    - The graph structure allows new nodes, modified routing, or
      human-in-the-loop approval to be inserted at any edge without
      restructuring the system.

SETUP:
    1. cp .env.example .env
    2. Add your ANTHROPIC_API_KEY and TAVILY_API_KEY
    3. pip install -r requirements.txt
    4. python agent.py "your research topic here"
"""

import sys
from dotenv import load_dotenv

load_dotenv()  # Load API keys from .env file

from langgraph.graph import StateGraph, END
from state import ResearchState
from nodes import (
    planner_node,
    researcher_node,
    analyzer_node,
    writer_node,
    quality_check_node,
    should_retry,
)


def build_research_agent():
    """
    Assembles the LangGraph agent.

    This function demonstrates the 4 key LangGraph concepts:
    1. STATE  — ResearchState (TypedDict defining shared data)
    2. NODES  — Functions that read state, do work, return updates
    3. EDGES  — Connections between nodes (including conditional routing)
    4. COMPILE — Turns the graph definition into a runnable agent
    """

    # --- Step 1: Create the graph with our state schema ---
    graph = StateGraph(ResearchState)

    # --- Step 2: Add nodes (each is a function from nodes.py) ---
    graph.add_node("planner", planner_node)
    graph.add_node("researcher", researcher_node)
    graph.add_node("analyzer", analyzer_node)
    graph.add_node("writer", writer_node)
    graph.add_node("quality_check", quality_check_node)

    # --- Step 3: Add edges (define the flow) ---

    # Entry point: start → planner
    graph.set_entry_point("planner")

    # Linear flow: planner → researcher → analyzer → writer → quality_check
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", "analyzer")
    graph.add_edge("analyzer", "writer")
    graph.add_edge("writer", "quality_check")

    # Conditional edge: quality_check → END or → planner (retry)
    # This is where the agent loop happens!
    graph.add_conditional_edges(
        "quality_check",  # Source node
        should_retry,  # Function that returns "end" or "planner"
        {
            "end": END,  # If quality passes → stop
            "planner": "planner",  # If quality fails → retry from planning
        },
    )

    # --- Step 4: Compile the graph ---
    agent = graph.compile()

    return agent


def run_research(topic: str) -> str:
    """
    Run the research agent on a topic and return the final report.
    """
    print("=" * 60)
    print(f"🚀 RESEARCH AGENT — Starting research on:")
    print(f"   '{topic}'")
    print("=" * 60)

    # Build the agent
    agent = build_research_agent()

    # Initialize state with the topic
    initial_state = {
        "topic": topic,
        "sub_questions": [],
        "raw_research": [],
        "analysis": "",
        "report": "",
        "quality_score": 0.0,
        "quality_feedback": "",
        "retry_count": 0,
        "messages": [],
    }

    # Run the agent — this executes the full graph
    # The agent will loop through nodes until it reaches END
    final_state = agent.invoke(initial_state)

    # Extract the final report
    report = final_state.get("report", "No report generated")
    score = final_state.get("quality_score", 0.0)
    retries = final_state.get("retry_count", 0)

    print("\n" + "=" * 60)
    print(f"✅ RESEARCH COMPLETE")
    print(f"   Quality Score: {score:.1f}/1.0")
    print(f"   Attempts: {retries}")
    print("=" * 60)
    print(f"\n{report}")

    return report


# ============================================================
# ENTRY POINT
# ============================================================
if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Topic from command line: python agent.py "AI disruption in cloud jobs"
        topic = " ".join(sys.argv[1:])
    else:
        topic = "The impact of agentic AI on enterprise software and cloud computing jobs in 2025"

    run_research(topic)

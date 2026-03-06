"""
AI Research & Advisory Agent — Built with LangGraph
=====================================================
This is the main entry point. It assembles the graph and runs the agent.

ARCHITECTURE OVERVIEW:
    START → Planner → Researcher → Analyzer → Writer → Quality Check
                ↑                                           |
                └───────── retry (if quality < 0.7) ────────┘

INTERVIEW TALKING POINT:
"This agent implements multiple patterns in one system:
- Plan-then-Execute (Planner creates research questions)
- ReAct (Researcher adapts based on search results)
- Chain-of-Thought (Analyzer reasons step-by-step)
- LLM-as-Judge (Quality checker evaluates output)
- Orchestrator-Worker (smart model plans, could use cheaper models for execution)
- Guardrails (max retries, quality threshold, tool validation)

The graph-based architecture makes it easy to add new nodes,
modify routing logic, or insert human-in-the-loop approval
at any edge without restructuring the entire system."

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

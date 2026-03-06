"""
Tool Definitions for the Research Agent
========================================
These are the "hands" of our agent. The LLM decides WHEN and HOW to use them,
but our code is what actually EXECUTES them.

INTERVIEW TALKING POINT:
"I use Tavily for web search because it's purpose-built for LLM agents —
it returns clean, parsed content rather than raw HTML. The LLM never executes
tools directly; it returns a tool_use intent, and my orchestrator code
validates and executes it. This separation is the security/control boundary."

TOOL USE FLOW (explain this in interviews):
1. LLM sees tool definitions (name, description, schema)
2. LLM decides to call a tool → returns JSON with tool name + parameters
3. OUR CODE executes the tool (this is where we add validation/rate limiting)
4. We send the result back to the LLM
5. LLM incorporates result and decides next step
"""

from langchain_community.tools.tavily_search import TavilySearchResults


def get_research_tools():
    """
    Returns the list of tools available to the research agent.

    In production, you'd add:
    - Rate limiting (max N searches per minute)
    - Cost tracking (each search costs money)
    - Input validation (sanitize search queries)
    - Logging (audit trail of every tool call)
    """

    # Tavily web search — returns structured results, not raw HTML
    # max_results=5 is a guardrail: limits data per search to control costs
    web_search = TavilySearchResults(
        max_results=5,
        search_depth="advanced",  # More thorough than "basic"
        include_answer=True,  # Tavily also provides a direct answer
    )

    return [web_search]

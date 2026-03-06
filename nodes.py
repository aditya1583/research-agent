"""
Node Functions for the Research Agent
======================================
Each function here is a NODE in the LangGraph.
Nodes take state as input and return state updates as output.

INTERVIEW TALKING POINT:
"Each node is a pure function: state in, state updates out. This makes
the system testable — I can unit test each node independently by passing
in mock state. It also makes debugging easy — I can inspect state after
each node to see exactly what happened."
"""

import json
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from tools import get_research_tools
from state import ResearchState


# ============================================================
# MODEL CONFIGURATION
# ============================================================
# INTERVIEW TALKING POINT: "I use an orchestrator-worker pattern.
# The planner and analyzer use Claude Sonnet for strong reasoning.
# In production, I'd use Opus for planning and Haiku for simple
# extraction tasks — optimizing cost without sacrificing quality."

planner_llm = ChatAnthropic(
    model="claude-sonnet-4-20250514",
    temperature=0.3,  # Low temp = more focused planning
    max_tokens=2000,
)

researcher_llm = ChatAnthropic(
    model="claude-sonnet-4-20250514",
    temperature=0.2,
    max_tokens=4000,
).bind_tools(get_research_tools())  # <-- This gives the LLM access to tools

analyzer_llm = ChatAnthropic(
    model="claude-sonnet-4-20250514",
    temperature=0.4,  # Slightly higher for creative synthesis
    max_tokens=4000,
)

writer_llm = ChatAnthropic(
    model="claude-sonnet-4-20250514",
    temperature=0.5,  # Higher temp for more natural writing
    max_tokens=8000,
)

quality_llm = ChatAnthropic(
    model="claude-sonnet-4-20250514",
    temperature=0.0,  # Zero temp = deterministic quality judgments
    max_tokens=1000,
)


# ============================================================
# NODE 1: PLANNER
# ============================================================
def planner_node(state: ResearchState) -> dict:
    """
    Takes the user's topic and generates 3-5 specific research sub-questions.

    PATTERN: Plan-then-Execute
    The planner creates the roadmap. Workers (researcher) execute it.

    INTERVIEW TALKING POINT:
    "The planner decomposes a vague topic into specific, searchable questions.
    This is the Plan-then-Execute pattern — by planning upfront, I can show
    the plan to users for approval (human-in-the-loop) before burning
    API credits on research."
    """
    topic = state["topic"]
    retry_count = state.get("retry_count", 0)
    quality_feedback = state.get("quality_feedback", "")

    # If this is a retry, include feedback from quality check
    retry_context = ""
    if retry_count > 0 and quality_feedback:
        retry_context = f"""

IMPORTANT: This is retry #{retry_count}. Previous attempt received this feedback:
{quality_feedback}

Generate DIFFERENT and MORE SPECIFIC sub-questions that address the gaps identified above.
"""

    response = planner_llm.invoke([
        SystemMessage(content="""You are a research planning expert. Given a topic,
generate 3-5 specific, searchable research sub-questions that will provide
comprehensive coverage of the topic.

Return ONLY a JSON array of strings. No other text.
Example: ["Question 1?", "Question 2?", "Question 3?"]"""),
        HumanMessage(content=f"Research topic: {topic}{retry_context}")
    ])

    # Parse the sub-questions from LLM response
    try:
        sub_questions = json.loads(response.content)
    except json.JSONDecodeError:
        # Fallback: if LLM didn't return clean JSON, extract questions manually
        sub_questions = [
            f"What is {topic}?",
            f"What are the latest developments in {topic}?",
            f"What are the key challenges and opportunities in {topic}?",
        ]

    print(f"\n📋 PLANNER: Generated {len(sub_questions)} sub-questions:")
    for i, q in enumerate(sub_questions, 1):
        print(f"   {i}. {q}")

    return {
        "sub_questions": sub_questions,
        "messages": [HumanMessage(content=f"Research plan for: {topic}")]
    }


# ============================================================
# NODE 2: RESEARCHER
# ============================================================
def researcher_node(state: ResearchState) -> dict:
    """
    Searches the web for each sub-question and collects results.

    PATTERN: ReAct (Reason + Act) within this node
    For each question, the LLM reasons about what to search,
    acts (calls the search tool), and observes results.

    INTERVIEW TALKING POINT:
    "The researcher demonstrates tool use — the LLM decides search queries,
    but my code executes them via Tavily. I could add guardrails here:
    rate limiting, blocked domains, or cost caps per research session."
    """
    sub_questions = state["sub_questions"]
    tools = get_research_tools()
    search_tool = tools[0]  # Tavily search

    all_research = []

    for i, question in enumerate(sub_questions, 1):
        print(f"\n🔍 RESEARCHER: Searching for question {i}/{len(sub_questions)}")
        print(f"   Q: {question}")

        # The LLM decides HOW to search (query formulation)
        search_plan = researcher_llm.invoke([
            SystemMessage(content="""You are a research assistant. Given a question,
formulate the best web search query to find relevant information.
Use the tavily_search_results tool to search."""),
            HumanMessage(content=question)
        ])

        # Check if LLM wants to use a tool
        if search_plan.tool_calls:
            for tool_call in search_plan.tool_calls:
                # THIS IS THE KEY MOMENT:
                # The LLM said "I want to search for X"
                # OUR CODE actually executes it
                query = tool_call["args"].get("query", question)
                print(f"   🔧 Tool call: search('{query}')")

                # Execute the search (OUR CODE does this, not the LLM)
                results = search_tool.invoke({"query": query})

                all_research.append({
                    "question": question,
                    "query": query,
                    "results": results
                })
        else:
            # Fallback: direct search with the question
            results = search_tool.invoke({"query": question})
            all_research.append({
                "question": question,
                "query": question,
                "results": results
            })

        print(f"   ✅ Found {len(results) if isinstance(results, list) else 1} results")

    return {
        "raw_research": all_research,
        "messages": [HumanMessage(content=f"Completed research for {len(sub_questions)} questions")]
    }


# ============================================================
# NODE 3: ANALYZER
# ============================================================
def analyzer_node(state: ResearchState) -> dict:
    """
    Synthesizes raw research into structured insights.

    PATTERN: Chain-of-Thought
    We prompt the LLM to reason step-by-step through the data
    before producing conclusions.

    INTERVIEW TALKING POINT:
    "The analyzer uses Chain-of-Thought prompting to reason through
    potentially contradictory sources. I could add LLM-as-judge here —
    a second call that evaluates whether the analysis is well-supported
    by the evidence, catching hallucinations before the final report."
    """
    topic = state["topic"]
    raw_research = state["raw_research"]

    # Format research for the LLM
    research_text = ""
    for item in raw_research:
        research_text += f"\n\n## Question: {item['question']}\n"
        research_text += f"Search query: {item['query']}\n"
        if isinstance(item["results"], list):
            for r in item["results"]:
                if isinstance(r, dict):
                    research_text += f"- {r.get('content', r.get('text', str(r)))[:500]}\n"
                else:
                    research_text += f"- {str(r)[:500]}\n"
        else:
            research_text += f"- {str(item['results'])[:500]}\n"

    print(f"\n🧠 ANALYZER: Synthesizing {len(raw_research)} research results...")

    response = analyzer_llm.invoke([
        SystemMessage(content="""You are a research analyst. Analyze the provided
research data and produce a structured analysis.

Think step-by-step:
1. First, identify the KEY THEMES across all sources
2. Then, note any CONTRADICTIONS between sources
3. Then, identify GAPS — what's missing from the research
4. Finally, produce your ANALYSIS with clear evidence-based conclusions

Structure your output as:
## Key Themes
## Contradictions & Nuances
## Gaps in Research
## Conclusions"""),
        HumanMessage(content=f"Topic: {topic}\n\nResearch Data:\n{research_text}")
    ])

    print("   ✅ Analysis complete")

    return {
        "analysis": response.content,
        "messages": [HumanMessage(content="Analysis synthesized")]
    }


# ============================================================
# NODE 4: WRITER
# ============================================================
def writer_node(state: ResearchState) -> dict:
    """
    Produces the final polished research report.

    INTERVIEW TALKING POINT:
    "Output guardrails run here — in production I'd check for PII leakage,
    verify that every claim cites a source from the research phase,
    and flag any statements that aren't supported by evidence."
    """
    topic = state["topic"]
    analysis = state["analysis"]
    raw_research = state["raw_research"]

    # Collect source URLs for citation
    sources = []
    for item in raw_research:
        if isinstance(item["results"], list):
            for r in item["results"]:
                if isinstance(r, dict) and "url" in r:
                    sources.append(r["url"])

    sources_text = "\n".join(f"- {url}" for url in set(sources)) if sources else "No URLs available"

    print(f"\n✍️  WRITER: Generating final report...")

    response = writer_llm.invoke([
        SystemMessage(content="""You are an expert report writer. Create a polished,
professional research report based on the analysis provided.

The report MUST include:
1. Executive Summary (2-3 sentences)
2. Key Findings (with evidence from the research)
3. Detailed Analysis (organized by theme)
4. Implications & Recommendations
5. Sources

Write in a clear, professional tone. Every claim must be supported
by the research data. Do NOT hallucinate or add information not
present in the analysis."""),
        HumanMessage(content=f"""Topic: {topic}

Analysis:
{analysis}

Available Sources:
{sources_text}

Write the complete research report.""")
    ])

    print("   ✅ Report generated")

    return {
        "report": response.content,
        "messages": [HumanMessage(content="Report written")]
    }


# ============================================================
# NODE 5: QUALITY CHECKER
# ============================================================
def quality_check_node(state: ResearchState) -> dict:
    """
    Evaluates report quality and decides: pass or retry?

    PATTERN: LLM-as-Judge
    A separate LLM call evaluates the agent's own output.

    INTERVIEW TALKING POINT:
    "This is the LLM-as-judge pattern. A separate, zero-temperature call
    evaluates report quality on specific criteria. If it fails, the agent
    loops back to the researcher with targeted feedback. I cap retries at 2
    as a guardrail — the agent can't loop forever burning tokens."
    """
    report = state["report"]
    topic = state["topic"]
    retry_count = state.get("retry_count", 0)

    print(f"\n🔍 QUALITY CHECK: Evaluating report (attempt {retry_count + 1}/3)...")

    response = quality_llm.invoke([
        SystemMessage(content="""You are a strict research report quality evaluator.
Score the report from 0.0 to 1.0 and provide feedback.

Criteria:
- Completeness: Does it cover the topic thoroughly?
- Evidence: Are claims supported by research data?
- Structure: Is it well-organized and professional?
- Actionability: Does it provide useful insights?

Return ONLY a JSON object:
{"score": 0.0-1.0, "feedback": "specific feedback here"}"""),
        HumanMessage(content=f"Topic: {topic}\n\nReport:\n{report}")
    ])

    try:
        result = json.loads(response.content)
        score = float(result.get("score", 0.5))
        feedback = result.get("feedback", "No specific feedback")
    except (json.JSONDecodeError, ValueError):
        score = 0.7  # Default to passing if parsing fails
        feedback = "Quality check parse error — defaulting to pass"

    print(f"   Score: {score:.1f}/1.0")
    print(f"   Feedback: {feedback[:100]}...")

    return {
        "quality_score": score,
        "quality_feedback": feedback,
        "retry_count": retry_count + 1,
        "messages": [HumanMessage(content=f"Quality score: {score}")]
    }


# ============================================================
# CONDITIONAL EDGE: Should we retry?
# ============================================================
def should_retry(state: ResearchState) -> str:
    """
    Conditional edge function. Returns the name of the next node.

    INTERVIEW TALKING POINT:
    "Conditional edges are how LangGraph implements branching logic.
    This function looks at state and routes to either 'end' or back
    to 'planner' for a retry. The max retry guardrail prevents
    infinite loops — a critical production concern."
    """
    quality_score = state.get("quality_score", 0.0)
    retry_count = state.get("retry_count", 0)

    # GUARDRAIL: Max 2 retries (3 total attempts)
    if retry_count >= 3:
        print("   ⚠️  Max retries reached — returning best effort report")
        return "end"

    # Quality threshold: 0.7 = passing grade
    if quality_score >= 0.7:
        print("   ✅ Quality passed — delivering report")
        return "end"
    else:
        print("   🔄 Quality below threshold — retrying research")
        return "planner"

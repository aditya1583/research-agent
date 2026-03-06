# 🔍 AI Research & Advisory Agent

A production-ready autonomous research agent built with **LangGraph** and **Claude API** that takes any topic, plans a research strategy, searches the web, synthesizes findings, and produces a polished report — with built-in quality control and retry logic.

## Architecture

```
START → Planner → Researcher → Analyzer → Writer → Quality Check → END
           ↑                                              |
           └────────── retry (if quality < 0.7) ──────────┘
```

| Node | Role | Pattern Demonstrated |
|------|------|----------------------|
| **Planner** | Decomposes topic into searchable sub-questions | Plan-then-Execute |
| **Researcher** | Searches web for each sub-question using tool calls | ReAct, Tool Use |
| **Analyzer** | Synthesizes raw research into structured insights | Chain-of-Thought |
| **Writer** | Produces final polished report | Output Generation |
| **Quality Check** | Evaluates report, routes to retry or end | LLM-as-Judge, Guardrails |

## Key Concepts Implemented

- **Agent Loop** — The graph cycles through nodes until the quality threshold is met or max retries are reached
- **Tool Use / Function Calling** — LLM decides to search; orchestrator code executes it (security boundary)
- **State Management** — `ResearchState` TypedDict flows through all nodes with `Annotated` reducers for list appending
- **Conditional Routing** — Quality check dynamically routes to END or back to Planner
- **Guardrails** — Max retry limit (2), quality threshold (0.7), tool validation
- **LLM-as-Judge** — Separate zero-temperature call evaluates the agent's own output
- **Orchestrator-Worker** — Architecture supports tiered model selection (Opus for planning, Haiku for execution)

## Quick Start

```bash
# Clone
git clone https://github.com/YOUR_USERNAME/research-agent.git
cd research-agent

# Setup
cp .env.example .env
# Add your ANTHROPIC_API_KEY and TAVILY_API_KEY to .env

# Install
pip install -r requirements.txt

# Run
python agent.py "The impact of agentic AI on cloud computing jobs"
```

## Project Structure

```
research-agent/
├── agent.py          # Main graph assembly + entry point
├── state.py          # ResearchState TypedDict (shared data schema)
├── nodes.py          # Node functions (planner, researcher, analyzer, writer, quality)
├── tools.py          # Tool definitions (web search)
├── requirements.txt  # Dependencies
├── .env.example      # Environment variables template
└── README.md
```

## How It Works

1. **Planner Node** receives the topic and uses Claude to generate 3-5 specific research sub-questions
2. **Researcher Node** iterates through sub-questions, uses tool calling to search the web via Tavily
3. **Analyzer Node** synthesizes all raw research using Chain-of-Thought reasoning to identify themes, contradictions, and gaps
4. **Writer Node** produces a structured report with executive summary, findings, analysis, and recommendations
5. **Quality Check** evaluates the report (0.0–1.0 score). If below 0.7, routes back to Planner with feedback. Max 2 retries.

## Design Decisions

**Why LangGraph over a simple while loop?**
LangGraph provides built-in state persistence, conditional routing, checkpointing (for resume-after-failure), and native human-in-the-loop support. The graph structure also makes the agent's architecture visible and testable.

**Why separate nodes instead of one big prompt?**
Each node can be independently tested, swapped, or upgraded. The Planner could use Opus while the Researcher uses Haiku — optimizing cost. Nodes can be reused across different agent architectures.

**Why Tavily instead of raw web scraping?**
Tavily returns structured, LLM-optimized search results. Raw scraping requires HTML parsing, content extraction, and dealing with rate limits/blocks. Tavily handles this and returns clean text.

## Built With

- [LangGraph](https://github.com/langchain-ai/langgraph) — Stateful graph-based agent framework
- [Claude API](https://docs.anthropic.com/) — LLM reasoning engine (Anthropic)
- [Tavily](https://tavily.com/) — Web search API built for AI agents

## License

MIT

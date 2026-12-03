# Basic Research AI Agent

An agentic research assistant. It searches academic and web sources, has a second AI model review its draft, and publishes a cited HTML report written for both beginners and experts.

## How it works

```
topic ──► [1] research (tool loop) ──► [2] review + rewrite ──► [3] references ──► [4] HTML ──► report.html
```

1. **Research.** The research model searches arXiv and the web (Tavily), decides when it has enough evidence, and drafts a report that cites sources by ID (`[S1]`, `[S2]`, ...).
2. **Review.** A separate reviewer model critiques the draft (strengths, limitations, suggestions, opportunities) and rewrites it.
3. **References.** Python code turns the source IDs into numbered citations and builds the reference list from real search results only. If the model makes up an ID that matches no search result, that citation is dropped.
4. **Publish.** The report is converted into a styled HTML page.

## Methods

- **Agentic tool use:** the model chooses which searches to run and when to stop.
- **Reflection pattern:** an independent second model reviews and revises the draft.
- **Source grounding:** citations are tied to real search results, so the model cannot invent links.
- **Hybrid vocabulary:** a plain-language summary, technical terms explained on first use, and a glossary.

## Stack

- Python, OpenAI Chat Completions API with function calling, `python-dotenv`
- Search: arXiv API (papers, no key needed) and Tavily (web search, key required)
- Models (set in `.env`): `OPENAI_MODEL` for research and HTML formatting, `REFLECTION_MODEL` for review

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env   # then put your own API keys in .env
```

## Run

```powershell
python agent.py "Your research topic"
```

The report is saved to `report.html`.

## Safety guardrails

- Read-only tools (search only; the agent cannot take actions)
- No invented citations (references are built in code)
- Independent second-model review
- A 10-turn limit on the agent loop

## Current limitations

- **Prompt injection:** retrieved web content goes to the model without filtering.
- **No claim verification:** sources are real, but nothing checks that each source actually supports the claim it is cited for.
- **Snippets, not full documents:** the model sees short search snippets, so qualifiers in the full source can be lost.
- **Rewriting can change meaning:** the reviewer rewrite and the LLM-based HTML conversion can alter wording, including how certain a claim sounds.
- **No formal evaluation:** quality is checked by the reviewer model and by people, not by benchmarks.
- **No logging:** agent decisions are not recorded for audit.

## Status

Version 1, a learning project. This version is the baseline for later work on evaluating evidence faithfulness in AI-generated threat intelligence.

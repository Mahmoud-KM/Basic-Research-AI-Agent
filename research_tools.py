"""
research_tools.py — the "hands" of the agent.

Each tool is two things:
  1. A plain Python function that does the real work (HTTP call, parsing).
  2. A JSON schema ("tool definition") that tells the LLM the tool exists,
     what it does, and which arguments it accepts.
The LLM never runs code. It only *asks* for a tool by name + JSON args;
our loop in agent.py looks the name up in TOOL_MAPPING and runs it.
"""
import os
import xml.etree.ElementTree as ET

import requests
from dotenv import load_dotenv

load_dotenv()

ARXIV_API = "http://export.arxiv.org/api/query"
ATOM = {"atom": "http://www.w3.org/2005/Atom"}


# ---------------------------------------------------------------------------
# Tool 1: arXiv (academic papers) — free, no key needed
# ---------------------------------------------------------------------------
def arxiv_search_tool(query: str, max_results: int = 5) -> list[dict]:
    """Search arXiv and return a list of papers as plain dicts."""
    try:
        resp = requests.get(
            ARXIV_API,
            params={
                "search_query": f"all:{query}",
                "start": 0,
                "max_results": max_results,
                "sortBy": "relevance",
            },
            timeout=30,
        )
        resp.raise_for_status()
    except requests.RequestException as e:
        return [{"error": f"arXiv request failed: {e}"}]

    root = ET.fromstring(resp.text)
    papers = []
    for entry in root.findall("atom:entry", ATOM):
        pdf = next(
            (l.get("href") for l in entry.findall("atom:link", ATOM) if l.get("title") == "pdf"),
            None,
        )
        papers.append(
            {
                "title": " ".join(entry.findtext("atom:title", "", ATOM).split()),
                "authors": [a.findtext("atom:name", "", ATOM) for a in entry.findall("atom:author", ATOM)],
                "published": entry.findtext("atom:published", "", ATOM)[:10],
                "url": entry.findtext("atom:id", "", ATOM),
                "summary": " ".join(entry.findtext("atom:summary", "", ATOM).split()),
                "link_pdf": pdf,
            }
        )
    return papers


# ---------------------------------------------------------------------------
# Tool 2: Tavily (general web search built for LLM agents) — needs TAVILY_API_KEY
# ---------------------------------------------------------------------------
def tavily_search_tool(query: str, max_results: int = 5, include_images: bool = False) -> list[dict]:
    """Search the web via Tavily and return title/content/url dicts."""
    try:
        from tavily import TavilyClient

        client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
        data = client.search(query, max_results=max_results, include_images=include_images)
    except Exception as e:  # missing key, network error, quota...
        return [{"error": f"Tavily search failed: {e}"}]

    results = [
        {"title": r.get("title"), "content": r.get("content"), "url": r.get("url")}
        for r in data.get("results", [])
    ]
    if include_images:
        results.extend({"image_url": img} for img in data.get("images", []))
    return results


# ---------------------------------------------------------------------------
# Tool definitions (JSON schema) — what the LLM sees
# The "description" fields are prompts: write them as instructions to the model.
# ---------------------------------------------------------------------------
arxiv_tool_def = {
    "type": "function",
    "function": {
        "name": "arxiv_search_tool",
        "description": "Search arXiv for academic papers. Use for peer-reviewed or preprint research.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search keywords."},
                "max_results": {"type": "integer", "description": "Number of papers (1-10).", "default": 5},
            },
            "required": ["query"],
        },
    },
}

tavily_tool_def = {
    "type": "function",
    "function": {
        "name": "tavily_search_tool",
        "description": "Search the web for recent news, blogs, reports and documentation.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query."},
                "max_results": {"type": "integer", "description": "Number of results (1-10).", "default": 5},
                "include_images": {"type": "boolean", "description": "Also return image URLs.", "default": False},
            },
            "required": ["query"],
        },
    },
}

# name -> function. The agent loop uses this to dispatch tool calls.
TOOL_MAPPING = {
    "arxiv_search_tool": arxiv_search_tool,
    "tavily_search_tool": tavily_search_tool,
}
TOOL_DEFS = [arxiv_tool_def, tavily_tool_def]


# ---------------------------------------------------------------------------
# Helper: accept either plain text or a chat `messages` list
# ---------------------------------------------------------------------------
def parse_input(report) -> str:
    """Return report text. If given a messages list, take the last assistant text."""
    if isinstance(report, str):
        return report
    if isinstance(report, list):
        for m in reversed(report):
            role = m.get("role") if isinstance(m, dict) else getattr(m, "role", None)
            content = m.get("content") if isinstance(m, dict) else getattr(m, "content", None)
            if role == "assistant" and content:
                return content
    raise ValueError("parse_input expects a string or a list of chat messages.")

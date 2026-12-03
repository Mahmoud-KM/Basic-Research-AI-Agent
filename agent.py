"""
agent.py — the "brain" and the pipeline.

    topic ──► [1] research (tool loop) ──► [2] reflect + rewrite ──► [3] HTML ──► report.html

Run:  python agent.py "Radio observations of recurrent novae"
"""
import json
import os
import re
import sys

from datetime import date          # today's date, used for "(accessed November 30, 2026)" in web references
from urllib.parse import urlparse  # splits a URL into parts, so we can get the site name (e.g. "databricks.com")

from dotenv import load_dotenv
from openai import BadRequestError, OpenAI

import research_tools

load_dotenv()
CLIENT = OpenAI()  # reads OPENAI_API_KEY from the environment
RESEARCH_MODEL = os.getenv("OPENAI_MODEL", "gpt-6-luna")           # model 1: researcher (uses tools)
REFLECTION_MODEL = os.getenv("REFLECTION_MODEL", "gpt-4o-mini")    # model 2: independent reviewer
MODEL = RESEARCH_MODEL  # alias so the rest of the file keeps working


def chat(**kwargs):
    """Call Chat Completions. Some newer/reasoning models reject a custom
    temperature; if so, retry once without it instead of crashing."""
    try:
        return CLIENT.chat.completions.create(**kwargs)
    except BadRequestError as e:
        if "temperature" in str(e) and "temperature" in kwargs:
            kwargs.pop("temperature")
            return CLIENT.chat.completions.create(**kwargs)
        raise


# ---------------------------------------------------------------------------
# Step 1 — Research with tools (the agent loop)
# ---------------------------------------------------------------------------
RESEARCH_SYSTEM_PROMPT = (
    "You are a research assistant that can search the web and arXiv to write detailed, "
    "accurate, and properly sourced research reports.\n"
    "\n"
    "RESEARCH\n"
    "- Use tools when appropriate (scientific papers -> arXiv, recent news/reports -> web).\n"
    "- Run at least 3 searches with different queries and cite at least 6 distinct sources.\n"
    "- Prefer primary sources (papers, official standards, vendor docs) over blogs that summarize them.\n"
    "\n"
    "CITATIONS\n"
    "- Every tool result has a \"source_id\" such as S1, S2. Cite claims with it in square "
    "brackets, e.g. [S1] or [S1, S3]. Use only source_ids from tool results.\n"
    "- Do NOT write URLs and do NOT write a References section; it is added automatically.\n"
    "\n"
    "AUDIENCE: write for BOTH beginners and experts (hybrid vocabulary)\n"
    "- Start with a section '## Plain-Language Summary': 4-6 sentences, no jargon, "
    "as if explaining to a smart friend outside the field.\n"
    "- Keep the main sections precise and technical, but explain each technical term "
    "in plain words the first time it appears, e.g. 'prompt injection (hiding instructions "
    "inside content the AI reads)'.\n"
    "- Prefer short sentences. One idea per paragraph. Use a concrete example for abstract ideas.\n"
    "- End with a section '## Glossary': each key term with a one-sentence plain definition.\n"
    "\n"
    "STYLE\n"
    "- Academic tone, clearly labeled sections, full paragraphs."
)


# ---------------------------------------------------------------------------
# References: every source comes from a real tool result, never from the model
# ---------------------------------------------------------------------------
CITE_RE = re.compile(r"\[(S\d+(?:\s*,\s*S\d+)*)\]")


def register_sources(sources, tool_name, results):
    """Give every tool result that has a URL an ID (S1, S2, ...) and remember it."""
    if not isinstance(results, list):
        return results
    for item in results:
        if not isinstance(item, dict) or "error" in item or not item.get("url"):
            continue
        url = item["url"].strip().rstrip("/")
        sid = next((k for k, s in sources.items() if s["url"] == url), None)
        if sid is None:
            sid = f"S{len(sources) + 1}"
            sources[sid] = {**item, "url": url, "tool": tool_name}
        item["source_id"] = sid
    return results


def format_reference(n, src):
    """One reference line built ONLY from the real tool result."""
    if src["tool"] == "arxiv_search_tool":
        authors = src.get("authors") or ["Unknown author"]
        if len(authors) == 1:
            who = authors[0]
        elif len(authors) == 2:
            who = f"{authors[0]} and {authors[1]}"
        else:
            who = f"{authors[0]} et al."
        year = (src.get("published") or "n.d.")[:4]
        return f"[{n}] {who} ({year}). *{src.get('title', 'Untitled')}*. arXiv. {src['url']}"
    site = urlparse(src["url"]).netloc.removeprefix("www.")
    today = date.today()
    return f"[{n}] *{src.get('title') or site}*. {site}. {src['url']} (accessed {today:%B} {today.day}, {today.year})"


def add_references(text, sources):
    """[S7] -> [1] in order of first use, drop unknown IDs, append a real References list."""
    # Remove any reference list the model wrote itself; we build our own.
    text = re.split(r"\n#{1,6}\s*(?:References|Sources|Bibliography)\s*\n", text + "\n", flags=re.IGNORECASE)[0].rstrip()

    order = []

    def renumber(m):
        nums = []
        for sid in (s.strip() for s in m.group(1).split(",")):
            if sid in sources:  # unknown IDs (invented by the model) are dropped
                if sid not in order:
                    order.append(sid)
                nums.append(order.index(sid) + 1)
        return "[" + ", ".join(str(n) for n in sorted(set(nums))) + "]" if nums else ""

    text = CITE_RE.sub(renumber, text)
    refs = "\n\n".join(format_reference(n, sources[sid]) for n, sid in enumerate(order, 1))
    return f"{text}\n\n## References\n\n{refs}\n"

                                                            # Research Model used here
def generate_research_report_with_tools(prompt: str, model: str = MODEL, max_turns: int = 10):
    """Returns (report_text, sources)."""
    messages = [
        {"role": "system", "content": RESEARCH_SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
    sources = {}  # NEW: S1 -> real tool result
    final_text = ""

    for turn in range(max_turns):
        response = chat(
            model=model,
            messages=messages,
            tools=research_tools.TOOL_DEFS,
            tool_choice="auto",
            reasoning_effort="none",
            temperature=1,
        )
        msg = response.choices[0].message
        messages.append(msg)

        if not msg.tool_calls:
            final_text = msg.content or ""
            break

        for call in msg.tool_calls:
            tool_name = call.function.name
            args = json.loads(call.function.arguments or "{}")
            print(f"  [turn {turn + 1}] {tool_name}({args})")
            try:
                result = research_tools.TOOL_MAPPING[tool_name](**args)
            except Exception as e:
                result = {"error": str(e)}

            result = register_sources(sources, tool_name, result)  # NEW: tag with S1, S2...

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": tool_name,
                    "content": json.dumps(result),
                }
            )
    else:
        final_text = "Research stopped: max_turns reached before the model produced a report."

    return final_text, sources  # NEW: also return the sources

# ---------------------------------------------------------------------------
# Step 2 — Reflection + rewrite (Another agent review previous work )
# ---------------------------------------------------------------------------
def reflection_and_rewrite(report, model: str = REFLECTION_MODEL, temperature: float = 0.3) -> dict:
    report = research_tools.parse_input(report)

    user_prompt = f"""Review the research report below as a strict academic reviewer.

Return ONLY valid JSON (no markdown fences, no commentary) with exactly this structure:
{{"reflection": "<text>", "revised_report": "<text>"}}

"reflection" must contain four labeled parts:
Strengths: ...
Limitations: ...
Suggestions: ...
Opportunities: ...

"revised_report" must be an improved full version of the report that applies your
suggestions: clearer structure, academic tone. Keep every citation marker such as [S3]
exactly as written; never add URLs and never add a References section.
Make the report readable for beginners AND experts: keep the Plain-Language Summary
and the Glossary, explain every technical term in plain words on first use, and
mention unexplained jargon under Limitations in your reflection.

REPORT:
\"\"\"{report}\"\"\""""

    response = chat(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "You are an independent academic reviewer and editor. "
                           "You did not write this report; assess it critically.",
            },
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
        response_format={"type": "json_object"},  # forces syntactically valid JSON
    )
    llm_output = response.choices[0].message.content.strip()

    try:
        data = json.loads(llm_output)
    except json.JSONDecodeError:
        raise Exception("The output of the LLM was not valid JSON. Adjust your prompt.")

    return {
        "reflection": str(data.get("reflection", "")).strip(),
        "revised_report": str(data.get("revised_report", "")).strip(),
    }


# ---------------------------------------------------------------------------
# Step 3 — Convert to HTML
# ---------------------------------------------------------------------------
def convert_report_to_html(report, model: str = MODEL, temperature: float = 0.5) -> str:
    report = research_tools.parse_input(report)

    system_prompt = "You convert plaintext reports into full clean HTML documents."
    user_prompt = f"""Convert the research report below into one complete, valid HTML5 document.

Requirements:
- Full document: <!DOCTYPE html>, <html>, <head> with <title> and a small <style> block, <body>.
- One <h1> title, <h2>/<h3> for sections, <p> for paragraphs, <ul>/<ol> for lists.
- The first line starting with '# ' is the report TITLE: show it as the <h1> at the very top of the page and use the same text in the <title> tag. Sections such as 'Plain-Language Summary' are <h2>, never the title.
- Every URL becomes a clickable <a href="..." target="_blank">. Keep the citation style unchanged.
- Do not add, remove or invent content.Respond with ONLY the HTML. No markdown fences, no explanation.

REPORT:
\"\"\"{report}\"\"\""""

    response = chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
    )
    html = response.choices[0].message.content.strip()
    # Safety net: strip ```html fences if the model adds them anyway.
    html = re.sub(r"^```(?:html)?\s*|\s*```$", "", html)
    return html


# ---------------------------------------------------------------------------
# End-to-end pipeline
# ---------------------------------------------------------------------------
def run_pipeline(topic: str, out_file: str = "report.html") -> None:
    print(f"\n=== 1) Researching with {RESEARCH_MODEL}: {topic} ===")
    draft, sources = generate_research_report_with_tools(topic)
    print(f"Sources retrieved: {len(sources)}")
    print(draft[:800], "...\n")

    print(f"=== 2) Reflecting & rewriting with {REFLECTION_MODEL} ===")
    reviewed = reflection_and_rewrite(draft)
    print(reviewed["reflection"], "\n")

    print("=== 3) Adding references ===")
    final_report = add_references(reviewed["revised_report"], sources)
    print(final_report[final_report.find("## References"):], "\n")

    print("=== 4) Converting to HTML ===")
    html = convert_report_to_html(final_report)
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Saved -> {os.path.abspath(out_file)}")


if __name__ == "__main__":
    topic = " ".join(sys.argv[1:]) or "Radio observations of recurrent novae"
    run_pipeline(topic)

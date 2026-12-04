"""Five CrewAI assignments exposed as a small FastAPI JSON API.

Set GEMINI_API_KEY before starting the server. Each endpoint accepts
{"input": "..."} and returns {"output": "..."}.
"""
from __future__ import annotations

import os
import re
from io import StringIO
from typing import Any
from urllib.parse import urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup
from duckduckgo_search import DDGS
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from crewai import Agent, Crew, LLM, Process, Task
from crewai.tools import tool

app = FastAPI(title="CrewAI Assignments API", version="1.0.0")
@app.get("/")
@app.head("/")
def health_check():
    return {"status": "ok"}


class Query(BaseModel):
    input: str = Field(..., min_length=1, description="Text input for the selected project")


def get_llm(temperature: float = 0.3) -> LLM:
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY is not configured")
    return LLM(
        model=os.getenv("GEMINI_MODEL", "gemini-3-flash-preview"),
        api_key=key,
        temperature=temperature,
    )


@tool("DuckDuckGo Search")
def web_search(query: str) -> str:
    """Search DuckDuckGo and return up to five titles, URLs, and summaries."""
    try:
        results = list(DDGS().text(query, max_results=5))
        return "\n\n".join(
            f"{i}. {r.get('title', '')}\nURL: {r.get('href', '')}\nSummary: {r.get('body', '')}"
            for i, r in enumerate(results, 1)
        ) or "No search results found."
    except Exception as exc:
        return f"Search unavailable: {exc}"


@tool("Website Text Extractor")
def extract_website(url: str) -> str:
    """Fetch a public HTTP/HTTPS webpage and return its readable text."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return "Invalid URL; use a complete http:// or https:// URL."
    try:
        response = requests.get(
            url,
            timeout=15,
            headers={"User-Agent": "Mozilla/5.0 (compatible; AssignmentResearch/1.0)"},
        )
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")
        for node in soup(["script", "style", "noscript", "svg"]):
            node.decompose()
        return soup.get_text(" ", strip=True)[:12000]
    except Exception as exc:
        return f"Could not retrieve {url}: {exc}"


def run_crew(agents: list[Agent], tasks: list[Task], inputs: dict[str, Any] | None = None) -> str:
    crew = Crew(agents=agents, tasks=tasks, process=Process.sequential, max_rpm=10, verbose=False)
    try:
        result = crew.kickoff(inputs=inputs or {})
        return str(result)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"CrewAI execution failed: {exc}") from exc


@app.get("/")
def health() -> dict[str, str]:
    return {"status": "ok", "projects": "5", "routes": "/agent1 through /agent5"}


@app.post("/agent1")
def agent1(q: Query) -> dict[str, str]:
    """Research a topic and write an edited, cited ~600-word blog post."""
    llm = get_llm(0.5)
    researcher = Agent(
        role="Researcher",
        goal="Find current facts, trends, examples, and credible sources about {topic}.",
        backstory="You are a careful web researcher.",
        tools=[web_search],
        llm=llm,
        verbose=False,
    )
    writer = Agent(
        role="Writer",
        goal="Write an engaging approximately 600-word Markdown blog post about {topic}.",
        backstory="You write clear, well-structured articles.",
        llm=llm,
        verbose=False,
    )
    editor = Agent(
        role="Editor",
        goal="Edit the draft for clarity and factual accuracy, retaining source URLs.",
        backstory="You are a meticulous editor.",
        llm=llm,
        verbose=False,
    )
    research = Task(
        description="Research recent information, benefits, challenges, and examples for: {topic}. Include source URLs.",
        expected_output="Cited research notes.",
        agent=researcher,
    )
    draft = Task(
        description="Using the research notes, write a ~600-word Markdown post with title, intro, headings, examples, conclusion, and source links.",
        expected_output="Markdown article draft.",
        context=[research],
        agent=writer,
    )
    edit = Task(
        description="Polish and fact-check the draft against the notes. Return the final Markdown article only.",
        expected_output="Final edited Markdown article.",
        context=[research, draft],
        agent=editor,
    )
    return {"output": run_crew([researcher, writer, editor], [research, draft, edit], {"topic": q.input})}


@app.post("/agent2")
def agent2(q: Query) -> dict[str, str]:
    """Compare up to three competitor URLs supplied as text."""
    urls = re.findall(r"https?://[^\s,;]+", q.input)
    if not urls:
        raise HTTPException(status_code=422, detail="Provide one to three competitor URLs in input.")
    urls = [u.rstrip(".,)") for u in urls[:3]]
    llm = get_llm(0.3)
    scraper = Agent(
        role="Site Scraper",
        goal="Inspect competitor pages for product, features, and positioning.",
        backstory="You extract evidence from websites.",
        tools=[extract_website],
        llm=llm,
        verbose=False,
    )
    analyst = Agent(
        role="Pricing and News Analyst",
        goal="Research competitor pricing, plans, launches, and recent news.",
        backstory="You distinguish confirmed facts from unavailable information.",
        tools=[web_search, extract_website],
        llm=llm,
        verbose=False,
    )
    strategist = Agent(
        role="Strategist",
        goal="Synthesize evidence into a competitive intelligence report.",
        backstory="You write clear, evidence-based strategy reports.",
        llm=llm,
        verbose=False,
    )
    scan = Task(
        description=f"Inspect these competitor URLs for product, features, positioning, and pricing pages: {', '.join(urls)}. State when data cannot be verified.",
        expected_output="Evidence-based competitor notes with URLs.",
        agent=scraper,
    )
    news = Task(
        description=f"Search for recent launches, updates, customer sentiment, and pricing for: {', '.join(urls)}. Include source links and dates when available.",
        expected_output="Recent news and pricing notes with links.",
        agent=analyst,
    )
    report = Task(
        description="Create a Markdown report with Competitor Overview & Feature Comparison, Pricing Breakdown, Recent News & Launches, and a SWOT table covering each competitor. Cite URLs and label unknowns.",
        expected_output="Complete competitive intelligence Markdown report.",
        context=[scan, news],
        agent=strategist,
    )
    return {"output": run_crew([scraper, analyst, strategist], [scan, news, report])}


@app.post("/agent3")
def agent3(q: Query) -> dict[str, str]:
    """Turn a meeting transcript into summary, action items, and decisions."""
    llm = get_llm(0.2)
    summarizer = Agent(
        role="Summarizer",
        goal="Produce an accurate five-line meeting summary.",
        backstory="You distill meeting transcripts accurately.",
        llm=llm,
        verbose=False,
    )
    actions = Agent(
        role="Action Finder",
        goal="Extract every action, owner, and due date.",
        backstory="You never invent missing owners or deadlines.",
        llm=llm,
        verbose=False,
    )
    decisions = Agent(
        role="Decision Logger",
        goal="Extract concrete decisions agreed in the transcript.",
        backstory="You separate decisions from discussion.",
        llm=llm,
        verbose=False,
    )
    formatter = Agent(
        role="Formatter",
        goal="Combine findings into polished Markdown.",
        backstory="You create scannable meeting notes.",
        llm=llm,
        verbose=False,
    )
    t1 = Task(
        description="Summarize this transcript in exactly five concise lines, covering purpose, timeline, and outcomes:\n\n{transcript}",
        expected_output="Exactly five summary lines.",
        agent=summarizer,
    )
    t2 = Task(
        description="Extract every action item from this transcript. Include task, owner, and due date; use 'Not specified' if absent.\n\n{transcript}",
        expected_output="Action item rows with task, owner, due date.",
        agent=actions,
    )
    t3 = Task(
        description="List concrete decisions in this transcript.\n\n{transcript}",
        expected_output="Decision bullet list.",
        agent=decisions,
    )
    t4 = Task(
        description="Combine all preceding results into Markdown sections: ## Summary (5 lines), ## Action Items (table: Task | Owner | Due Date), ## Decisions Made (bullets). Do not add unsupported details.",
        expected_output="Complete Markdown meeting notes.",
        context=[t1, t2, t3],
        agent=formatter,
    )
    return {"output": run_crew([summarizer, actions, decisions, formatter], [t1, t2, t3, t4], {"transcript": q.input})}


@app.post("/agent4")
def agent4(q: Query) -> dict[str, str]:
    """Analyze CSV sales data; input must contain a header and sales rows."""
    try:
        df = pd.read_csv(StringIO(q.input))
        required = {"date", "product", "region", "units_sold", "unit_price", "revenue"}
        missing = sorted(required - set(df.columns))
        if missing:
            raise ValueError("Missing CSV columns: " + ", ".join(missing))
        if df.empty:
            raise ValueError("CSV has no data rows")
        for column in ["units_sold", "unit_price", "revenue"]:
            df[column] = pd.to_numeric(df[column], errors="raise")
        products = (
            df.groupby("product", as_index=False)
            .agg(revenue=("revenue", "sum"), units=("units_sold", "sum"))
            .sort_values("revenue", ascending=False)
        )
        regions = (
            df.groupby("region", as_index=False)
            .agg(revenue=("revenue", "sum"), units=("units_sold", "sum"))
            .sort_values("revenue", ascending=False)
        )
        metrics = {
            "total_rows": int(len(df)),
            "total_revenue": round(float(df.revenue.sum()), 2),
            "total_units_sold": int(df.units_sold.sum()),
            "average_revenue_per_sale": round(float(df.revenue.mean()), 2),
            "top_product": str(products.iloc[0].product),
            "top_region": str(regions.iloc[0].region),
            "by_product": products.to_dict(orient="records"),
            "by_region": regions.to_dict(orient="records"),
        }
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid sales CSV: {exc}") from exc
    llm = get_llm(0.1)
    analyst = Agent(
        role="Sales Analyst",
        goal="Write a precise report from supplied verified statistics.",
        backstory="You never change computed numbers or infer unsupported causes.",
        llm=llm,
        verbose=False,
    )
    task = Task(
        description=f"Create a Markdown report with Executive Summary, KPIs, Top 3 Findings, Product Breakdown table, and Region Breakdown table. Use only these exact computed statistics: {metrics}",
        expected_output="Accurate Markdown sales report.",
        agent=analyst,
    )
    return {"output": run_crew([analyst], [task])}


@app.post("/agent5")
def agent5(q: Query) -> dict[str, str]:
    """Classify and respond to a support ticket supplied as free text."""
    llm = get_llm(0.1)
    agent = Agent(
        role="Support Ticket Triage Agent",
        goal="Classify a support ticket and prepare a safe, helpful response.",
        backstory="You route billing, account access, and other requests accurately. Never claim an action such as a refund has already happened.",
        llm=llm,
        verbose=False,
    )
    task = Task(
        description=(
            "Handle this ticket: {ticket}. Classify as exactly one of billing, account_access, other. "
            "Billing and account_access are high priority; other is normal. Assign respectively to "
            "Billing & Payments Team, Account Security & Access Team, or Technical & Feature Support Team. "
            "Return a concise response with Ticket, Category, Priority, Assigned Team, and a helpful three-line Resolution. "
            "Do not promise refunds or claim access changes were completed."
        ),
        expected_output="Ticket classification and safe resolution in the specified fields.",
        agent=agent,
    )
    return {"output": run_crew([agent], [task], {"ticket": q.input})}


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 10000))
    uvicorn.run("app:app", host="0.0.0.0", port=port)
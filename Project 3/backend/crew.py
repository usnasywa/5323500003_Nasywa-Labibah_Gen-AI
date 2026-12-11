import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

from backend.tools import research_summary_tool, seo_analyse_tool, word_count_tool

PROJECT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_DIR / ".env")
load_dotenv(PROJECT_DIR.parents[1] / ".env")
load_dotenv(PROJECT_DIR.parents[2] / ".env")
load_dotenv(find_dotenv())

DEFAULT_CREW_MODEL = "gemini-3.8-flash"


def default_model() -> str:
    return os.getenv("GEMINI_CHAT_MODEL", DEFAULT_CREW_MODEL)


def _normalize_gemini_model(model: str) -> str:
    cleaned = model.strip()
    return cleaned if cleaned.startswith("gemini/") else f"gemini/{cleaned}"


@dataclass
class ContentBrief:
    topic: str
    audience: str
    tone: str
    target_words: int
    primary_keyword: str


def build_crew(brief: ContentBrief, model: str | None = None):
    from crewai import LLM, Agent, Crew, Process, Task

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set GEMINI_API_KEY in your .env file (get a free key at aistudio.google.com)"
        )

    selected_model = _normalize_gemini_model(model or default_model())
    llm = LLM(
        model=selected_model,
        api_key=api_key,
        temperature=0.7,
    )

    specs = [
        (
            "Senior Content Researcher",
            "Create an accurate research brief",
            [research_summary_tool],
        ),
        (
            "Expert Content Writer",
            f"Write a {brief.target_words}-word {brief.tone} article",
            [word_count_tool],
        ),
        (
            "Senior Content Editor",
            "Improve clarity, accuracy, flow, and audience fit",
            [word_count_tool],
        ),
        (
            "SEO Content Specialist",
            f"Optimise naturally for {brief.primary_keyword}",
            [word_count_tool, seo_analyse_tool],
        ),
    ]

    agents = [
        Agent(
            role=role,
            goal=goal,
            backstory=f"You are a careful {role.lower()}.",
            llm=llm,
            tools=agent_tools,
            verbose=False,
            allow_delegation=False,
        )
        for role, goal, agent_tools in specs
    ]

    descriptions = [
        f"Research {brief.topic} for {brief.audience}. Include concepts, facts, misconceptions, and an outline.",
        f"Write the complete article in a {brief.tone} tone using the research brief.",
        "Edit the article for publication quality without changing its intended voice.",
        f"Optimise the article for '{brief.primary_keyword}', add a meta description and SEO report.",
    ]
    outputs = [
        "Structured research brief",
        "Complete Markdown article",
        "Polished article and editor notes",
        "SEO-optimised article and report",
    ]

    tasks = []
    for description, output, agent in zip(descriptions, outputs, agents):
        tasks.append(
            Task(
                description=description,
                expected_output=output,
                agent=agent,
                context=[tasks[-1]] if tasks else [],
            )
        )

    return Crew(agents=agents, tasks=tasks, process=Process.sequential, verbose=False, memory=False)
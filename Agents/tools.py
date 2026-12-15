""" Deterministic and external tools used by the worker agent

External I/O tools used by the learning-resource discovery Swarm:
1. Async SQLite authentication, learner profile, and session storage
2. Async parallel search across GitHub, Hugging Face, YouTube, and Tavily
3. Clean PDF roadmap export

"""

#imports

import re
from pathlib import Path
from infra.config import get_settings
import asyncio
import hashlib
import os
import uuid
import aiosqlite
import httpx
from fpdf import FPDF
from huggingface_hub import HfApi
from tavily import AsyncTavilyClient
from core.models import DiscoveryResult, LearnerProfile, LearnerSession, OutputBySearch
from dotenv import load_dotenv

# --- Configuration & Environment Keys ---

load_dotenv()
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH: Path = get_settings().db_path
########## Tools for the learning-resource discovery Project ##########

# =====================================================================
# 1. ASYNC SQLITE AUTH & PROFILE STORAGE
# =====================================================================

def _hash_password(password: str) -> str:
    """Lightweight SHA-256 hash for local web login."""
    return hashlib.sha256(password.encode("utf-8")).hexdigest()

# In init_db:
async def init_db(db_path: str | Path = DB_PATH) -> None:
    """Create the learners and learner_sessions tables if they do not exist."""
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    async with aiosqlite.connect(db_file) as db:
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS learners (
                learner_id TEXT PRIMARY KEY,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                profile_json TEXT NOT NULL
            )
            """
        )
        await db.execute(
            """
            CREATE TABLE IF NOT EXISTS learner_sessions (
                thread_id TEXT PRIMARY KEY,
                learner_id TEXT NOT NULL,
                topic_title TEXT NOT NULL,
                result_json TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (learner_id) REFERENCES learners(learner_id)
            )
            """
        )
        await db.commit()

async def register_learner(
    username: str,
    password: str,
    profile: LearnerProfile,
    db_path: str = DB_PATH,
) -> LearnerProfile:
    """Register a new learner account and persist their LearnerProfile."""
    await init_db(db_path)
    learner_id = profile.learner_id or str(uuid.uuid4())
    stored_profile = profile.model_copy(update={"learner_id": learner_id})

    async with aiosqlite.connect(db_path) as db:
        cursor = await db.execute(
            "SELECT 1 FROM learners WHERE username = ?", (username.strip().lower(),)
        )
        if await cursor.fetchone():
            raise ValueError(f"Username '{username}' is already taken.")

        await db.execute(
            """
            INSERT INTO learners (learner_id, username, password_hash, profile_json)
            VALUES (?, ?, ?, ?)
            """,
            (
                learner_id,
                username.strip().lower(),
                _hash_password(password),
                stored_profile.model_dump_json(),
            ),
        )
        await db.commit()

    return stored_profile


async def login_learner(
    username: str,
    password: str,
    db_path: str = DB_PATH,
) -> LearnerProfile | None:
    """Verify username/password and return the saved LearnerProfile, or None if invalid."""
    await init_db(db_path)
    async with aiosqlite.connect(db_path) as db:
        cursor = await db.execute(
            "SELECT password_hash, profile_json FROM learners WHERE username = ?",
            (username.strip().lower(),),
        )
        row = await cursor.fetchone()

    if not row:
        return None

    stored_hash, profile_json = row
    if stored_hash != _hash_password(password):
        return None

    return LearnerProfile.model_validate_json(profile_json)


async def save_learner_profile(profile: LearnerProfile, db_path: str = DB_PATH) -> None:
    """Update an existing learner's saved profile (e.g., when they edit their goal or hours)."""
    await init_db(db_path)
    async with aiosqlite.connect(db_path) as db:
        await db.execute(
            "UPDATE learners SET profile_json = ? WHERE learner_id = ?",
            (profile.model_dump_json(), profile.learner_id),
        )
        await db.commit()


# =====================================================================
# 2. ASYNC MULTI-PROVIDER SEARCH TOOLS
# =====================================================================

async def search_github(
    client: httpx.AsyncClient,
    query: str,
    max_results: int = 4,
) -> list[OutputBySearch]:
    """Search GitHub repositories sorted by relevance/stars."""
    headers = {"Accept": "application/vnd.github+json"}
    if GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"

    resp = await client.get(
        "https://api.github.com/search/repositories",
        params={"q": query, "sort": "stars", "order": "desc", "per_page": max_results},
        headers=headers,
        timeout=15.0,
    )
    resp.raise_for_status()
    items = resp.json().get("items", [])

    return [
        OutputBySearch(
            platform="GitHub",
            title=item.get("full_name", "GitHub Repository"),
            url=item["html_url"],
            description=(item.get("description") or "")[:300],
        )
        for item in items
        if item.get("html_url")
    ]


async def search_huggingface(
    query: str,
    max_results: int = 3,
) -> list[OutputBySearch]:
    """Search Hugging Face models (runs sync HfApi in a worker thread to stay non-blocking)."""
    def _fetch() -> list[OutputBySearch]:
        api = HfApi()
        models = list(api.list_models(search=query, sort="downloads", direction=-1, limit=max_results))
        results: list[OutputBySearch] = []
        for m in models:
            if getattr(m, "id", None):
                tags = ", ".join((m.tags or [])[:5])
                results.append(
                    OutputBySearch(
                        platform="Hugging Face",
                        title=m.id,
                        url=f"https://huggingface.co/{m.id}",
                        description=f"Hugging Face model | Tags: {tags}" if tags else "Hugging Face model",
                    )
                )
        return results

    return await asyncio.to_thread(_fetch)


async def search_youtube(
    client: httpx.AsyncClient,
    query: str,
    max_results: int = 4,
) -> list[OutputBySearch]:
    """Search YouTube videos via YouTube Data API v3."""
    if not YOUTUBE_API_KEY:
        return []

    resp = await client.get(
        "https://www.googleapis.com/youtube/v3/search",
        params={
            "part": "snippet",
            "q": query,
            "type": "video",
            "maxResults": max_results,
            "key": YOUTUBE_API_KEY,
        },
        timeout=15.0,
    )
    resp.raise_for_status()
    items = resp.json().get("items", [])

    results: list[OutputBySearch] = []
    for item in items:
        video_id = item.get("id", {}).get("videoId")
        snippet = item.get("snippet", {})
        if video_id:
            results.append(
                OutputBySearch(
                    platform="YouTube",
                    title=snippet.get("title", "YouTube Video"),
                    url=f"https://www.youtube.com/watch?v={video_id}",
                    description=(snippet.get("description") or "")[:300],
                )
            )
    return results


async def search_tavily(
    query: str,
    max_results: int = 4,
) -> list[OutputBySearch]:
    """Search web documentation, tutorials, and articles via AsyncTavilyClient."""
    if not TAVILY_API_KEY:
        return []

    client = AsyncTavilyClient(api_key=TAVILY_API_KEY)
    response = await client.search(
        query=query,
        search_depth="basic",
        max_results=max_results,
    )

    return [
        OutputBySearch(
            platform="Web",
            title=item.get("title") or "Web Resource",
            url=item["url"],
            description=(item.get("content") or "")[:300],
        )
        for item in response.get("results", [])
        if item.get("url")
    ]


async def search_all_sources(queries: list[str]) -> list[OutputBySearch]:
    """
    Run all queries concurrently across GitHub, Hugging Face, YouTube, and Tavily.
    Safely ignores individual provider failures and deduplicates results by URL.
    """
    if not queries:
        return []

    async with httpx.AsyncClient() as http_client:
        tasks = []
        for q in queries:
            tasks.extend(
                [
                    search_github(http_client, q),
                    search_huggingface(q),
                    search_youtube(http_client, q),
                    search_tavily(q),
                ]
            )

        batches = await asyncio.gather(*tasks, return_exceptions=True)

    seen_urls: set[str] = set()
    merged_results: list[OutputBySearch] = []

    for batch in batches:
        if isinstance(batch, Exception):
            # Log or skip failed provider call without crashing the swarm
            continue
        for resource in batch:
            normalized_url = resource.url.rstrip("/")
            if normalized_url not in seen_urls:
                seen_urls.add(normalized_url)
                merged_results.append(resource)

    return merged_results

# =====================================================================
# 3. ASYNC SQLITE SESSION STORAGE
# =====================================================================
async def save_learner_session(
    session: LearnerSession,
    db_path: str = DB_PATH,
) -> LearnerSession:
    """Insert or update a learner's topic thread and its latest DiscoveryResult."""
    await init_db(db_path)
    thread_id = session.thread_id or str(uuid.uuid4())
    stored_session = session.model_copy(update={"thread_id": thread_id})
    result_json = stored_session.result.model_dump_json() if stored_session.result else None

    async with aiosqlite.connect(db_path) as db:
        await db.execute(
            """
            INSERT INTO learner_sessions (thread_id, learner_id, topic_title, result_json)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(thread_id) DO UPDATE SET
                topic_title = excluded.topic_title,
                result_json = excluded.result_json
            """,
            (thread_id, stored_session.learner_id, stored_session.topic_title, result_json),
        )
        await db.commit()

    return stored_session


async def list_learner_sessions(
    learner_id: str,
    db_path: str = DB_PATH,
) -> list[LearnerSession]:
    """Return all saved topic threads for a learner (newest first)."""
    await init_db(db_path)
    async with aiosqlite.connect(db_path) as db:
        cursor = await db.execute(
            """
            SELECT thread_id, learner_id, topic_title, result_json
            FROM learner_sessions
            WHERE learner_id = ?
            ORDER BY created_at DESC
            """,
            (learner_id,),
        )
        rows = await cursor.fetchall()

    sessions: list[LearnerSession] = []
    for thread_id, owner_id, topic_title, result_json in rows:
        result = DiscoveryResult.model_validate_json(result_json) if result_json else None
        sessions.append(
            LearnerSession(
                thread_id=thread_id,
                learner_id=owner_id,
                topic_title=topic_title,
                result=result,
            )
        )
    return sessions


async def load_learner_session(
    thread_id: str,
    db_path: str = DB_PATH,
) -> LearnerSession | None:
    """Load a single saved topic session by thread_id."""
    await init_db(db_path)
    async with aiosqlite.connect(db_path) as db:
        cursor = await db.execute(
            """
            SELECT thread_id, learner_id, topic_title, result_json
            FROM learner_sessions
            WHERE thread_id = ?
            """,
            (thread_id,),
        )
        row = await cursor.fetchone()

    if not row:
        return None

    tid, owner_id, topic_title, result_json = row
    result = DiscoveryResult.model_validate_json(result_json) if result_json else None
    return LearnerSession(
        thread_id=tid,
        learner_id=owner_id,
        topic_title=topic_title,
        result=result,
    )

# =====================================================================
# 4. CLEAN PDF ROADMAP GENERATOR (fpdf2)
# =====================================================================
def generate_roadmap_pdf(result: DiscoveryResult, output_path: str) -> str:
    """Export a DiscoveryResult roadmap to a clean PDF file and return its path."""
    unicode_map = str.maketrans(
        {
            "\u2010": "-",   # hyphen
            "\u2011": "-",   # non-breaking hyphen (fixes 4?Week, End?to?End, scikit?learn)
            "\u2012": "-",   # figure dash
            "\u2013": "-",   # en-dash
            "\u2014": "--",  # em-dash
            "\u2015": "--",  # horizontal bar
            "\u2212": "-",   # minus sign
            "\u2018": "'",   # left single quote
            "\u2019": "'",   # right single quote
            "\u201c": '"',   # left double quote
            "\u201d": '"',   # right double quote
            "\u2022": "*",   # bullet
            "\u2026": "...", # ellipsis
            "\u00a0": " ",   # non-breaking space
        }
    )

    def clean(text: str) -> str:
        return str(text).translate(unicode_map).encode("latin-1", "replace").decode("latin-1")

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    def write_line(text: str, height: int = 6, style: str = "", size: int = 10) -> None:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", style, size)
        pdf.multi_cell(pdf.epw, height, clean(text), new_x="LMARGIN", new_y="NEXT")

    # Title
    write_line(result.roadmap.title, height=9, style="B", size=16)
    pdf.ln(2)

    # Metadata bar
    meta = (
        f"Goal: {result.profile.goal} | "
        f"Level: {result.profile.current_level.capitalize()} | "
        f"Pace: {result.profile.hours_per_week} hrs/week | "
        f"Duration: {result.profile.target_duration_weeks} weeks"
    )
    write_line(meta, height=6, style="I", size=10)
    pdf.ln(3)

    # Summary
    write_line(result.roadmap.summary, height=6, style="", size=11)
    pdf.ln(4)

    resources_by_url = {r.url.rstrip("/"): r for r in result.ranked_resources}

    # Stages
    for stage in result.roadmap.stages:
        stripped_title = re.sub(
            rf"^Stage\s*{stage.stage_number}\s*:\s*",
            "",
            stage.stage_title,
            flags=re.IGNORECASE,
        )
        week_label = "week" if stage.duration_weeks == 1 else "weeks"
        stage_heading = (
            f"Stage {stage.stage_number}: {stripped_title} ({stage.duration_weeks} {week_label})"
        )

        write_line(stage_heading, height=8, style="B", size=13)

        write_line("Objectives:", height=6, style="B", size=10)
        for obj in stage.objective_skills:
            write_line(f"  - {obj}", height=5, style="", size=10)

        write_line("Curated Resources:", height=6, style="B", size=10)
        for url in stage.resource_urls:
            res = resources_by_url.get(url.rstrip("/"))
            if res:
                line = f"  * [{res.platform}] {res.title}: {res.url}"
            else:
                line = f"  * {url}"
            write_line(line, height=5, style="", size=10)

        write_line(f"Milestone Project: {stage.milestone_project}", height=6, style="B", size=10)
        pdf.ln(4)

    pdf.output(str(out_file))
    return str(out_file.resolve())
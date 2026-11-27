from __future__ import annotations

import os

import pytest

# LLM is disabled for the whole test suite by default — tests must never
# depend on a live OpenAI call or a real API key. Tests for the LLM code
# path mock the relevant client methods instead.
os.environ.setdefault("JOB_ENGINE_LLM_ENABLED", "false")
os.environ.setdefault("JOB_ENGINE_PERSIST_RESULTS", "false")
os.environ.setdefault("OPENAI_API_KEY", "")

from jobEngine.config.settings import get_settings  # noqa: E402
from jobEngine.models.profile import CandidateProfile, PersonalInfo, RoleInfo  # noqa: E402

get_settings.cache_clear()


@pytest.fixture(autouse=True)
def _in_memory_mongo():
    """Every test gets a fresh in-memory MongoDB; the real MONGODB_URI is never used."""
    import mongomock

    from jobEngine.persistence import mongo

    mongo.reset_for_tests(mongomock.MongoClient(tz_aware=True))
    yield
    mongo.reset_for_tests(None)


@pytest.fixture(autouse=True)
def _mongomock_bulk_write(monkeypatch):
    """mongomock's bulk_write predates pymongo 4.11's ``sort`` on ReplaceOne; replay ops one by one."""
    import mongomock
    from pymongo import ReplaceOne

    def bulk_write(self, requests, ordered=True, **_):
        for op in requests:
            assert isinstance(op, ReplaceOne), op
            self.replace_one(op._filter, op._doc, upsert=op._upsert)

    monkeypatch.setattr(mongomock.Collection, "bulk_write", bulk_write)


@pytest.fixture(autouse=True)
def _no_real_saved_jobs(monkeypatch):
    """Source + matching nodes reuse saved jobs; never read the real store in tests."""
    from jobEngine.graph.nodes import matching, source_discovery

    monkeypatch.setattr(matching, "list_saved_jobs", lambda: [])
    monkeypatch.setattr(source_discovery, "list_saved_jobs", lambda: [])


TEST_USERS_YAML = """
users:
  - id: candidate
    name: Test Candidate
    resume: Profile/virenderKumarAIResume.txt
"""


@pytest.fixture(autouse=True)
def _test_users(tmp_path, monkeypatch):
    """One user, ``candidate`` (the matching node's fallback id), read from a temp file:
    tests never depend on the real users in config/job_sources.yaml."""
    from jobEngine.config import users
    from jobEngine.persistence import applied_jobs

    path = tmp_path / "job_sources_users.yaml"
    path.write_text(TEST_USERS_YAML, encoding="utf-8")
    monkeypatch.setattr(users, "JOB_SOURCES_CONFIG_PATH", path)
    monkeypatch.setattr(applied_jobs, "_migrated", False)
    return path


@pytest.fixture()
def settings():
    get_settings.cache_clear()
    return get_settings()


@pytest.fixture()
async def browser_page():
    """A single headless Chromium page for adapter DOM-extraction tests.

    Tests use ``page.set_content(fixture_html)`` rather than ``page.goto`` —
    they exercise selector/extraction logic only, never real navigation, so
    they never touch the network or any SSRF-guarded code path.
    """
    from playwright.async_api import async_playwright

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        page = await browser.new_page()
        try:
            yield page
        finally:
            await browser.close()


@pytest.fixture()
def candidate_profile() -> CandidateProfile:
    return CandidateProfile(
        personal_information=PersonalInfo(
            name="Test Candidate", location="Noida, India", email="test@example.com", phone="+91 0000000000"
        ),
        professional_summary="Full Stack Developer with 7 years of experience in Next.js, React, Node.js, Python and GEN AI.",
        total_experience_years=7.0,
        current_role=RoleInfo(company="Acme", title="AI Full Stack Senior Developer", date_range_raw="2024 - Present", is_current=True),
        previous_roles=[],
        technical_skills={},
        ai_skills=["GEN AI", "LLMs", "RAG", "Agentic AI", "LangGraph"],
        cloud_skills=["AWS Lambda", "AWS EC2", "Docker", "CI/CD"],
        database_skills=["PostgreSQL", "MongoDB"],
        frontend_skills=["Next.js", "React.js", "TypeScript", "JavaScript"],
        backend_skills=["Node.js", "Python", "Express", "REST APIs", "Microservices"],
        ai_tools=["GitHub Copilot", "Cursor"],
        projects=[],
        education=[],
        domain_experience=[],
    )

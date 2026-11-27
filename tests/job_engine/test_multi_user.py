"""One job matched for several users (jobEngine/matching/multi_user.py)."""

from __future__ import annotations

import asyncio

import pytest

from jobEngine.config.settings import get_settings
from jobEngine.config.users import suitability_label
from jobEngine.graph.nodes import matching
from jobEngine.matching.multi_user import Candidate, experience_gate
from jobEngine.models.job import (
    CandidateFit,
    CandidateVerdict,
    Job,
    MultiJobMatchAnalysis,
    MultiRequirementCheck,
)
from jobEngine.models.profile import CandidateProfile, PersonalInfo


def _profile(name, years, skills):
    return CandidateProfile(
        personal_information=PersonalInfo(name=name), total_experience_years=years,
        technical_skills={"Skills": skills},
    )


VIRENDER = Candidate(
    id="virender", label="VIRENDER", name="Virender Kumar",
    profile=_profile("Virender Kumar", 8, ["React.js", "Node.js", "Python", "LangGraph"]),
    max_required_years=8, reject_if_core_missing=True,
)
SHUBHAM = Candidate(
    id="shubham", label="SHUBHAM", name="Shubham Pandey",
    profile=_profile("Shubham Pandey", 3, ["Python", "PyTorch", "LangGraph"]),
    max_required_years=3, reject_if_core_missing=True,
)


def _job(job_id, experience="", title="AI Engineer"):
    return Job(
        job_id=f"hash-{job_id}", source="linkedin", source_job_id=job_id, title=title, company="Acme",
        description="Build agentic LLM systems.", experience_required=experience or None,
        application_url=f"https://www.linkedin.com/jobs/view/{job_id}/",
        source_url=f"https://www.linkedin.com/jobs/view/{job_id}/", raw_text_hash=f"hash-{job_id}",
    )


@pytest.fixture
def llm(monkeypatch):
    """Fake matcher: ``llm.verdicts[requirement][user]``; records who each call judged."""
    monkeypatch.setenv("JOB_LLM_TOP_K", "-1")
    get_settings.cache_clear()

    class Fake:
        calls: list[tuple[str, list[str]]] = []
        requirements = {"LangGraph": ("core", {"virender": "met", "shubham": "met"})}

    def analyze(self, *, candidates, job, metrics):
        ids = [c for c, _ in candidates]
        Fake.calls.append((job.source_job_id, ids))
        metrics.calls += 1
        return MultiJobMatchAnalysis(
            requirements=[
                MultiRequirementCheck(requirement=req, tier=tier,
                                      verdicts=[CandidateVerdict(candidate=i, verdict=v[i]) for i in ids])
                for req, (tier, v) in Fake.requirements.items()
            ],
            candidates=[CandidateFit(candidate=i, explanation=f"fit for {i}") for i in ids],
        )

    monkeypatch.setattr(matching.LLMMatcher, "available", lambda self: True)
    monkeypatch.setattr(matching.LLMMatcher, "_get_structured_llm", lambda self: None)
    monkeypatch.setattr(matching.LLMMatcher, "analyze", analyze)
    Fake.calls = []
    yield Fake
    get_settings.cache_clear()


def _run(*jobs, minimum=50):
    state = {
        "validated_jobs": [j.model_dump(mode="json") for j in jobs],
        "candidates": [VIRENDER.to_state(), SHUBHAM.to_state()],
        "request": {"minimum_match_score": minimum},
    }
    out = asyncio.run(matching.matching_node(state))
    return {m["job"]["source_job_id"]: m for m in out["matched_jobs"]}, out["metrics"]


def test_both_fit_is_all_with_a_score_per_user(llm):
    matched, metrics = _run(_job("1", "3-5 years"))
    m = matched["1"]
    assert m["is_suitable"] == "ALL" and m["suitable_for"] == ["virender", "shubham"]
    assert set(m["user_scores"]) == {"virender", "shubham"}
    assert m["user_scores"]["shubham"]["explanation"] == "fit for shubham"
    assert not m["rejected"]
    # One call judged both users.
    assert llm.calls == [("1", ["virender", "shubham"])] and metrics["llm_calls"] == 1


def test_more_years_than_shubham_may_apply_with_is_virender_only_and_costs_no_shubham_tokens(llm):
    matched, _ = _run(_job("1", "5+ years"))
    m = matched["1"]
    assert m["is_suitable"] == "VIRENDER" and m["suitable_for"] == ["virender"]
    assert llm.calls == [("1", ["virender"])]  # Shubham's profile was never sent
    shubham = m["user_scores"]["shubham"]
    assert shubham["suitable"] is False and "5+ years" in shubham["reason"] and shubham["llm_analysis"] is None


def test_core_skill_only_one_user_has_decides_suitability(llm):
    llm.requirements = {
        "React": ("core", {"virender": "met", "shubham": "missing"}),
        "LangGraph": ("required", {"virender": "met", "shubham": "met"}),
    }
    m = _run(_job("1"))[0]["1"]
    assert m["is_suitable"] == "VIRENDER"
    assert "core requirement missing: React" in m["user_scores"]["shubham"]["reason"]
    # Top-level score/analysis is the suitable user's.
    assert m["match_score"] == m["user_scores"]["virender"]["match_score"]

    llm.requirements = {"PyTorch model training": ("core", {"virender": "missing", "shubham": "met"})}
    m = _run(_job("2"))[0]["2"]
    assert m["is_suitable"] == "SHUBHAM" and m["match_score"] == m["user_scores"]["shubham"]["match_score"]


def test_job_suiting_nobody_is_rejected_without_an_llm_call(llm):
    m = _run(_job("1", "10+ years"))[0]["1"]
    assert m["rejected"] is True and m["is_suitable"] == "NONE"
    assert "VIRENDER:" in m["rejection_reason"] and "SHUBHAM:" in m["rejection_reason"]
    assert llm.calls == []


def test_three_to_five_years_is_within_shubhams_limit():
    assert experience_gate(_job("1", "3-5 years"), SHUBHAM) is None
    assert experience_gate(_job("1", "3+ years"), SHUBHAM) is None
    assert "4+ years" in experience_gate(_job("1", "4+ years of Python"), SHUBHAM)
    assert experience_gate(_job("1", "8 years"), VIRENDER) is None
    assert experience_gate(_job("1", "9+ years"), VIRENDER)


def test_suitability_label_scales_past_two_users():
    users = [{"id": "a", "label": "A"}, {"id": "b", "label": "B"}, {"id": "c", "label": "C"}]
    assert suitability_label(["a", "b", "c"], users) == "ALL"
    assert suitability_label(["c", "a"], users) == "A+C"
    assert suitability_label([], users) == "NONE"

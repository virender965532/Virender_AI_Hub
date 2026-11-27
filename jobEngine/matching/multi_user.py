"""Matching one job for several users (``users:`` in ``config/job_sources.yaml``).

Per job and user, in this order (cheapest first, so tokens go only where they can matter):

1. Experience gate — the job's minimum required years (``fit_score.required_years_range``)
   above the user's ``max_required_years``: not suitable, never sent to the LLM for them.
2. Rules — ``rules.evaluate_rules`` with the user's profile and years.
3. One LLM call per job for every user still in (``llm_matcher.LLMMatcher.analyze``);
   each user's verdicts become their own ``JobMatchAnalysis`` and score (``fit_score``).
4. Suitable = not rejected (score at least the minimum) and, with
   ``reject_if_core_missing``, no core requirement missing for them.

``combine`` merges the users' results into one ``MatchedJob``: ``user_scores`` per user,
``suitable_for`` / ``is_suitable`` (ALL, a label, or NONE), and the top-level score and
analysis of the best-scoring suitable user (so existing consumers keep working). A job
suitable for nobody is rejected, as before.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..config.settings import EngineSettings
from ..config.users import UserConfig, suitability_label
from ..models.job import Job, JobMatchAnalysis, MatchedJob, RuleEvaluation, UserMatch
from ..models.profile import CandidateProfile
from .fit_score import fingerprint, required_years_range
from .rules import evaluate_rules
from .scorer import build_matched_job

# The single user of a run whose state has only ``candidate_profile`` (no ``candidates``).
FALLBACK_USER_ID = "candidate"


@dataclass(frozen=True)
class Candidate:
    id: str
    label: str
    name: str
    profile: CandidateProfile
    max_required_years: float | None = None
    min_match_score: float | None = None
    reject_if_core_missing: bool = False

    @property
    def years(self) -> float:
        return self.profile.total_experience_years

    def to_state(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "label": self.label,
            "name": self.name,
            "max_required_years": self.max_required_years,
            "min_match_score": self.min_match_score,
            "reject_if_core_missing": self.reject_if_core_missing,
            "profile": self.profile.model_dump(mode="json"),
        }

    @classmethod
    def from_state(cls, data: dict[str, Any]) -> "Candidate":
        return cls(
            id=data["id"],
            label=data.get("label") or data["id"].upper(),
            name=data.get("name") or data["id"],
            profile=CandidateProfile.model_validate(data.get("profile") or {}),
            max_required_years=data.get("max_required_years"),
            min_match_score=data.get("min_match_score"),
            reject_if_core_missing=bool(data.get("reject_if_core_missing", False)),
        )

    @classmethod
    def from_user(cls, user: UserConfig, profile: CandidateProfile) -> "Candidate":
        return cls(
            id=user.id,
            label=user.label,
            name=user.name,
            profile=profile,
            max_required_years=user.max_required_years,
            min_match_score=user.min_match_score,
            reject_if_core_missing=user.reject_if_core_missing,
        )


def candidates_from_state(state: dict[str, Any]) -> list[Candidate]:
    """The run's users; one fallback user built from ``candidate_profile`` when absent."""
    raw = state.get("candidates") or []
    if raw:
        return [Candidate.from_state(c) for c in raw]
    profile = CandidateProfile.model_validate(state.get("candidate_profile") or {})
    return [Candidate(id=FALLBACK_USER_ID, label=FALLBACK_USER_ID.upper(), name=FALLBACK_USER_ID, profile=profile)]


def candidates_fingerprint(candidates: list[Candidate]) -> str:
    """Changes when a user, their resume or a suitability setting changes."""
    parts: list[str] = []
    for c in candidates:
        parts += [
            c.id,
            c.profile.to_llm_context(),
            str(c.max_required_years),
            str(c.min_match_score),
            str(c.reject_if_core_missing),
        ]
    return fingerprint(*parts)


def llm_fingerprint(candidates: list[Candidate]) -> str:
    """What the LLM sees of the users (the analysis-cache key): ids and profiles only."""
    return fingerprint(*[part for c in candidates for part in (c.id, c.profile.to_llm_context())])


def experience_gate(job: Job, candidate: Candidate) -> str | None:
    """Why the job asks for more years than the user may apply with, or None."""
    if candidate.max_required_years is None:
        return None
    years = required_years_range(job)
    if years is None or years[0] <= candidate.max_required_years:
        return None
    return (
        f"job asks for {years[0]:g}+ years; {candidate.name} has {candidate.years:g} "
        f"(limit {candidate.max_required_years:g})"
    )


@dataclass
class UserChecks:
    """The cheap per-user checks of one job (no LLM)."""

    rules: dict[str, RuleEvaluation]
    gates: dict[str, str | None]

    def eligible(self, candidates: list[Candidate]) -> list[Candidate]:
        """Users the job can still suit: they are worth an LLM verdict."""
        return [c for c in candidates if self.rules[c.id].passed and not self.gates[c.id]]


def check_users(job: Job, candidates: list[Candidate], *, settings: EngineSettings) -> UserChecks:
    return UserChecks(
        rules={c.id: evaluate_rules(job, c.profile, settings=settings, candidate_years=c.years) for c in candidates},
        gates={c.id: experience_gate(job, c) for c in candidates},
    )


def _minimum(candidate: Candidate, request_minimum: float | None, settings: EngineSettings) -> float | None:
    if candidate.min_match_score is None:
        return request_minimum
    base = settings.minimum_match_score if request_minimum is None else request_minimum
    return max(base, candidate.min_match_score)


def blocked_match(candidate: Candidate, rule_eval: RuleEvaluation, reason: str | None) -> UserMatch:
    """A user the job can't suit before any LLM call (experience gate or rules)."""
    why = reason or "; ".join(rule_eval.rejection_reasons) or "failed hard-rejection rules"
    return UserMatch(
        user_id=candidate.id,
        label=candidate.label,
        name=candidate.name,
        match_score=0.0,
        recommendation="reject",
        suitable=False,
        reason=why,
        rule_evaluation=rule_eval,
        explanation=why,
    )


def user_match(
    job: Job,
    candidate: Candidate,
    rule_eval: RuleEvaluation,
    analysis: JobMatchAnalysis | None,
    *,
    settings: EngineSettings,
    minimum_match_score: float | None,
) -> UserMatch:
    minimum = _minimum(candidate, minimum_match_score, settings)
    matched = build_matched_job(
        job=job,
        profile=candidate.profile,
        rule_eval=rule_eval,
        llm_analysis=analysis,
        settings=settings,
        minimum_match_score=minimum,
    )
    suitable = not matched.rejected
    reason = ""
    if not rule_eval.passed:
        reason = "; ".join(rule_eval.rejection_reasons) or "failed hard-rejection rules"
    elif matched.rejected:
        reason = f"score {matched.match_score:g} is below the minimum {settings.minimum_match_score if minimum is None else minimum:g}"
    breakdown = matched.score_breakdown
    if rule_eval.passed and breakdown is not None and breakdown.core_missing and (
        candidate.reject_if_core_missing or not suitable
    ):
        suitable = False
        missing = [r.requirement for r in breakdown.requirements if r.tier == "core" and r.verdict == "missing"]
        reason = "; ".join(p for p in (reason, "core requirement missing: " + ", ".join(missing[:3])) if p)
    llm_analysis = matched.llm_analysis
    if llm_analysis is not None:
        llm_analysis = llm_analysis.model_copy(update={"recommendation": matched.recommendation})
    return UserMatch(
        user_id=candidate.id,
        label=candidate.label,
        name=candidate.name,
        match_score=matched.match_score,
        recommendation=matched.recommendation,
        suitable=suitable,
        reason=reason,
        rule_evaluation=rule_eval,
        llm_analysis=llm_analysis,
        score_breakdown=breakdown,
        matched_skills=matched.matched_skills,
        missing_required_skills=matched.missing_required_skills,
        strengths=matched.strengths,
        concerns=matched.concerns,
        explanation=matched.explanation,
    )


def combine(job: Job, matches: dict[str, UserMatch], candidates: list[Candidate]) -> MatchedJob:
    """One ``MatchedJob`` from every user's result; rejected when it suits nobody."""
    ordered = [matches[c.id] for c in candidates if c.id in matches]
    suitable = [m for m in ordered if m.suitable]
    # max() keeps the first of equal scores: config order breaks ties.
    best = max(suitable or ordered, key=lambda m: m.match_score)
    rejected = not suitable
    rule_eval = best.rule_evaluation or RuleEvaluation(passed=False, rule_score=0.0)
    return MatchedJob(
        job=job,
        match_score=best.match_score,
        recommendation=best.recommendation,
        rule_evaluation=rule_eval,
        llm_analysis=best.llm_analysis,
        score_breakdown=best.score_breakdown,
        matched_skills=best.matched_skills,
        missing_required_skills=best.missing_required_skills,
        strengths=best.strengths,
        concerns=best.concerns,
        explanation=best.explanation,
        rejected=rejected,
        rejection_reason="; ".join(f"{m.label}: {m.reason}" for m in ordered) if rejected else None,
        is_suitable=suitability_label([m.user_id for m in suitable], [{"id": c.id, "label": c.label} for c in candidates]),
        suitable_for=[m.user_id for m in suitable],
        user_scores={m.user_id: m for m in ordered},
    )


def reject_all(job: Job, checks: UserChecks, candidates: list[Candidate], reason: str) -> MatchedJob:
    """Rejected for every user for a job-level reason (e.g. not doable from India)."""
    matches = {c.id: blocked_match(c, checks.rules[c.id], reason) for c in candidates}
    matched = combine(job, matches, candidates)
    return matched.model_copy(update={"rejection_reason": reason, "explanation": reason})

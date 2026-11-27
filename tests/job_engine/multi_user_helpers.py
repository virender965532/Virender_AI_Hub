"""Test helpers for the multi-user matcher (jobEngine/matching/multi_user.py)."""

from __future__ import annotations

from jobEngine.models.job import (
    CandidateFit,
    CandidateVerdict,
    JobMatchAnalysis,
    MultiJobMatchAnalysis,
    MultiRequirementCheck,
)


def to_multi(analysis: JobMatchAnalysis, candidates) -> MultiJobMatchAnalysis:
    """The same single-candidate analysis for every candidate (ids or (id, profile) pairs)."""
    ids = [c[0] if isinstance(c, tuple) else c for c in candidates]
    return MultiJobMatchAnalysis(
        requirements=[
            MultiRequirementCheck(
                requirement=r.requirement,
                tier=r.tier,
                verdicts=[CandidateVerdict(candidate=i, verdict=r.verdict) for i in ids],
            )
            for r in analysis.requirements
        ],
        candidates=[
            CandidateFit(candidate=i, strengths=analysis.strengths, concerns=analysis.concerns,
                         explanation=analysis.explanation)
            for i in ids
        ],
        eligibility=analysis.eligibility,
    )


def multi_fake(single):
    """Adapt a fake ``analyze(self, *, profile, job, metrics) -> JobMatchAnalysis`` to the
    multi-candidate ``LLMMatcher.analyze(self, *, candidates, job, metrics)``."""

    def analyze(self, *, candidates, job, metrics):
        result = single(self, profile=candidates[0][1], job=job, metrics=metrics)
        return to_multi(result, candidates) if result is not None else None

    return analyze

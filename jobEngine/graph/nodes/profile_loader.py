"""LoadCandidateProfile node: every user's resume (``users:`` in config/job_sources.yaml)."""

from __future__ import annotations

import logging
from typing import Any

from ...guardrails.input_guardrails import validate_candidate_profile
from ...matching.multi_user import Candidate
from ...models.errors import ErrorSeverity, ErrorType, WorkflowError
from ...services.profile_loader import load_user_profiles

logger = logging.getLogger(__name__)


async def profile_loader_node(state: dict[str, Any]) -> dict[str, Any]:
    run_id = state.get("run_id")
    try:
        pairs = load_user_profiles()
    except (FileNotFoundError, ValueError) as exc:
        logger.error("profile_loader_node: %s", exc)
        return {
            "errors": [
                WorkflowError(
                    error_code="profile_not_found",
                    error_type=ErrorType.CONFIGURATION,
                    message=str(exc),
                    node="profile_loader",
                    severity=ErrorSeverity.CRITICAL,
                    retryable=False,
                    run_id=run_id,
                ).model_dump(mode="json")
            ],
            "degraded": True,
            "degraded_reason": "candidate profile could not be loaded",
        }

    errors: list[dict[str, Any]] = []
    for user, profile in pairs:
        problems = validate_candidate_profile(profile)
        errors += [
            WorkflowError(
                error_code="profile_validation_warning",
                error_type=ErrorType.VALIDATION,
                message=f"{user.id}: {problem}",
                node="profile_loader",
                severity=ErrorSeverity.MEDIUM,
                run_id=run_id,
            ).model_dump(mode="json")
            for problem in problems
        ]
        logger.info(
            "profile_loader_node: loaded user %r (%s years, %s skills, %s validation warning(s))",
            user.id, profile.total_experience_years, len(profile.all_skills()), len(problems),
        )
    return {
        "candidate_profile": pairs[0][1].model_dump(mode="json"),
        "candidates": [Candidate.from_user(user, profile).to_state() for user, profile in pairs],
        "errors": errors,
    }

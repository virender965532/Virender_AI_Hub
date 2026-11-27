"""The people jobs are matched for (``users:`` in ``config/job_sources.yaml``).

Every job is judged for every user in one LLM call (``matching/llm_matcher.py``);
each user gets their own score, and the job's ``is_suitable`` says who it fits:
``ALL`` (every user), one user's ``label`` (e.g. ``VIRENDER``), or several labels
joined by ``+`` once there are three or more users.

Adding a person is one entry here plus their resume file in ``Profile/``.
Without a ``users:`` section the engine falls back to one user read from
``Profile/virenderKumarAIResume.txt`` (the single-candidate setup this engine started with).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .settings import JOB_SOURCES_CONFIG_PATH, PROFILE_SUMMARY_PATH, PROJECT_ROOT

_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_-]{1,31}$")
ALL_USERS = "ALL"
NO_USERS = "NONE"


class UserConfig(BaseModel):
    """One entry of ``users:``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    name: str = Field(min_length=1, max_length=120)
    # Shown in is_suitable and the email; defaults to the id in capitals.
    label: str = ""
    # Resume text file, relative to the project root.
    resume: str
    enabled: bool = True
    # Overrides the years read from the resume ("7+ years of experience" -> 7).
    experience_years: float | None = Field(default=None, ge=0, le=60)
    # A job whose minimum required years is above this is not suitable for the user
    # (a "3-5 years" posting has minimum 3). None = no limit.
    max_required_years: float | None = Field(default=None, ge=0, le=60)
    # Raises the run's minimum match score for this user. None = the run's minimum.
    min_match_score: float | None = Field(default=None, ge=0, le=100)
    # A job where a core requirement is missing for this user is not suitable for them.
    reject_if_core_missing: bool = True

    @field_validator("id")
    @classmethod
    def _validate_id(cls, value: str) -> str:
        if not _ID_PATTERN.match(value):
            raise ValueError(f"user id {value!r} must be lowercase alnum/_/- and start with a letter")
        return value

    @model_validator(mode="after")
    def _fill_label(self) -> "UserConfig":
        label = (self.label or self.id).strip().upper()
        if label in (ALL_USERS, NO_USERS):
            raise ValueError(f"user label {label!r} is reserved")
        object.__setattr__(self, "label", label)
        return self

    @property
    def resume_path(self) -> Path:
        path = Path(self.resume)
        return path if path.is_absolute() else PROJECT_ROOT / path


def _default_users() -> list[UserConfig]:
    return [UserConfig(id="candidate", name="Candidate", resume=str(PROFILE_SUMMARY_PATH))]


def load_users(path: Path | None = None) -> list[UserConfig]:
    """Enabled users, in file order (the order of the email sections and the UI)."""
    cfg_path = path or JOB_SOURCES_CONFIG_PATH
    data: dict[str, Any] = {}
    if cfg_path.exists():
        with cfg_path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    raw_users = data.get("users") if isinstance(data, dict) else None
    if not raw_users:
        return _default_users()
    if not isinstance(raw_users, list):
        raise ValueError(f"{cfg_path}: 'users' must be a list")
    users: list[UserConfig] = []
    seen_ids: set[str] = set()
    seen_labels: set[str] = set()
    for i, raw in enumerate(raw_users):
        if not isinstance(raw, dict):
            raise ValueError(f"{cfg_path}: users[{i}] must be a mapping")
        user = UserConfig.model_validate(raw)
        if user.id in seen_ids or user.label in seen_labels:
            raise ValueError(f"{cfg_path}: duplicate user id/label {user.id!r}/{user.label!r}")
        seen_ids.add(user.id)
        seen_labels.add(user.label)
        if user.enabled:
            users.append(user)
    if not users:
        raise ValueError(f"{cfg_path}: every user is disabled")
    return users


def default_user_id(users: list[UserConfig] | None = None) -> str:
    """The first user: owner of jobs saved before users existed (they have no per-user data)."""
    return (users or load_users())[0].id


def suitability_label(suitable_ids: list[str], users: list[dict[str, Any]] | list[UserConfig]) -> str:
    """``ALL``, ``NONE``, or the labels of the users the job suits, joined by ``+``."""
    ids = [u["id"] if isinstance(u, dict) else u.id for u in users]
    labels = {(u["id"] if isinstance(u, dict) else u.id): (u["label"] if isinstance(u, dict) else u.label) for u in users}
    chosen = [i for i in ids if i in set(suitable_ids)]
    if not chosen:
        return NO_USERS
    if len(chosen) == len(ids):
        return ALL_USERS
    return "+".join(labels[i] for i in chosen)

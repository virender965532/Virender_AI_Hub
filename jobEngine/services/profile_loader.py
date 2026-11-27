"""Parse each user's resume text (``users:`` in ``config/job_sources.yaml``; formerly
``Profile/virenderKumarAIResume.txt``) into a ``CandidateProfile`` at runtime.

Nothing about the candidate is hard-coded in this module — every field comes
from the actual file content. If a section is missing or a line doesn't match
the expected shape, the corresponding field is left empty rather than guessed
or invented, per the engine's grounding requirement (docs/job_engine/
ARCHITECTURE.md "Matching must be grounded").

The section header names in Profile/virenderKumarAIResume.txt happen to be ALL CAPS
("PROFILE SUMMARY", "TECHNICAL SKILLS", "WORK EXPERIENCE", "KEY PROJECTS",
"EDUCATION") — this is used as the *only* structural assumption; nothing
else about wording or ordering is assumed beyond that.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path

from ..config.settings import get_settings
from ..config.users import UserConfig, load_users
from ..models.profile import CandidateProfile, EducationInfo, PersonalInfo, ProjectInfo, RoleInfo

logger = logging.getLogger(__name__)

_HEADER_RE = re.compile(r"^[A-Z][A-Z \-&/]{3,60}$")
_CONTACT_RE = re.compile(r"^(phone|email|linkedin)\s*:\s*(.+)$", re.IGNORECASE)
_ROLE_HEADER_RE = re.compile(r"^(.*?)\s*[—–-]{1,2}\s*(.+)$")
_ROLE_LOCATION_DATES_RE = re.compile(r"^(.*?)\s*\|\s*(.+)$")
_PROJECT_BULLET_RE = re.compile(r"^[•\-]\s*(.+?)\s*\(([^)]+)\)\s*[—–-]{1,2}\s*(.+)$")
_EDUCATION_LINE_RE = re.compile(r"^(.*?)\s*\(([^)]+)\)\s*,\s*(.*)$")
_INLINE_CATEGORY_RE = re.compile(r"^([A-Za-z][A-Za-z &/,()\-]{1,60}):\s+(.+,.+)$")
_YEARS_EXPERIENCE_RE = re.compile(r"(\d+(?:\.\d+)?)\+?\s*years?\s+of\s+experience", re.IGNORECASE)

_CATEGORY_TO_FIELD = {
    "front": "frontend_skills",
    "back": "backend_skills",
    "cloud": "cloud_skills",
    "database": "database_skills",
    "ai tool": "ai_tools",
}


_KNOWN_SECTIONS = {"PROFILE SUMMARY", "TECHNICAL SKILLS", "WORK EXPERIENCE", "KEY PROJECTS", "EDUCATION"}


def _split_sections(lines: list[str]) -> tuple[list[str], dict[str, list[str]]]:
    """Return (preamble_lines, {section_name: body_lines}).

    An ALL-CAPS line is a section header only if it is a known section or starts
    a new block (blank line before it) — otherwise an all-caps skill listed one
    per line ("HTML", "AWS IAM") would split the skills section.
    """
    preamble: list[str] = []
    sections: dict[str, list[str]] = {}
    current: str | None = None
    previous_blank = True
    for raw_line in lines:
        line = raw_line.rstrip("\n")
        stripped = line.strip()
        is_header = (
            bool(stripped)
            and bool(_HEADER_RE.match(stripped))
            and stripped.upper() == stripped
            and (stripped in _KNOWN_SECTIONS or previous_blank)
        )
        previous_blank = not stripped
        if is_header:
            current = stripped
            sections[current] = []
            continue
        if current is None:
            preamble.append(line)
        else:
            sections[current].append(line)
    return preamble, sections


def _parse_personal_info(preamble: list[str]) -> tuple[PersonalInfo, str]:
    """Returns (PersonalInfo, headline) from the lines before the first section."""
    contact_fields: dict[str, str] = {}
    plain_lines: list[str] = []
    for raw in preamble:
        stripped = raw.strip()
        if not stripped:
            continue
        m = _CONTACT_RE.match(stripped)
        if m:
            contact_fields[m.group(1).lower()] = m.group(2).strip()
        else:
            plain_lines.append(stripped)

    name = plain_lines[0] if len(plain_lines) >= 1 else ""
    headline = plain_lines[1] if len(plain_lines) >= 2 else ""
    location = plain_lines[2] if len(plain_lines) >= 3 else ""

    info = PersonalInfo(
        name=name,
        location=location,
        linkedin_url=contact_fields.get("linkedin", ""),
        email=contact_fields.get("email", ""),
        phone=contact_fields.get("phone", ""),
    )
    return info, headline


def _parse_summary(lines: list[str], *, headline: str) -> tuple[str, float | None]:
    text = " ".join(s.strip() for s in lines if s.strip())
    if not text:
        text = headline
    years: float | None = None
    m = _YEARS_EXPERIENCE_RE.search(text)
    if m:
        try:
            years = float(m.group(1))
        except ValueError:
            years = None
    return text, years


def _split_commas(text: str) -> list[str]:
    """Comma-separated values; a comma inside parentheses doesn't split
    ("Prompt Engineering (Chain-of-Thought, Few-Shot)" stays one value)."""
    out: list[str] = []
    depth = 0
    current = ""
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            out.append(current)
            current = ""
        else:
            current += ch
    out.append(current)
    return [v.strip() for v in out if v.strip()]


def _parse_technical_skills(lines: list[str]) -> dict[str, list[str]]:
    """``Category:`` followed by its skills — comma-separated, one per line, or both —
    up to the next ``Category:`` line. ``Category: a, b`` on one line works too."""
    skills: dict[str, list[str]] = {}
    category: str | None = None
    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped.endswith(":"):
            category = stripped[:-1].strip()
            skills.setdefault(category, [])
            continue
        inline = _INLINE_CATEGORY_RE.match(stripped)
        if inline:
            category = inline.group(1).strip()
            skills.setdefault(category, []).extend(_split_commas(inline.group(2)))
            continue
        if category:
            skills[category].extend(_split_commas(stripped))
    return {name: values for name, values in skills.items() if values}


def _bucket_technical_skills(technical_skills: dict[str, list[str]]) -> dict[str, list[str]]:
    buckets: dict[str, list[str]] = {
        "frontend_skills": [],
        "backend_skills": [],
        "cloud_skills": [],
        "database_skills": [],
        "ai_skills": [],
        "ai_tools": [],
    }
    for category, values in technical_skills.items():
        lower = category.strip().lower()
        if lower == "ai":
            buckets["ai_skills"].extend(values)
            continue
        matched = False
        for needle, field_name in _CATEGORY_TO_FIELD.items():
            if needle in lower:
                buckets[field_name].extend(values)
                matched = True
                break
        if not matched:
            # Unclassified category (e.g. a future new section) still counts as an AI-adjacent
            # or general skill via CandidateProfile.all_skills()'s technical_skills fallback.
            continue
    return buckets


def _parse_work_experience(lines: list[str]) -> list[RoleInfo]:
    roles: list[RoleInfo] = []
    current: RoleInfo | None = None
    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            continue
        role_match = _ROLE_HEADER_RE.match(stripped)
        loc_dates_match = _ROLE_LOCATION_DATES_RE.match(stripped) if current and not current.date_range_raw else None

        if stripped.startswith(("•", "- ")):
            if current:
                current.achievements.append(stripped.lstrip("•-").strip())
            continue

        if loc_dates_match and current and not current.date_range_raw:
            location, dates = loc_dates_match.groups()
            current.location = location.strip()
            current.date_range_raw = dates.strip()
            current.is_current = "present" in dates.lower()
            continue

        if role_match:
            company, title = role_match.groups()
            current = RoleInfo(company=company.strip(), title=title.strip())
            roles.append(current)
            continue

    return roles


def _parse_projects(lines: list[str]) -> list[ProjectInfo]:
    projects: list[ProjectInfo] = []
    current_org = ""
    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            continue
        bullet_match = _PROJECT_BULLET_RE.match(stripped)
        if bullet_match:
            name, date_range, stack = bullet_match.groups()
            projects.append(
                ProjectInfo(
                    name=name.strip(),
                    organization=current_org,
                    date_range_raw=date_range.strip(),
                    tech_stack=[s.strip() for s in stack.split(",") if s.strip()],
                )
            )
            continue
        if stripped.startswith("•") or stripped.startswith("-"):
            projects.append(ProjectInfo(name=stripped.lstrip("•-").strip(), organization=current_org))
            continue
        current_org = stripped
    return projects


def _parse_education(lines: list[str]) -> list[EducationInfo]:
    entries: list[EducationInfo] = []
    pending_degree: str | None = None
    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            continue
        if pending_degree is None:
            pending_degree = stripped
            continue
        m = _EDUCATION_LINE_RE.match(stripped)
        if m:
            institution, date_range, location = m.groups()
            entries.append(
                EducationInfo(
                    degree=pending_degree,
                    institution=institution.strip(),
                    date_range_raw=date_range.strip(),
                    location=location.strip(),
                )
            )
        else:
            entries.append(EducationInfo(degree=pending_degree, institution=stripped))
        pending_degree = None
    if pending_degree:
        entries.append(EducationInfo(degree=pending_degree))
    return entries


def _join_wrapped_lines(lines: list[str]) -> list[str]:
    """An indented line right after a bullet continues that bullet (resumes exported
    with hard-wrapped lines)."""
    out: list[str] = []
    for line in lines:
        if out and line[:1] in (" ", "\t") and line.strip() and out[-1].strip().startswith(("•", "-", "*")):
            out[-1] = out[-1].rstrip() + " " + line.strip()
            continue
        out.append(line)
    return out


def parse_summary_text(text: str) -> CandidateProfile:
    lines = _join_wrapped_lines(text.splitlines())
    preamble, sections = _split_sections(lines)
    personal_info, headline = _parse_personal_info(preamble)

    summary_lines = sections.get("PROFILE SUMMARY", [])
    summary_text, parsed_years = _parse_summary(summary_lines, headline=headline)

    technical_skills = _parse_technical_skills(sections.get("TECHNICAL SKILLS", []))
    buckets = _bucket_technical_skills(technical_skills)

    roles = _parse_work_experience(sections.get("WORK EXPERIENCE", []))
    current_role = next((r for r in roles if r.is_current), roles[0] if roles else None)
    previous_roles = [r for r in roles if r is not current_role]

    projects = _parse_projects(sections.get("KEY PROJECTS", []))
    education = _parse_education(sections.get("EDUCATION", []))

    total_years = parsed_years if parsed_years is not None else get_settings().candidate_total_experience_years

    return CandidateProfile(
        personal_information=personal_info,
        professional_summary=summary_text,
        total_experience_years=total_years,
        current_role=current_role,
        previous_roles=previous_roles,
        technical_skills=technical_skills,
        ai_skills=buckets["ai_skills"],
        cloud_skills=buckets["cloud_skills"],
        database_skills=buckets["database_skills"],
        frontend_skills=buckets["frontend_skills"],
        backend_skills=buckets["backend_skills"],
        ai_tools=buckets["ai_tools"],
        projects=projects,
        education=education,
        domain_experience=[],
    )


def load_candidate_profile_from_path(path: Path) -> CandidateProfile:
    if not path.exists():
        raise FileNotFoundError(
            f"Candidate profile source not found at {path}. Check the user's 'resume' path in "
            "config/job_sources.yaml (see docs/job_engine/CONFIGURATION.md)."
        )
    text = path.read_text(encoding="utf-8", errors="replace")
    profile = parse_summary_text(text)
    logger.info(
        "Loaded candidate profile: %s skills, %s roles, %s projects",
        len(profile.all_skills()),
        1 + len(profile.previous_roles) if profile.current_role else len(profile.previous_roles),
        len(profile.projects),
    )
    return profile


def _user_profile(user: UserConfig) -> CandidateProfile:
    profile = load_candidate_profile_from_path(user.resume_path)
    update: dict = {"personal_information": profile.personal_information.model_copy(update={"name": user.name})}
    if user.experience_years is not None:
        update["total_experience_years"] = user.experience_years
    profile = profile.model_copy(update=update)
    if not profile.all_skills():
        logger.warning(
            "Resume of user %r (%s) has no parseable skills: use 'Category:' lines with "
            "comma-separated skills (see Profile/virenderKumarAIResume.txt)", user.id, user.resume_path
        )
    return profile


def _resume_stamp(users: list[UserConfig]) -> tuple:
    stamp = []
    for user in users:
        try:
            stamp.append((user.id, user.resume_path.stat().st_mtime_ns))
        except FileNotFoundError:
            stamp.append((user.id, None))
    return tuple(stamp)


@lru_cache(maxsize=4)
def _load_user_profiles(users: tuple[UserConfig, ...], _stamp: tuple) -> tuple[tuple[UserConfig, CandidateProfile], ...]:
    return tuple((user, _user_profile(user)) for user in users)


def load_user_profiles() -> list[tuple[UserConfig, CandidateProfile]]:
    """(user, profile) for every enabled user in ``config/job_sources.yaml``, in file order.
    Re-read when a resume file changes."""
    users = tuple(load_users())
    return list(_load_user_profiles(users, _resume_stamp(list(users))))


def load_user_profile(user_id: str | None) -> CandidateProfile:
    """One user's profile; the first user's when ``user_id`` is unknown or None."""
    pairs = load_user_profiles()
    for user, profile in pairs:
        if user.id == user_id:
            return profile
    return pairs[0][1]


def load_candidate_profile() -> CandidateProfile:
    """The first user's profile (single-candidate callers: HR drafts, rejection analysis)."""
    return load_user_profiles()[0][1]

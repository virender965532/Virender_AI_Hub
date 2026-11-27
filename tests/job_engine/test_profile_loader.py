from __future__ import annotations

import textwrap
from pathlib import Path

from jobEngine.config.settings import PROJECT_ROOT
from jobEngine.services.profile_loader import load_candidate_profile_from_path, parse_summary_text


VIRENDER = PROJECT_ROOT / "Profile" / "virenderKumarAIResume.txt"
SHUBHAM = PROJECT_ROOT / "Profile" / "shubhamPandeyResume.txt"


def test_parses_real_virender_resume():
    profile = load_candidate_profile_from_path(VIRENDER)
    assert profile.personal_information.name == "Virender Kumar"
    assert profile.personal_information.phone  # present internally...
    assert profile.total_experience_years == 7.0  # "7+ years"; config overrides it to 8
    assert profile.current_role is not None
    assert profile.current_role.company == "Impressico Business Solutions"
    for skill in ("Next.js", "React.js", "Git", "REST APIs", "LangGraph"):
        assert skill in profile.all_skills()
    assert len(profile.previous_roles) >= 2
    assert profile.education


def test_parses_real_shubham_resume():
    profile = load_candidate_profile_from_path(SHUBHAM)
    assert profile.total_experience_years == 3.0
    assert profile.current_role is not None and profile.current_role.company == "Gartner"
    assert [r.company for r in profile.previous_roles] == ["Impressico Business Solutions", "Isoftra Digital Private Limited"]
    skills = profile.all_skills()
    for skill in ("Python", "PyTorch", "LangGraph", "RAGAS", "Prompt Engineering (Chain-of-Thought, Few-Shot)"):
        assert skill in skills
    assert "React.js" not in skills


def test_inline_category_and_wrapped_bullets():
    text = textwrap.dedent(
        """        Jane Doe
        Engineer

        TECHNICAL SKILLS

        Programming & Frameworks: Python, SQL, Prompting (CoT, Few-Shot)

        WORK EXPERIENCE

        Acme — Engineer
        India | 2024 – Present

        -   Built a thing that
            spans two lines.
        """
    )
    profile = parse_summary_text(text)
    assert profile.technical_skills["Programming & Frameworks"] == ["Python", "SQL", "Prompting (CoT, Few-Shot)"]
    assert profile.current_role.achievements == ["Built a thing that spans two lines."]


def test_configured_users_load_with_name_and_years_overrides(_test_users):
    from jobEngine.services.profile_loader import load_user_profiles

    _test_users.write_text(textwrap.dedent(f"""\
        users:
          - {{id: virender, name: Virender Kumar, resume: {VIRENDER}, experience_years: 8, max_required_years: 8}}
          - {{id: shubham, name: Shubham Pandey, resume: {SHUBHAM}, max_required_years: 3}}
        """), encoding="utf-8")
    (v_user, v), (s_user, s) = load_user_profiles()
    assert (v_user.label, v.total_experience_years) == ("VIRENDER", 8)
    assert (s_user.label, s.personal_information.name, s.total_experience_years) == ("SHUBHAM", "Shubham Pandey", 3.0)


def test_skills_one_per_line_with_all_caps_entries():
    text = textwrap.dedent(
        """\
        Jane Doe
        Engineer

        TECHNICAL SKILLS

        Front-End Development:
        React.js
        HTML
        CSS, Tailwind

        Cloud & Infrastructure:
        AWS IAM
        AWS VPC
        Git

        WORK EXPERIENCE
        Acme — Engineer
        """
    )
    profile = parse_summary_text(text)
    assert profile.frontend_skills == ["React.js", "HTML", "CSS", "Tailwind"]
    assert profile.cloud_skills == ["AWS IAM", "AWS VPC", "Git"]
    assert profile.current_role is not None and profile.current_role.company == "Acme"


def test_phone_never_appears_in_llm_context():
    profile = load_candidate_profile_from_path(SHUBHAM)
    context_text = profile.to_llm_context()
    assert profile.personal_information.phone not in context_text
    assert profile.personal_information.email not in context_text


def test_parser_degrades_gracefully_on_minimal_input():
    minimal = "Jane Doe\nSoftware Engineer\n\nPROFILE SUMMARY\nGeneralist with 3 years of experience.\n"
    profile = parse_summary_text(minimal)
    assert profile.personal_information.name == "Jane Doe"
    assert profile.total_experience_years == 3.0
    assert profile.current_role is None
    assert profile.projects == []
    assert profile.education == []


def test_missing_file_raises(tmp_path: Path):
    import pytest

    with pytest.raises(FileNotFoundError):
        load_candidate_profile_from_path(tmp_path / "nope.txt")

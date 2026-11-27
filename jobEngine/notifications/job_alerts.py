"""Email the jobs of a finished run whose match score is above a threshold.

Called after a run's jobs are saved (manual search and scheduled run alike).
One email, grouped by user (``users:`` in config/job_sources.yaml, in that order):
"Suitable jobs for <user>" lists the jobs that suit that user (``suitable_for``)
with their own score above the threshold, best first, each tagged with the job's
``is_suitable`` (ALL / VIRENDER / SHUBHAM). A job suiting several users is listed
in each of their sections. Each job is mailed once per user: a successful send adds
the user to ``mailed_for`` on its saved-jobs document, and later runs skip it for them.

When a mailed job's posting lists an email address, the LLM reads it into an
``HREmail`` (``hr_drafts.extract_hr_email``). If it is an HR / recruiter address the
alert shows, highlighted, the posting's sentence quoting it and a "Create draft
email" link; opening that link runs the Autonomous Application Agent with the job
description and the profile and saves the draft (``/hr-draft/<saved key>``). The
extraction is stored on the saved job (``hr_contact``) so a retried alert reuses it.

Environment (defaults in brackets):
    JOB_MAIL_THRESHOLD_SCORE [unset = off]  mail jobs scoring strictly above this
    JOB_MAIL_TO              [virenderfullstack@gmail.com] one or more recipients, as a
                             comma list (a@x.com,b@y.com) or a JSON array (["a@x.com","b@y.com"]);
                             each gets its own copy
    JOB_CRON_SAVED_JOBS_URL  [https://ai.ritishka.in/saved-jobs] link in the email
    JOB_HR_DRAFT_URL         [https://ai.ritishka.in/hr-draft] "Create draft email" link
plus the SMTP settings read by ``email.send_email``.
"""

from __future__ import annotations

import html
import json
import logging
import os
from typing import Any
from urllib.parse import quote

from ..config.users import UserConfig, load_users
from ..persistence.saved_jobs import (
    mark_jobs_mailed,
    record_hr_contact,
    saved_job_key,
    stored_hr_contacts,
    unmailed_job_keys,
)
from .email import email_configured, send_email
from .hr_drafts import extract_hr_email, find_hr_email

logger = logging.getLogger(__name__)

_DEFAULT_TO = "virenderfullstack@gmail.com"


def mail_recipients() -> list[str]:
    """``JOB_MAIL_TO`` as a list: a JSON array or comma/semicolon separated, duplicates dropped."""
    raw = os.getenv("JOB_MAIL_TO", "").strip()
    items: list[Any] = []
    if raw.startswith("["):
        try:
            parsed = json.loads(raw)
            items = parsed if isinstance(parsed, list) else []
        except ValueError:
            logger.warning("JOB_MAIL_TO is not a valid JSON array; reading it as a comma list")
    if not items:
        items = raw.strip("[]").replace(";", ",").split(",")
    out: list[str] = []
    for item in items:
        addr = str(item).strip().strip("'\"").strip()
        if addr and addr.lower() not in {a.lower() for a in out}:
            out.append(addr)
    return out or [_DEFAULT_TO]


_DEFAULT_SAVED_JOBS_URL = "https://ai.ritishka.in/saved-jobs"
_DEFAULT_HR_DRAFT_URL = "https://ai.ritishka.in/hr-draft"
_HIGHLIGHT = "background:#fff3a3;padding:2px 6px;border-radius:3px;font-weight:bold"


def mail_threshold() -> float | None:
    raw = (os.getenv("JOB_MAIL_THRESHOLD_SCORE") or "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        logger.warning("JOB_MAIL_THRESHOLD_SCORE=%r is not a number; job emails are off", raw)
        return None


def _user_result(matched: dict[str, Any], user_id: str | None) -> dict[str, Any]:
    """The user's own result (score, breakdown) of a job; the top-level one if absent."""
    if user_id:
        mine = (matched.get("user_scores") or {}).get(user_id)
        if mine:
            return mine
    return matched


def _score(matched: dict[str, Any], user_id: str | None = None) -> float:
    try:
        return float(_user_result(matched, user_id).get("match_score") or 0)
    except (TypeError, ValueError):
        return 0.0


def _line(matched: dict[str, Any], user_id: str | None = None) -> tuple[str, str, str]:
    """(heading, details, link) for one job, scored for ``user_id``."""
    job = matched.get("job") or {}
    tag = f"[{matched['is_suitable']}] " if matched.get("is_suitable") else ""
    heading = (
        f"{round(_score(matched, user_id))}% · {tag}{job.get('title') or 'Untitled'} "
        f"at {job.get('company') or 'Unknown company'}"
    )
    details = " · ".join(p for p in (job.get("location"), job.get("remote_type"), job.get("source")) if p)
    b = _user_result(matched, user_id).get("score_breakdown") or {}
    if b:
        details += (" — " if details else "") + (
            f"skills {round(b.get('skills') or 0)}, experience {round(b.get('experience') or 0)}, "
            f"keywords {round(b.get('keywords') or 0)}"
        )
    return heading, details, str(job.get("application_url") or job.get("source_url") or "")


def hr_draft_link(key: str) -> str:
    base = os.getenv("JOB_HR_DRAFT_URL", "").strip() or _DEFAULT_HR_DRAFT_URL
    return f"{base.rstrip('/')}/{quote(key, safe=':')}"


def _hr_note(key: str, contact: dict[str, Any] | None) -> tuple[str, str]:
    """(plain text, html) for a job's HR email; empty unless the posting lists an HR address."""
    if not contact or not contact.get("is_hr_mail") or not contact.get("email_id"):
        return "", ""
    email = str(contact["email_id"])
    sentence = str(contact.get("reason") or "") or f"HR email id: {email}"
    link = hr_draft_link(key)
    text = f'HR email in the posting: "{sentence}"\nCreate draft email: {link}'
    # The sentence, highlighted, with the address underlined.
    quoted = html.escape(sentence)
    at = sentence.lower().find(email.lower())
    if at >= 0:
        quoted = (
            html.escape(sentence[:at]) + f"<u>{html.escape(sentence[at:at + len(email)])}</u>"
            + html.escape(sentence[at + len(email):])
        )
    note_html = (
        f'<div style="margin-top:4px"><span style="{_HIGHLIGHT}">&ldquo;{quoted}&rdquo;</span>'
        f' &nbsp;<a href="{html.escape(link, quote=True)}">Create draft email</a></div>'
    )
    return text, note_html


Section = tuple[UserConfig, list[dict[str, Any]]]


def _compose(sections: list[Section], threshold: float, contacts: dict[str, dict[str, Any]]) -> tuple[str, str, str]:
    """(subject, text, html): one section per user, "Suitable jobs for <name> (n)"."""
    saved_url = os.getenv("JOB_CRON_SAVED_JOBS_URL", "").strip() or _DEFAULT_SAVED_JOBS_URL
    unique = {saved_job_key(j) or str(id(j)): j for _, jobs in sections for j in jobs}
    if len(sections) == 1 and len(sections[0][1]) == 1:
        user, (only,) = sections[0]
        job = only.get("job") or {}
        subject = (
            f"{round(_score(only, user.id))}% match for {user.name}: "
            f"{job.get('title') or 'New job'} at {job.get('company') or ''}"
        ).strip()
    else:
        per_user = ", ".join(f"{user.name} {len(jobs)}" for user, jobs in sections)
        subject = f"{len(unique)} new jobs above {threshold:g}% match ({per_user})"
    with_hr = sum(1 for k in unique if _hr_note(k, contacts.get(k))[0])
    if with_hr:
        subject += f" ({with_hr} with HR email)"

    text_parts, html_parts = [], []
    for user, jobs in sections:
        heading_text = f"Suitable jobs for {user.name} ({len(jobs)})"
        text_parts.append(f"===== {heading_text} =====")
        html_items = []
        for matched in jobs:
            heading, details, link = _line(matched, user.id)
            key = saved_job_key(matched) or ""
            note_text, note_html = _hr_note(key, contacts.get(key))
            text_parts.append("\n".join(p for p in (heading, details, link, note_text) if p))
            title = html.escape(heading)
            if link:
                title = f'<a href="{html.escape(link, quote=True)}">{title}</a>'
            html_items.append(
                f"<li style=\"margin-bottom:10px\"><b>{title}</b>"
                + (f"<br><small>{html.escape(details)}</small>" if details else "")
                + note_html
                + "</li>"
            )
        html_parts.append(
            f'<h3 style="margin:18px 0 6px">{html.escape(heading_text)}</h3><ul>{"".join(html_items)}</ul>'
        )

    text = "\n\n".join(text_parts) + f"\n\nAll saved jobs: {saved_url}\n"
    body = (
        f"<p>Jobs scoring above {threshold:g}%, grouped by who they suit:</p>{''.join(html_parts)}"
        f'<p><a href="{html.escape(saved_url, quote=True)}">Open saved jobs</a></p>'
    )
    return subject, text, body


def _hr_contacts(jobs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """``HREmail`` (as a dict) per saved key, for the jobs whose posting contains an email address."""
    with_email = {}
    for matched in jobs:
        key = saved_job_key(matched)
        if key and find_hr_email(matched.get("job") or {}):
            with_email[key] = matched
    if not with_email:
        return {}

    contacts = stored_hr_contacts(list(with_email))  # from an earlier run whose alert failed to send
    for key, matched in with_email.items():
        if key in contacts:
            continue
        contact = extract_hr_email(matched.get("job") or {}).model_dump()
        logger.info("HR email for %s: %s (is_hr_mail=%s)", key, contact["email_id"], contact["is_hr_mail"])
        contacts[key] = contact
        record_hr_contact(key, contact)
    return contacts


def _sections(result: dict[str, Any], threshold: float) -> list[Section]:
    """Per user (config order): this run's jobs suiting them above the threshold and not
    yet mailed to them, best first."""
    candidates: dict[str, dict[str, Any]] = {}
    for matched in result.get("jobs") or []:
        if not isinstance(matched, dict) or matched.get("rejected"):
            continue
        key = saved_job_key(matched)
        if key:
            candidates[key] = matched
    sections: list[Section] = []
    if not candidates:
        return sections
    for user in load_users():
        mine = {
            key: m for key, m in candidates.items()
            if user.id in (m.get("suitable_for") or []) and _score(m, user.id) > threshold
        }
        pending = unmailed_job_keys(list(mine), user.id) if mine else set()
        jobs = sorted((mine[k] for k in pending), key=lambda m: _score(m, user.id), reverse=True)
        if jobs:
            sections.append((user, jobs))
    return sections


def mail_high_score_jobs(result: dict[str, Any]) -> int:
    """Email this run's not-yet-mailed jobs scoring above the threshold, grouped by user;
    returns how many distinct jobs were mailed."""
    threshold = mail_threshold()
    if threshold is None:
        return 0
    sections = _sections(result, threshold)
    if not sections:
        return 0
    unique = {saved_job_key(j): j for _, jobs in sections for j in jobs}
    if not email_configured():
        # Checked before the HR email extraction: an alert that can't be sent would retry it every run.
        logger.warning("%s job(s) above %s%% not mailed: EMAIL_SENDER / EMAIL_PASSWORD missing", len(unique), threshold)
        return 0

    contacts = _hr_contacts(list(unique.values()))
    recipients = mail_recipients()
    subject, text, body = _compose(sections, threshold, contacts)
    # One copy per recipient, so nobody sees the others' addresses.
    sent = [to for to in recipients if send_email(to, subject, text, html=body)]
    if not sent:
        return 0  # not stamped: the next run retries (stored extractions are reused)
    failed = [to for to in recipients if to not in sent]
    if failed:
        logger.warning("Job alert not delivered to %s (not retried: others received it)", ", ".join(failed))
    for user, jobs in sections:
        mark_jobs_mailed([saved_job_key(j) for j in jobs], user.id)
    logger.info(
        "Mailed %s job(s) above %s%% to %s (%s; run %s)", len(unique), threshold, ", ".join(sent),
        ", ".join(f"{u.id}: {len(j)}" for u, j in sections), result.get("run_id"),
    )
    return len(unique)

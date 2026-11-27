"""Cumulative store of every recommended job across search runs (MongoDB).

``repository.py`` keeps one document per run; this module keeps a single
de-duplicated library of matched jobs (LLM score, strengths, concerns, full
description, skills, ...) for the Saved Jobs page, in the ``saved_jobs``
collection — one document per job, ``_id`` = ``saved_key``.

A job is keyed by ``<source>:<source_job_id>`` when the source exposes a stable
id (LinkedIn does), otherwise by the content-hash ``job_id``. Seeing a job again
in a later run refreshes its scores and ``last_seen_at``; ``first_seen_at`` and
the per-user state are kept.

Each job holds every user's result (``user_scores``, ``suitable_for``, ``is_suitable``;
see ``matching/multi_user.py``) and per-user state: ``status_by_user``,
``applied_at_by_user`` and ``mailed_for``. ``user_view`` turns a document into what
one user sees (their score and status) or, for "all", the combined view. Documents
saved before users existed (single ``status`` / ``applied_at`` / ``mailed_at``) are
read as the first user's.

Jobs older than ``SAVED_JOBS_MAX_AGE_HOURS`` (default 24) are purged whenever the
store is written by a search run or read by the Saved Jobs page. Age is taken
from the job's posted date, falling back to when it was first saved; it is
stored as ``age_ref`` (a BSON date) so the purge is a single ``delete_many``.
"""

from __future__ import annotations

import logging
import os
import threading
from datetime import datetime, timedelta, timezone
from typing import Any

from pymongo import DESCENDING, ReplaceOne

from ..config.users import load_users, suitability_label
from .applied_jobs import forget_applied_job, record_applied_job
from .mongo import SAVED_JOBS_COLLECTION, get_collection, to_bson_safe

logger = logging.getLogger(__name__)

_lock = threading.Lock()
_MAX_RUN_IDS = 20
# Internal fields never returned to callers (saved_key already mirrors _id).
_HIDDEN_FIELDS = {"_id": 0, "age_ref": 0}

SAVED_JOB_STATUSES = ("new", "interested", "applied", "not_interested")


def _saved_jobs():
    return get_collection(SAVED_JOBS_COLLECTION)


def _max_age() -> timedelta | None:
    """``SAVED_JOBS_MAX_AGE_HOURS``; 0 or negative disables the purge."""
    try:
        hours = float((os.getenv("SAVED_JOBS_MAX_AGE_HOURS") or "24").strip())
    except ValueError:
        hours = 24.0
    return timedelta(hours=hours) if hours > 0 else None


def _parse_ts(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        ts = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)


def job_age_reference(saved: dict[str, Any]) -> datetime | None:
    """Posted date when the source gave one, else when the job was first saved."""
    return _parse_ts((saved.get("job") or {}).get("posted_date")) or _parse_ts(saved.get("first_seen_at"))


def _purge_expired(*, now: datetime | None = None) -> int:
    max_age = _max_age()
    if max_age is None:
        return 0
    cutoff = (now or datetime.now(timezone.utc)) - max_age
    # Jobs with no usable date have age_ref null, which $lt never matches: kept.
    removed = _saved_jobs().delete_many({"age_ref": {"$lt": cutoff}}).deleted_count
    if removed:
        logger.info("Saved jobs store: purged %s jobs older than %s", removed, max_age)
    return removed


def saved_job_key(matched: dict[str, Any]) -> str | None:
    job = matched.get("job") or {}
    source = job.get("source") or "unknown"
    if job.get("source_job_id"):
        return f"{source}:{job['source_job_id']}"
    if job.get("job_id"):
        return f"{source}:{job['job_id']}"
    return None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# --- per-user state -------------------------------------------------------------

# Fields of a user's result (``UserMatch``) that replace the top-level ones in their view.
_USER_FIELDS = (
    "match_score", "recommendation", "rule_evaluation", "llm_analysis", "score_breakdown",
    "matched_skills", "missing_required_skills", "strengths", "concerns", "explanation",
)


def per_user_state(doc: dict[str, Any], default_user: str) -> dict[str, Any]:
    """``status_by_user`` / ``applied_at_by_user`` / ``mailed_for``, reading a document saved
    before users existed (single ``status`` / ``applied_at`` / ``mailed_at``) as ``default_user``'s."""
    status_by_user = dict(doc.get("status_by_user") or {})
    applied_at_by_user = dict(doc.get("applied_at_by_user") or {})
    mailed_for = list(doc.get("mailed_for") or [])
    if "status_by_user" not in doc and doc.get("status") and doc["status"] != "new":
        status_by_user[default_user] = doc["status"]
    if "applied_at_by_user" not in doc and doc.get("applied_at"):
        applied_at_by_user[default_user] = doc["applied_at"]
    if "mailed_for" not in doc and doc.get("mailed_at"):
        mailed_for = [default_user]
    return {"status_by_user": status_by_user, "applied_at_by_user": applied_at_by_user, "mailed_for": mailed_for}


def user_view(doc: dict[str, Any], user_id: str | None, users=None) -> dict[str, Any] | None:
    """What ``user_id`` sees of a saved job — their score, analysis and status — or None
    when the job doesn't suit them. ``user_id`` None: every user's data, top-level score
    of the best suitable user, ``status`` shared by the suitable users (else "mixed")."""
    users = users or load_users()
    default_user = users[0].id
    view = {k: v for k, v in doc.items() if k not in ("_id", "age_ref")}
    view.update(per_user_state(doc, default_user))
    if not doc.get("user_scores"):
        # Saved before users existed: it was matched for the first user only.
        view["suitable_for"] = [default_user]
        view["is_suitable"] = suitability_label([default_user], users)
    suitable = view.get("suitable_for") or []
    if user_id is None:
        statuses = {view["status_by_user"].get(u, "new") for u in suitable} or {"new"}
        view["status"] = statuses.pop() if len(statuses) == 1 else "mixed"
        applied = [view["applied_at_by_user"][u] for u in suitable if view["applied_at_by_user"].get(u)]
        view["applied_at"] = max(applied) if applied else None
        return view
    if user_id not in suitable:
        return None
    mine = (doc.get("user_scores") or {}).get(user_id)
    if mine:
        view.update({k: mine.get(k) for k in _USER_FIELDS if k in mine})
    view["status"] = view["status_by_user"].get(user_id, "new")
    view["applied_at"] = view["applied_at_by_user"].get(user_id)
    view["view_user"] = user_id
    return view


def _merged_doc(
    matched: dict[str, Any], previous: dict[str, Any] | None, *, key: str, run_id: str, seen_at: str, default_user: str
) -> dict[str, Any]:
    run_ids = list((previous or {}).get("run_ids") or [])
    if run_id and run_id not in run_ids:
        run_ids.append(run_id)
    # A re-run may miss the posted time (e.g. detail pane skipped); keep the one we had.
    prev_job = (previous or {}).get("job") or {}
    prev_posted = prev_job.get("posted_date")
    if prev_posted and not (matched.get("job") or {}).get("posted_date"):
        matched = {**matched, "job": {**matched["job"], "posted_date": prev_posted}}
    # Same for the employment type (read from the detail pane, skipped for saved jobs),
    # and keep every search URL that has ever listed the job.
    if prev_job.get("employment_type") and not matched["job"].get("employment_type"):
        restored = {"employment_type": prev_job["employment_type"]}
        # The previous classification saw the employment type; this one didn't.
        if prev_job.get("worldwide") and prev_job.get("raw_text_hash") == matched["job"].get("raw_text_hash"):
            restored["worldwide"] = prev_job["worldwide"]
        matched = {**matched, "job": {**matched["job"], **restored}}
    if prev_job.get("search_urls"):
        urls = list(matched["job"].get("search_urls") or [])
        urls += [u for u in prev_job["search_urls"] if u not in urls]
        matched = {**matched, "job": {**matched["job"], "search_urls": urls}}
    doc = {
        **to_bson_safe(matched),
        "_id": key,
        "saved_key": key,
        **per_user_state(previous or {}, default_user),
        "hr_contact": (previous or {}).get("hr_contact"),
        "hr_draft": (previous or {}).get("hr_draft"),
        "first_seen_at": (previous or {}).get("first_seen_at", seen_at),
        "last_seen_at": seen_at,
        "run_ids": run_ids[-_MAX_RUN_IDS:],
    }
    doc["age_ref"] = job_age_reference(doc)
    return doc


def upsert_jobs(jobs: list[dict[str, Any]], *, run_id: str, seen_at: str) -> int:
    """Merge matched jobs into the store; returns how many were new."""
    by_key: dict[str, dict[str, Any]] = {}
    for matched in jobs:
        if not isinstance(matched, dict) or matched.get("rejected"):
            continue
        key = saved_job_key(matched)
        if key:
            by_key[key] = matched  # a later duplicate in the same run wins
    if not by_key:
        return 0

    coll = _saved_jobs()
    previous = {doc["_id"]: doc for doc in coll.find({"_id": {"$in": list(by_key)}})}
    default_user = load_users()[0].id
    ops = [
        ReplaceOne(
            {"_id": key},
            _merged_doc(matched, previous.get(key), key=key, run_id=run_id, seen_at=seen_at, default_user=default_user),
            upsert=True,
        )
        for key, matched in by_key.items()
    ]
    coll.bulk_write(ops, ordered=False)
    return sum(1 for key in by_key if key not in previous)


def save_jobs_from_run(result: dict[str, Any]) -> int:
    """Upsert every non-rejected job of a finished run; returns how many were new."""
    jobs = result.get("jobs") or []
    if not jobs:
        return 0
    with _lock:
        added = upsert_jobs(jobs, run_id=result.get("run_id", ""), seen_at=_now())
        _purge_expired()
    logger.info("Saved jobs store: %s new / %s total from run %s", added, len(jobs), result.get("run_id"))
    return added


def list_saved_jobs(*, include_not_eligible: bool = True) -> list[dict[str, Any]]:
    """All saved job documents (expired ones purged first), most recently seen first.
    Raw documents; ``list_saved_job_views`` gives what a user sees.

    ``include_not_eligible=False`` leaves out jobs classified country-restricted
    (not doable from India); saved before that check rejected them, they stay
    in the store until purged so the search can still reuse their analysis.
    """
    with _lock:
        _purge_expired()
    query: dict[str, Any] = (
        {}
        if include_not_eligible
        else {
            "$or": [
                {"job.worldwide.category": {"$ne": "country_restricted"}},
                {"job.visa_remote.visa_status": "POSITIVE_EVIDENCE"},
            ]
        }
    )
    return list(_saved_jobs().find(query, _HIDDEN_FIELDS).sort("last_seen_at", DESCENDING))


def list_saved_job_views(*, user_id: str | None = None, include_not_eligible: bool = True) -> list[dict[str, Any]]:
    """``user_view`` of every saved job: one user's suitable jobs, or every job (``None``)."""
    users = load_users()
    views = (user_view(doc, user_id, users) for doc in list_saved_jobs(include_not_eligible=include_not_eligible))
    return [v for v in views if v is not None]


def saved_job_keys() -> set[str]:
    """Keys of every saved job — a cheap existence check (no purge, ids only)."""
    return {doc["_id"] for doc in _saved_jobs().find({}, {"_id": 1})}


def unmailed_job_keys(keys: list[str], user_id: str) -> set[str]:
    """The saved ``keys`` not yet emailed in ``user_id``'s section (see ``notifications.job_alerts``)."""
    if not keys:
        return set()
    default_user = load_users()[0].id
    docs = _saved_jobs().find({"_id": {"$in": keys}}, {"_id": 1, "mailed_for": 1, "mailed_at": 1})
    return {doc["_id"] for doc in docs if user_id not in per_user_state(doc, default_user)["mailed_for"]}


def mark_jobs_mailed(keys: list[str], user_id: str) -> None:
    if not keys:
        return
    coll = _saved_jobs()
    default_user = load_users()[0].id
    # Old documents first get their mailed_at carried over to the first user.
    for doc in coll.find({"_id": {"$in": keys}, "mailed_for": {"$exists": False}}, {"mailed_at": 1}):
        coll.update_one({"_id": doc["_id"]}, {"$set": {"mailed_for": per_user_state(doc, default_user)["mailed_for"]}})
    coll.update_many({"_id": {"$in": keys}}, {"$addToSet": {"mailed_for": user_id}, "$set": {"mailed_at": _now()}})


def stored_hr_contacts(keys: list[str]) -> dict[str, dict[str, Any]]:
    """The HR email extraction already recorded for each of ``keys`` (so a retried alert doesn't redo it)."""
    if not keys:
        return {}
    cursor = _saved_jobs().find({"_id": {"$in": keys}, "hr_contact": {"$ne": None}}, {"_id": 1, "hr_contact": 1})
    return {doc["_id"]: doc["hr_contact"] for doc in cursor}


def record_hr_contact(key: str, contact: dict[str, Any]) -> None:
    _saved_jobs().update_one({"_id": key}, {"$set": {"hr_contact": contact}})


def record_hr_draft(key: str, outcome: dict[str, Any]) -> None:
    _saved_jobs().update_one({"_id": key}, {"$set": {"hr_draft": {**outcome, "at": _now()}}})


def get_saved_job(key: str) -> dict[str, Any] | None:
    return _saved_jobs().find_one({"_id": key}, _HIDDEN_FIELDS)


def update_saved_job_status(key: str, status: str, user_id: str | None = None) -> dict[str, Any] | None:
    """Set ``user_id``'s status (default: the first user); returns their view of the job,
    or None when the job isn't saved."""
    if status not in SAVED_JOB_STATUSES:
        raise ValueError(f"status must be one of {SAVED_JOB_STATUSES}")
    users = load_users()
    user_id = user_id or users[0].id
    if user_id not in {u.id for u in users}:
        raise ValueError(f"unknown user {user_id!r}")
    coll = _saved_jobs()
    doc = coll.find_one({"_id": key})
    if doc is None:
        return None
    state = per_user_state(doc, users[0].id)
    state["status_by_user"][user_id] = status
    if status == "applied":
        # Stamp applied_at only the first time.
        state["applied_at_by_user"].setdefault(user_id, _now())
    else:
        state["applied_at_by_user"].pop(user_id, None)
    coll.update_one(
        {"_id": key},
        {"$set": {"status_by_user": state["status_by_user"], "applied_at_by_user": state["applied_at_by_user"],
                  "mailed_for": state["mailed_for"]},
         "$unset": {"status": "", "applied_at": ""}},
    )
    doc.update(state)
    doc.pop("status", None)
    doc.pop("applied_at", None)
    # The user's view even if the job wasn't matched as suitable for them (they chose it).
    view = user_view(doc, user_id, users) or {**user_view(doc, None, users), "status": status,
                                              "applied_at": state["applied_at_by_user"].get(user_id),
                                              "view_user": user_id}
    # Mirror into the applied-jobs collection, which outlives the saved-jobs purge.
    if status == "applied":
        record_applied_job(view, user_id)
    else:
        forget_applied_job(key, user_id)
    return view


def delete_saved_job(key: str) -> bool:
    return _saved_jobs().delete_one({"_id": key}).deleted_count == 1


def clear_saved_jobs() -> int:
    """Remove every saved job; returns how many were removed."""
    count = _saved_jobs().delete_many({}).deleted_count
    logger.info("Saved jobs store cleared (%s jobs removed)", count)
    return count

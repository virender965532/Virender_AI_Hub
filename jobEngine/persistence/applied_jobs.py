"""Permanent record of every job a user applied to (MongoDB ``applied_jobs``).

Saved jobs are purged after ``SAVED_JOBS_MAX_AGE_HOURS``; applied jobs must not
be. When a user sets a saved job's status to ``applied`` (see
``saved_jobs.update_saved_job_status``) a snapshot of that user's view of it —
their score, analysis, full description, ``applied_at`` — is copied here. Each
user's application is its own document: ``_id`` = ``applied_key`` =
``<user_id>|<saved_key>``, with ``user_id`` and ``saved_key`` fields. Moving the
status away from ``applied`` removes that user's snapshot. Removing a job from
this collection never touches the saved-jobs store.

The user can mark an applied job rejected (``outcome``/``rejected_at``) and keep
an LLM rejection analysis on it (``rejection_analysis``, see
``jobEngine/matching/rejection_analyzer.py``, run against that user's resume).
Both survive a fresh snapshot.

Documents stored before users existed (``_id`` = ``saved_key``, no ``user_id``) are
moved to the first user the first time the collection is used in a process. The
first time the collection is created it is backfilled with saved jobs already
marked applied.
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timezone
from typing import Any

from pymongo import DESCENDING, ReturnDocument

from ..config.users import load_users
from .mongo import APPLIED_JOBS_COLLECTION, SAVED_JOBS_COLLECTION, get_collection, get_db

logger = logging.getLogger(__name__)

_HIDDEN_FIELDS = {"_id": 0}
# Set on the applied job itself, never by a snapshot of the saved job.
_OWN_FIELDS = ("outcome", "rejected_at", "rejection_analysis")
_SEPARATOR = "|"

_migrate_lock = threading.Lock()
_migrated = False


def applied_key(user_id: str, saved_key: str) -> str:
    return f"{user_id}{_SEPARATOR}{saved_key}"


def _applied_jobs():
    is_new = APPLIED_JOBS_COLLECTION not in get_db().list_collection_names()
    coll = get_collection(APPLIED_JOBS_COLLECTION)
    if is_new:
        _backfill_from_saved_jobs(coll)
    _migrate_legacy(coll)
    return coll


def _migrate_legacy(coll) -> int:
    """Give documents stored before users existed to the first user (re-keyed)."""
    global _migrated
    if _migrated:
        return 0
    with _migrate_lock:
        if _migrated:
            return 0
        default_user = load_users()[0].id
        moved = 0
        for doc in coll.find({"user_id": {"$exists": False}}):
            old_id = doc.pop("_id")
            saved_key = doc.get("saved_key") or old_id
            new_id = applied_key(default_user, saved_key)
            doc.update({"_id": new_id, "applied_key": new_id, "user_id": default_user, "saved_key": saved_key})
            coll.replace_one({"_id": new_id}, doc, upsert=True)
            coll.delete_one({"_id": old_id})
            moved += 1
        if moved:
            logger.info("Applied jobs store: moved %s jobs saved before users existed to %r", moved, default_user)
        _migrated = True
        return moved


def _snapshot(view: dict[str, Any], user_id: str) -> dict[str, Any]:
    doc = {k: v for k, v in view.items() if k not in ("_id", "age_ref")}
    key = applied_key(user_id, view["saved_key"])
    doc.update({"_id": key, "applied_key": key, "user_id": user_id, "status": "applied"})
    return doc


def record_applied_job(view: dict[str, Any], user_id: str) -> None:
    """Store (or refresh) the snapshot of ``user_id``'s view of a saved job they applied to."""
    if not view or not view.get("saved_key"):
        return
    coll = _applied_jobs()
    doc = _snapshot(view, user_id)
    previous = coll.find_one({"_id": doc["_id"]}, {f: 1 for f in _OWN_FIELDS}) or {}
    doc.update({f: previous[f] for f in _OWN_FIELDS if f in previous})
    coll.replace_one({"_id": doc["_id"]}, doc, upsert=True)


def forget_applied_job(saved_key: str, user_id: str) -> bool:
    return _applied_jobs().delete_one({"_id": applied_key(user_id, saved_key)}).deleted_count == 1


def _backfill_from_saved_jobs(coll) -> int:
    """Copy saved jobs marked applied before this collection existed; returns how many."""
    default_user = load_users()[0].id
    added = 0
    for saved in get_collection(SAVED_JOBS_COLLECTION).find(
        {"$or": [{"status": "applied"}, {"applied_at_by_user": {"$exists": True, "$ne": {}}}]}
    ):
        by_user = dict(saved.get("applied_at_by_user") or {})
        if not by_user and saved.get("status") == "applied":
            by_user[default_user] = saved.get("applied_at")
        for user_id, applied_at in by_user.items():
            view = {**saved, "applied_at": applied_at}
            coll.replace_one({"_id": applied_key(user_id, saved["_id"])}, _snapshot(view, user_id), upsert=True)
            added += 1
    if added:
        logger.info("Applied jobs store: backfilled %s jobs from saved jobs", added)
    return added


def _with_user(doc: dict[str, Any], users: dict[str, Any]) -> dict[str, Any]:
    user = users.get(doc.get("user_id"))
    if user is not None:
        doc["user_label"] = user.label
        doc["user_name"] = user.name
    return doc


def list_applied_jobs(user_id: str | None = None) -> list[dict[str, Any]]:
    """Applied jobs of one user (every user's for None), most recently applied first."""
    query = {"user_id": user_id} if user_id else {}
    users = {u.id: u for u in load_users()}
    return [_with_user(d, users) for d in _applied_jobs().find(query, _HIDDEN_FIELDS).sort("applied_at", DESCENDING)]


def get_applied_job(key: str) -> dict[str, Any] | None:
    """By ``applied_key``."""
    return _applied_jobs().find_one({"_id": key}, _HIDDEN_FIELDS)


def delete_applied_job(key: str) -> bool:
    return _applied_jobs().delete_one({"_id": key}).deleted_count == 1


def clear_applied_jobs(user_id: str | None = None) -> int:
    """Remove one user's applied jobs (everyone's for None); returns how many were removed."""
    count = _applied_jobs().delete_many({"user_id": user_id} if user_id else {}).deleted_count
    logger.info("Applied jobs store cleared (%s jobs removed, user=%s)", count, user_id or "all")
    return count


def set_rejected(key: str, rejected: bool) -> dict[str, Any] | None:
    """Mark (or unmark) an applied job as rejected; a stored analysis is kept either way."""
    if rejected:
        update = {"$set": {"outcome": "rejected", "rejected_at": datetime.now(timezone.utc).isoformat()}}
    else:
        update = {"$unset": {"outcome": "", "rejected_at": ""}}
    return _applied_jobs().find_one_and_update(
        {"_id": key}, update, projection=_HIDDEN_FIELDS, return_document=ReturnDocument.AFTER
    )


def save_rejection_analysis(key: str, analysis: dict[str, Any]) -> dict[str, Any] | None:
    return _applied_jobs().find_one_and_update(
        {"_id": key},
        {"$set": {"rejection_analysis": analysis}},
        projection=_HIDDEN_FIELDS,
        return_document=ReturnDocument.AFTER,
    )

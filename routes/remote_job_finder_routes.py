"""Flask blueprint for the Global Remote Job Finder module.

New module, registered in ``app.py`` alongside ``main_bp`` — no existing
blueprint or route is touched. The UI here is a thin client of the existing,
unmodified ``job_engine_bp`` JSON API (``/api/jobs/search`` and
``/api/jobs/search/<run_id>``); it does not duplicate scraping or matching
logic, it only presents it differently (full job detail per match instead of
a compact card).
"""

from __future__ import annotations

import logging

from flask import Blueprint, Response, jsonify, render_template, request
from pymongo.errors import PyMongoError

from jobEngine.config.settings import get_settings
from jobEngine.config.sources import DEFAULT_UNCHECKED_SOURCES, load_job_sources
from jobEngine.graph.builder import draw_graph_png
from jobEngine.services.job_engine_service import _resolve_sources
from jobEngine.config.users import load_users
from jobEngine.services.profile_loader import load_user_profile
from jobEngine.sources.search_keywords import url_keywords
from jobEngine.matching.rejection_analyzer import RejectionAnalysisError, RejectionAnalyzer
from jobEngine.persistence.applied_jobs import (
    clear_applied_jobs,
    delete_applied_job,
    get_applied_job,
    list_applied_jobs,
    save_rejection_analysis,
    set_rejected,
)
from jobEngine.persistence.mongo import MongoNotConfigured
from jobEngine.notifications.hr_drafts import create_hr_draft, extract_hr_email
from jobEngine.persistence.saved_jobs import (
    SAVED_JOB_STATUSES,
    clear_saved_jobs,
    delete_saved_job,
    get_saved_job,
    list_saved_job_views,
    record_hr_contact,
    record_hr_draft,
    update_saved_job_status,
)

logger = logging.getLogger(__name__)

remote_job_finder_bp = Blueprint("remote_job_finder", __name__)


@remote_job_finder_bp.errorhandler(PyMongoError)
@remote_job_finder_bp.errorhandler(MongoNotConfigured)
def _database_unavailable(exc: Exception):
    logger.error("MongoDB unavailable: %s", exc)
    return jsonify({"ok": False, "error": "database unavailable"}), 503

# Pre-filled (editable) form values on the Remote Job Finder page. Whatever the
# user leaves or types in the fields is exactly what gets sent to /api/jobs/search.
# The Keywords default is read from the sources' search URLs (``keywords=``).
DEFAULT_SEARCH_FORM = {
    "min_score": 50,
    "max_results": 10,
}


@remote_job_finder_bp.route("/remote-job-finder")
def remote_job_finder_ui():
    """Global Remote Job Finder UI. JSON API lives on job_engine_bp (/api/jobs/*)."""
    try:
        sources = [
            {
                "id": s.id,
                "name": s.name,
                "enabled": s.enabled,
                "requires_auth": s.requires_auth,
                "checked": s.enabled and s.id not in DEFAULT_UNCHECKED_SOURCES,
            }
            for s in load_job_sources()
        ]
    except Exception:
        logger.exception("Failed to load job_sources.yaml for remote-job-finder UI")
        sources = []
    return render_template(
        "remote_job_finder.html",
        sources=sources,
        defaults={**DEFAULT_SEARCH_FORM, "keywords": _default_keywords()},
        worldwide_enabled=get_settings().worldwide_remote_enabled,
    )


def _default_keywords() -> str:
    """The ``keywords=`` value of the first enabled source search URL that has one."""
    try:
        for source in load_job_sources():
            if not source.enabled:
                continue
            for url in source.search_urls:
                keywords = url_keywords(url)
                if keywords:
                    return keywords
    except Exception:
        logger.exception("Failed to read default keywords from job_sources.yaml")
    return ""


@remote_job_finder_bp.route("/api/remote-job-finder/graph.png")
def api_graph_png():
    """PNG of the LangGraph workflow a search with these ``?sources=a,b`` would run."""
    requested = [s.strip() for s in request.args.get("sources", "").split(",") if s.strip()]
    try:
        png = draw_graph_png(_resolve_sources({"sources": requested}))
    except Exception as exc:
        logger.exception("Failed to render the job discovery graph")
        return jsonify({"ok": False, "error": f"could not render graph: {exc}"}), 502
    return Response(png, mimetype="image/png")


class UnknownUser(ValueError):
    pass


@remote_job_finder_bp.errorhandler(UnknownUser)
def _unknown_user(exc: UnknownUser):
    return jsonify({"ok": False, "error": str(exc)}), 400


def _users_for_ui() -> list[dict]:
    """The users (config/job_sources.yaml) for the user selector, in config order."""
    try:
        return [{"id": u.id, "label": u.label, "name": u.name} for u in load_users()]
    except Exception:
        logger.exception("Failed to load users from job_sources.yaml")
        return []


def _requested_user(value: str | None) -> str | None:
    """A known user id, or None for "all" / not given."""
    value = (value or "").strip().lower()
    if not value or value == "all":
        return None
    if value not in {u.id for u in load_users()}:
        raise UnknownUser(f"unknown user {value!r}")
    return value


@remote_job_finder_bp.route("/saved-jobs")
def saved_jobs_ui():
    """Every job recommended by past searches, with its full match analysis."""
    return render_template(
        "saved_jobs.html",
        statuses=list(SAVED_JOB_STATUSES),
        users=_users_for_ui(),
        worldwide_enabled=get_settings().worldwide_remote_enabled,
    )


@remote_job_finder_bp.route("/api/saved-jobs", methods=["GET"])
def api_list_saved_jobs():
    """``?user=<id>``: that user's suitable jobs with their score and status; ``all``
    (default): every job, with each user's result in ``user_scores``."""
    user_id = _requested_user(request.args.get("user"))
    # With JOB_REJECT_COUNTRY_RESTRICTED, jobs not doable from India (and not offering visa
    # sponsorship) are never shown; by default they are kept and filtered in the UI.
    settings = get_settings()
    jobs = list_saved_job_views(
        user_id=user_id,
        include_not_eligible=not (settings.worldwide_remote_enabled and settings.reject_country_restricted),
    )
    return jsonify({"ok": True, "user": user_id or "all", "count": len(jobs), "jobs": jobs}), 200


@remote_job_finder_bp.route("/api/saved-jobs", methods=["DELETE"])
def api_clear_saved_jobs():
    return jsonify({"ok": True, "removed": clear_saved_jobs()}), 200


@remote_job_finder_bp.route("/api/saved-jobs/<path:key>/status", methods=["POST"])
def api_update_saved_job_status(key: str):
    """Body ``{"status": ..., "user": <id>}``; without ``user``, the first user's status."""
    body = request.get_json(silent=True) or {}
    status = (body.get("status") or "").strip()
    user_id = _requested_user(body.get("user"))
    try:
        job = update_saved_job_status(key, status, user_id)
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    if job is None:
        return jsonify({"ok": False, "error": "saved job not found"}), 404
    return jsonify(
        {
            "ok": True,
            "saved_key": key,
            "user": job.get("view_user"),
            "status": job["status"],
            "applied_at": job.get("applied_at"),
            "status_by_user": job.get("status_by_user") or {},
            "applied_at_by_user": job.get("applied_at_by_user") or {},
        }
    ), 200


@remote_job_finder_bp.route("/api/saved-jobs/<path:key>", methods=["DELETE"])
def api_delete_saved_job(key: str):
    if not delete_saved_job(key):
        return jsonify({"ok": False, "error": "saved job not found"}), 404
    return jsonify({"ok": True, "saved_key": key}), 200


def _hr_contact(key: str, saved: dict) -> dict:
    """The saved job's ``HREmail``, extracted (and stored) now if the alert didn't."""
    contact = saved.get("hr_contact")
    if not contact:
        contact = extract_hr_email(saved.get("job") or {}).model_dump()
        record_hr_contact(key, contact)
    return contact


@remote_job_finder_bp.route("/hr-draft/<path:key>")
def hr_draft_ui(key: str):
    """Opened from the "Create draft email" link of the job alert email; drafts on load."""
    saved = get_saved_job(key)
    if saved is None:
        return render_template("hr_draft.html", key=key, job=None, contact=None, draft=None), 404
    return render_template(
        "hr_draft.html", key=key, job=saved.get("job") or {}, contact=_hr_contact(key, saved), draft=saved.get("hr_draft")
    )


@remote_job_finder_bp.route("/api/saved-jobs/<path:key>/hr-draft", methods=["POST"])
def api_create_hr_draft(key: str):
    """Run the Autonomous Application Agent on the saved job's description + the profile
    and save the email as a draft to the HR address. An already-saved draft is returned
    as is unless ``{"force": true}``."""
    saved = get_saved_job(key)
    if saved is None:
        return jsonify({"ok": False, "error": "saved job not found"}), 404
    previous = saved.get("hr_draft") or {}
    if previous.get("saved") and not (request.get_json(silent=True) or {}).get("force"):
        return jsonify({"ok": True, "existing": True, "draft": previous}), 200
    contact = _hr_contact(key, saved)
    if not contact.get("email_id"):
        return jsonify({"ok": False, "error": "no HR email in the job description", "contact": contact}), 400
    outcome = create_hr_draft(saved.get("job") or {}, contact["email_id"])
    logger.info("HR draft for %s (%s): %s", key, contact["email_id"], "saved" if outcome["saved"] else outcome["error"])
    record_hr_draft(key, outcome)
    return jsonify({"ok": True, "existing": False, "draft": outcome}), 200


@remote_job_finder_bp.route("/applied-jobs")
def applied_jobs_ui():
    """Every job marked applied, kept after the saved-jobs purge, with its full detail."""
    return render_template(
        "applied_jobs.html",
        users=_users_for_ui(),
        worldwide_enabled=get_settings().worldwide_remote_enabled,
    )


@remote_job_finder_bp.route("/api/applied-jobs", methods=["GET"])
def api_list_applied_jobs():
    """``?user=<id>``: that user's applications; ``all`` (default): everyone's.
    Each job's ``applied_key`` is the ``<key>`` of the endpoints below."""
    user_id = _requested_user(request.args.get("user"))
    jobs = list_applied_jobs(user_id)
    return jsonify({"ok": True, "user": user_id or "all", "count": len(jobs), "jobs": jobs}), 200


@remote_job_finder_bp.route("/api/applied-jobs", methods=["DELETE"])
def api_clear_applied_jobs():
    """``?user=<id>`` removes only that user's applied jobs."""
    return jsonify({"ok": True, "removed": clear_applied_jobs(_requested_user(request.args.get("user")))}), 200


@remote_job_finder_bp.route("/api/applied-jobs/<path:key>", methods=["DELETE"])
def api_delete_applied_job(key: str):
    if not delete_applied_job(key):
        return jsonify({"ok": False, "error": "applied job not found"}), 404
    return jsonify({"ok": True, "saved_key": key}), 200


_rejection_analyzer: RejectionAnalyzer | None = None


def _evaluate_rejection(key: str):
    """Run the LLM rejection analysis and store it; returns (job, error message or None)."""
    global _rejection_analyzer
    job = get_applied_job(key)
    if job is None:
        return None, "applied job not found"
    if _rejection_analyzer is None:
        _rejection_analyzer = RejectionAnalyzer()
    try:
        # Judged against the resume of the user who applied.
        analysis = _rejection_analyzer.analyze(job, load_user_profile(job.get("user_id")))
    except RejectionAnalysisError as exc:
        return job, str(exc)
    return save_rejection_analysis(key, analysis), None


@remote_job_finder_bp.route("/api/applied-jobs/<path:key>/rejected", methods=["POST"])
def api_set_applied_job_rejected(key: str):
    """Mark/unmark rejected. Marking a job with no stored analysis also runs the analysis."""
    rejected = bool((request.get_json(silent=True) or {}).get("rejected", True))
    job = set_rejected(key, rejected)
    if job is None:
        return jsonify({"ok": False, "error": "applied job not found"}), 404
    error = None
    if rejected and not job.get("rejection_analysis"):
        job, error = _evaluate_rejection(key)
    # The rejection itself is saved even when the analysis fails.
    return jsonify({"ok": True, "job": job, "analysis_error": error}), 200


@remote_job_finder_bp.route("/api/applied-jobs/<path:key>/evaluate", methods=["POST"])
def api_reevaluate_applied_job(key: str):
    """Re-run the rejection analysis (the only other path that calls the LLM)."""
    job, error = _evaluate_rejection(key)
    if job is None:
        return jsonify({"ok": False, "error": error}), 404
    if error:
        return jsonify({"ok": False, "error": error, "job": job}), 502
    return jsonify({"ok": True, "job": job}), 200

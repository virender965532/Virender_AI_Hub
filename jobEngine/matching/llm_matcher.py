"""LLM-based grounded matching (sections 16/20/21/22).

Uses ``with_structured_output`` on the configured provider's chat model
(``llm_provider.get_chat_model``: OpenAI or Ollama) so the model's response is always
parsed into ``MultiJobMatchAnalysis`` or rejected — there is no free-form output
path. On a malformed/invalid response the call is retried once with an
explicit repair instruction; if it still fails, the caller treats this job
as "LLM analysis unavailable" (rule + embedding scores still apply) rather
than crashing the run (section 13: parse -> validate -> repair -> reject).

One call judges the job for every candidate passed in (``matching/multi_user.py``):
the job text is sent once, and the system prompt + candidate profiles come first so
OpenAI's automatic prompt caching bills that shared prefix at the cached rate.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from llm_provider import get_chat_model, llm_configured, resolve_model

from ..config.settings import EngineSettings, get_settings
from ..guardrails.prompt_injection import detect_suspicious_patterns, wrap_untrusted_content
from ..models.job import Job, MultiJobMatchAnalysis
from ..models.profile import CandidateProfile
from .fit_score import fingerprint

logger = logging.getLogger(__name__)

_PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"
_SEED = 7


class LLMCallMetrics:
    def __init__(self) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.retries = 0
        self.calls = 0
        self.estimated_cost_usd = 0.0

    def merge(self, other: "LLMCallMetrics") -> None:
        """Add another call's counters (concurrent calls each get their own instance)."""
        for name in ("prompt_tokens", "completion_tokens", "total_tokens", "retries", "calls", "estimated_cost_usd"):
            setattr(self, name, getattr(self, name) + getattr(other, name))


def _load_prompt(name: str) -> str:
    return (_PROMPTS_DIR / name).read_text(encoding="utf-8")


def _extract_usage(raw_message) -> tuple[int, int, int]:
    usage = getattr(raw_message, "usage_metadata", None)
    if usage:
        return (
            int(usage.get("input_tokens", 0) or 0),
            int(usage.get("output_tokens", 0) or 0),
            int(usage.get("total_tokens", 0) or 0),
        )
    meta = getattr(raw_message, "response_metadata", {}) or {}
    token_usage = meta.get("token_usage") or {}
    return (
        int(token_usage.get("prompt_tokens", 0) or 0),
        int(token_usage.get("completion_tokens", 0) or 0),
        int(token_usage.get("total_tokens", 0) or 0),
    )


class LLMMatcher:
    def __init__(self, settings: EngineSettings | None = None) -> None:
        self.settings = settings or get_settings()
        self._structured_llm = None
        self._system_template = _load_prompt("job_matching_system.txt")
        self._user_template = _load_prompt("job_matching_user.txt")
        # Changes with the prompts, the model or the output schema; a cached
        # analysis is only reused under the same version.
        self.version = fingerprint(
            self._system_template,
            self._user_template,
            resolve_model(self.settings.openai_model),
            self.settings.prompt_version,
            json.dumps(MultiJobMatchAnalysis.model_json_schema(), sort_keys=True),
        )

    def available(self) -> bool:
        return self.settings.llm_enabled and llm_configured(self.settings.openai_api_key)

    def _get_structured_llm(self):
        if self._structured_llm is None:
            # Temperature 0 and a fixed seed keep repeat analyses of a job as close
            # as the API allows; the analysis cache makes them identical.
            base = get_chat_model(
                self.settings.openai_model,
                openai_api_key=self.settings.openai_api_key,
                timeout=self.settings.openai_timeout,
                temperature=0,
                seed=_SEED,
            )
            self._structured_llm = base.with_structured_output(MultiJobMatchAnalysis, include_raw=True)
        return self._structured_llm

    @staticmethod
    def _profiles_block(candidates: list[tuple[str, CandidateProfile]]) -> str:
        return "\n\n".join(
            f"### CANDIDATE id={candidate_id}\n{profile.to_llm_context()}" for candidate_id, profile in candidates
        )

    def _build_messages(
        self, *, candidates: list[tuple[str, CandidateProfile]], job: Job, repair_hint: str = ""
    ) -> list[dict[str, str]]:
        system = self._system_template.format(prompt_version=self.settings.prompt_version)

        job_text = "\n".join(
            [
                job.description,
                "Requirements: " + "; ".join(job.requirements),
                "Responsibilities: " + "; ".join(job.responsibilities),
                "Skills listed: " + ", ".join(job.skills),
                f"Experience required: {job.experience_required or 'not specified'}",
            ]
        )
        user = self._user_template.format(
            candidate_ids=", ".join(candidate_id for candidate_id, _ in candidates),
            candidate_profiles=self._profiles_block(candidates),
            job_title=job.title,
            job_company=job.company,
            job_location=job.location or "not specified",
            wrapped_job_content=wrap_untrusted_content(job_text),
        )
        # At the end, not in the system prompt: a retry then keeps the cached
        # system prompt + profile prefix (OpenAI prompt caching).
        if repair_hint:
            user = f"{user}\n\nIMPORTANT: {repair_hint}"
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    def analyze(
        self, *, candidates: list[tuple[str, CandidateProfile]], job: Job, metrics: LLMCallMetrics
    ) -> MultiJobMatchAnalysis | None:
        """``candidates``: (id, profile) pairs, all judged in this one call."""
        if not self.available() or not candidates:
            return None
        ids = {candidate_id for candidate_id, _ in candidates}

        suspicious = detect_suspicious_patterns(job.description)
        if suspicious:
            logger.info(
                "job=%s: prompt-injection-like pattern(s) detected in job description "
                "(treated as inert data): %s",
                job.job_id if hasattr(job, "job_id") else job.title,
                suspicious,
            )

        repair_hint = ""
        for attempt in range(1 + self.settings.openai_max_retries):
            messages = self._build_messages(candidates=candidates, job=job, repair_hint=repair_hint)
            metrics.calls += 1
            t0 = time.perf_counter()
            try:
                result = self._get_structured_llm().invoke(messages)
            except Exception:  # noqa: BLE001
                logger.exception("LLM matching call failed (attempt %s)", attempt + 1)
                metrics.retries += 1
                repair_hint = "Your previous response could not be processed. Return only the requested structured fields."
                continue
            finally:
                elapsed_ms = (time.perf_counter() - t0) * 1000
                logger.debug("LLM matching call took %.1fms (attempt %s)", elapsed_ms, attempt + 1)

            raw_message = result.get("raw") if isinstance(result, dict) else None
            parsed = result.get("parsed") if isinstance(result, dict) else None
            parsing_error = result.get("parsing_error") if isinstance(result, dict) else None

            if raw_message is not None:
                prompt_tokens, completion_tokens, total_tokens = _extract_usage(raw_message)
                metrics.prompt_tokens += prompt_tokens
                metrics.completion_tokens += completion_tokens
                metrics.total_tokens += total_tokens
                metrics.estimated_cost_usd += (
                    prompt_tokens / 1000.0 * self.settings.llm_price_per_1k_prompt_usd
                    + completion_tokens / 1000.0 * self.settings.llm_price_per_1k_completion_usd
                )

            if parsed is not None and parsing_error is None:
                # Not retried (a retry costs a whole call): a candidate the model skipped just
                # gets no strengths/explanation, and a skipped verdict counts as "missing".
                missing = ids - {c.candidate for c in parsed.candidates}
                if missing:
                    logger.warning("LLM matching for %r skipped candidate(s) %s", job.title, sorted(missing))
                return parsed

            metrics.retries += 1
            repair_hint = (
                "Your previous response did not match the required structured schema "
                f"(error: {parsing_error}). Return ONLY the structured fields, correctly typed."
            )
            logger.warning("LLM matching output failed validation (attempt %s): %s", attempt + 1, parsing_error)

        logger.error("LLM matching gave up after %s attempts for job %r", 1 + self.settings.openai_max_retries, job.title)
        return None

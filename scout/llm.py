"""
LLM provider layer.

The rest of the pipeline talks to `LLMProvider` only. Swapping Nemotron for
any other OpenAI-compatible model is an .env change, not a code change.

Handles the two failure modes that actually bite on a free tier:
  1. 429 rate limits           -> exponential backoff with jitter, honours Retry-After
  2. dirty JSON from the model -> fence/reasoning stripping, balanced extraction,
                                  then one stricter-instruction retry
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
import re
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)

from scout.config import LLMConfig, Settings

log = logging.getLogger(__name__)

# Transient conditions worth retrying.
RETRYABLE = (RateLimitError, InternalServerError, APIConnectionError, APITimeoutError)


class LLMError(RuntimeError):
    """Base for LLM layer failures."""


class LLMJSONError(LLMError):
    """Model would not produce parseable JSON after the stricter retry."""

    def __init__(self, message: str, raw: str) -> None:
        super().__init__(message)
        self.raw = raw


# --------------------------- JSON salvage -----------------------------------

_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)\s*```", re.DOTALL)
# Nemotron 3 and other reasoning models narrate before answering.
_THINK_RE = re.compile(r"<(think|thinking|reasoning)>.*?</\1>", re.DOTALL | re.IGNORECASE)
_LEADING_PROSE_RE = re.compile(r"^[^{\[]*", re.DOTALL)


def _extract_balanced(text: str) -> str | None:
    """
    Pull the first balanced JSON object/array out of `text`, ignoring braces
    inside string literals. Handles the common failure where the model appends
    commentary after otherwise-valid JSON.
    """
    start = None
    for i, ch in enumerate(text):
        if ch in "{[":
            start = i
            break
    if start is None:
        return None

    opener = text[start]
    closer = "}" if opener == "{" else "]"
    depth = 0
    in_string = False
    escaped = False

    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    return None


def salvage_json(raw: str, *, strip_reasoning: bool = True) -> Any:
    """
    Best-effort parse of model output into Python data.

    Tries, in order: raw parse -> reasoning-trace strip -> code-fence contents
    -> leading-prose trim -> balanced-region extraction, with a trailing-comma
    repair attempted on each. Raises `LLMJSONError` if everything fails.
    """
    if raw is None or not raw.strip():
        raise LLMJSONError("Model returned empty output", raw or "")

    candidates: list[str] = []
    text = raw.strip()
    candidates.append(text)

    if strip_reasoning:
        stripped = _THINK_RE.sub("", text).strip()
        if stripped and stripped != text:
            candidates.append(stripped)
            text = stripped

    # A fenced block is the single most common wrapper.
    for m in _FENCE_RE.finditer(text):
        inner = m.group(1).strip()
        if inner:
            candidates.append(inner)

    trimmed = _LEADING_PROSE_RE.sub("", text, count=1).strip()
    if trimmed:
        candidates.append(trimmed)

    balanced = _extract_balanced(text)
    if balanced:
        candidates.append(balanced)

    for cand in candidates:
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            pass
        # Trailing commas are the most common syntactic slip.
        repaired = re.sub(r",(\s*[}\]])", r"\1", cand)
        if repaired != cand:
            try:
                return json.loads(repaired)
            except json.JSONDecodeError:
                pass

    preview = raw[:400].replace("\n", " ")
    raise LLMJSONError(f"Could not parse JSON from model output: {preview}", raw)


# --------------------------- disk cache -------------------------------------


class ResponseCache:
    """Content-addressed disk cache so repeated dev runs cost nothing."""

    def __init__(self, directory: Path, *, enabled: bool = True) -> None:
        self.dir = directory / "llm"
        self.enabled = enabled
        if self.enabled:
            self.dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(**parts: Any) -> str:
        blob = json.dumps(parts, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]

    def get(self, key: str) -> str | None:
        if not self.enabled:
            return None
        p = self.dir / f"{key}.json"
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))["content"]
        except (OSError, ValueError, KeyError):
            return None

    def put(self, key: str, content: str) -> None:
        if not self.enabled:
            return
        try:
            (self.dir / f"{key}.json").write_text(
                json.dumps({"content": content, "cached_at": time.time()}),
                encoding="utf-8",
            )
        except OSError as e:
            log.warning("cache write failed: %s", e)


# --------------------------- providers --------------------------------------


class LLMProvider(ABC):
    """The interface the pipeline codes against."""

    @abstractmethod
    def complete(self, system: str, user: str, **kw: Any) -> str: ...

    @abstractmethod
    def complete_json(self, system: str, user: str, **kw: Any) -> Any: ...


STRICT_SUFFIX = (
    "\n\nCRITICAL: Respond with ONLY a single valid JSON value. "
    "No prose, no explanation, no markdown code fences, no reasoning blocks. "
    "Your entire response must start with an opening brace or bracket and end "
    "with the matching closing one. Write nothing before or after the JSON."
)


class OpenAICompatProvider(LLMProvider):
    """
    Works against any OpenAI-compatible Chat Completions endpoint:
    NVIDIA NIM (Nemotron), OpenAI, vLLM, Together, and friends.
    """

    def __init__(self, cfg: LLMConfig, cache: ResponseCache | None = None) -> None:
        self.cfg = cfg
        self.cache = cache
        # max_retries=0: we run our own backoff so we control jitter and logging.
        self.client = OpenAI(
            base_url=cfg.base_url, api_key=cfg.api_key, max_retries=0, timeout=120.0
        )

    # -- core call with backoff ---------------------------------------------

    def _call(self, messages: list[dict[str, str]], **over: Any) -> str:
        temperature = over.get("temperature", self.cfg.temperature)
        top_p = over.get("top_p", self.cfg.top_p)
        max_tokens = over.get("max_tokens", self.cfg.max_tokens)

        ckey = None
        if self.cache is not None:
            ckey = ResponseCache.key(
                model=self.cfg.model,
                messages=messages,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
            )
            hit = self.cache.get(ckey)
            if hit is not None:
                log.debug("llm cache hit %s", ckey)
                return hit

        last: Exception | None = None
        for attempt in range(self.cfg.max_retries + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=self.cfg.model,
                    messages=messages,  # type: ignore[arg-type]
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=max_tokens,
                )
                choice = resp.choices[0]
                content = (choice.message.content or "").strip()
                if not content:
                    content = self._recover_empty_content(choice)
                if ckey and content:
                    self.cache.put(ckey, content)
                return content

            except AuthenticationError as e:
                raise LLMError(
                    f"Auth failed for {self.cfg.provider} "
                    f"(key {self.cfg.redacted_key}). Check the key is valid: {e}"
                ) from e
            except BadRequestError as e:
                raise LLMError(
                    f"Bad request for model {self.cfg.model!r}. "
                    f"Is that model ID correct for this endpoint? {e}"
                ) from e
            except RETRYABLE as e:
                last = e
                if attempt >= self.cfg.max_retries:
                    break
                delay = self._backoff(e, attempt)
                log.warning(
                    "%s (attempt %d/%d) - retrying in %.1fs",
                    type(e).__name__,
                    attempt + 1,
                    self.cfg.max_retries,
                    delay,
                )
                time.sleep(delay)

        raise LLMError(
            f"{self.cfg.model} failed after {self.cfg.max_retries} retries: {last}"
        ) from last

    @staticmethod
    def _recover_empty_content(choice: Any) -> str:
        """
        Handle an empty `content` on a reasoning model.

        Verified against live Nemotron 3: the thinking trace comes back as a
        separate `reasoning_content` field (pydantic model_extra), and `content`
        normally holds clean JSON. Empty `content` therefore means something
        went wrong - almost always the reasoning consumed the whole token
        budget before the answer was emitted.

        We do NOT silently substitute the reasoning trace for the answer: that
        scratchpad contains *draft* JSON, and returning it would hand the
        pipeline a working note instead of a conclusion. Truncation is raised
        loudly so the caller can raise max_tokens instead of ingesting drafts.
        """
        reasoning = (
            getattr(choice.message, "reasoning_content", "") or ""
        ).strip()
        finish = getattr(choice, "finish_reason", None)

        if finish == "length":
            raise LLMError(
                "Model hit the token limit before emitting an answer "
                f"({len(reasoning):,} chars of reasoning, empty content). "
                "Raise LLM_MAX_TOKENS or shorten the input."
            )
        if reasoning:
            raise LLMError(
                f"Model returned empty content with {len(reasoning):,} chars of "
                f"reasoning (finish_reason={finish!r}). Refusing to use the "
                "reasoning trace as the answer - it holds drafts, not results."
            )
        raise LLMError(f"Model returned no content (finish_reason={finish!r}).")

    def _backoff(self, err: Exception, attempt: int) -> float:
        """Exponential backoff with jitter; honour Retry-After when present."""
        retry_after = None
        resp = getattr(err, "response", None)
        if resp is not None:
            hdr = getattr(resp, "headers", None) or {}
            raw = hdr.get("retry-after") or hdr.get("Retry-After")
            if raw:
                try:
                    retry_after = float(raw)
                except (TypeError, ValueError):
                    retry_after = None
        if retry_after is not None:
            return min(retry_after, 60.0) + random.uniform(0, 1.0)
        # 1, 2, 4, 8, 16 ... capped, plus jitter to avoid lockstep retries.
        return min(2.0**attempt, 30.0) + random.uniform(0, 1.0)

    # -- public API ---------------------------------------------------------

    def complete(self, system: str, user: str, **kw: Any) -> str:
        return self._call(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            **kw,
        )

    def complete_json(self, system: str, user: str, **kw: Any) -> Any:
        """
        Return parsed JSON. On a parse failure, retry exactly once with a
        stricter instruction and the cache bypassed before giving up.
        """
        raw = self._call(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            **kw,
        )
        try:
            return salvage_json(raw, strip_reasoning=self.cfg.strip_reasoning)
        except LLMJSONError as first:
            log.warning("JSON parse failed; retrying with stricter instruction")

            # Bypass the cache so the retry is a genuinely fresh generation.
            prior_cache, self.cache = self.cache, None
            try:
                retry_raw = self._call(
                    [
                        {"role": "system", "content": system + STRICT_SUFFIX},
                        {"role": "user", "content": user},
                        {"role": "assistant", "content": raw[:500]},
                        {
                            "role": "user",
                            "content": (
                                "That was not valid JSON. Return the same content "
                                "as raw JSON only, with no surrounding text."
                            ),
                        },
                    ],
                    **kw,
                )
            finally:
                self.cache = prior_cache

            try:
                return salvage_json(retry_raw, strip_reasoning=self.cfg.strip_reasoning)
            except LLMJSONError as second:
                raise LLMJSONError(
                    f"Model produced unparseable JSON twice. "
                    f"First: {first}. Second: {second}",
                    retry_raw,
                ) from second


def build_provider(settings: Settings) -> LLMProvider:
    """Factory - the only place the pipeline learns which provider is active."""
    cache = ResponseCache(settings.cache_dir, enabled=settings.cache_enabled)
    return OpenAICompatProvider(settings.llm, cache=cache)

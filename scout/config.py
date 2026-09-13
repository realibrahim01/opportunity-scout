"""
Central configuration. Everything env-driven so the model can be swapped
without touching extraction, scoring, or blurb code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Provider presets: base_url + the env var holding that provider's key.
# Adding a provider here is the only change needed to support it.
PROVIDERS: dict[str, dict[str, str]] = {
    "nvidia": {
        "base_url": "https://integrate.api.nvidia.com/v1",
        "key_env": "NVIDIA_API_KEY",
        "default_model": "nvidia/nemotron-3-super-120b-a12b",
        "console": "https://build.nvidia.com",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "key_env": "OPENAI_API_KEY",
        "default_model": "gpt-4o",
        "console": "https://platform.openai.com/api-keys",
    },
}


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or malformed."""


def _get(name: str) -> str | None:
    """
    Read a setting from the environment, falling back to Streamlit secrets.

    Locally the value comes from .env via os.environ. On Streamlit Community
    Cloud there is no .env - secrets are supplied through the dashboard and
    surface as st.secrets. Reading both means the same code runs in both
    places with no branching at the call sites.
    """
    val = os.getenv(name)
    if val is not None and val.strip() != "":
        return val

    try:
        import streamlit as st  # imported lazily: CLI scripts must not need it
    except ImportError:
        return None

    try:
        # Raises when no secrets.toml exists, which is normal locally.
        secret = st.secrets.get(name)
    except Exception:
        return None
    if secret is None:
        return None
    secret = str(secret)
    return secret if secret.strip() != "" else None


def _env_bool(name: str, default: bool) -> bool:
    raw = _get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = _get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as e:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from e


def _env_int(name: str, default: int) -> int:
    raw = _get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as e:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from e


@dataclass(frozen=True)
class LLMConfig:
    provider: str
    model: str
    base_url: str
    api_key: str
    temperature: float
    top_p: float
    max_tokens: int
    max_retries: int
    # Nemotron 3 emits reasoning traces; the JSON parser strips them.
    strip_reasoning: bool = True

    @property
    def redacted_key(self) -> str:
        if len(self.api_key) <= 10:
            return "***"
        return f"{self.api_key[:7]}...{self.api_key[-4:]}"


@dataclass(frozen=True)
class Settings:
    anakin_api_key: str | None
    llm: LLMConfig
    cache_enabled: bool
    cache_dir: Path
    profile_path: Path
    # Anakin scrape defaults, tuned in checkpoint 1.
    scrape_country: str = "in"
    scrape_use_browser: bool = False
    # How many discovered listings actually get scraped + scored.
    # Checkpoint 1 measured ~31s per uncached scrape, so 115 listings would
    # be roughly an hour of fetching - unusable for a live demo. Cached runs
    # are near-instant, so this caps only the first (cold) run.
    max_listings: int = 18
    # How many links map() may return before filtering. Cheap, so keep wide:
    # a big discovery pool with a small scrape budget gives better matches.
    discovery_limit: int = 120
    # Parallel scrape workers. Anakin polls jobs server-side, so these are
    # mostly waiting on I/O.
    scrape_concurrency: int = 4
    extra: dict[str, str] = field(default_factory=dict)


def load_llm_config() -> LLMConfig:
    provider = (_get("LLM_PROVIDER") or "nvidia").strip().lower()
    if provider not in PROVIDERS:
        raise ConfigError(
            f"Unknown LLM_PROVIDER={provider!r}. "
            f"Supported: {', '.join(sorted(PROVIDERS))}."
        )
    preset = PROVIDERS[provider]

    key_env = preset["key_env"]
    api_key = (_get(key_env) or "").strip()
    if not api_key:
        raise ConfigError(
            f"{key_env} is not set. Get a key at {preset['console']}, "
            f"then add it to your .env file (copy .env.example)."
        )
    if api_key.lower().startswith(("nvapi-xxx", "sk-xxx", "ak-xxx")) or "xxxx" in api_key.lower():
        raise ConfigError(
            f"{key_env} still holds the placeholder value from .env.example. "
            f"Replace it with a real key from {preset['console']}."
        )

    return LLMConfig(
        provider=provider,
        model=(_get("LLM_MODEL") or preset["default_model"]).strip(),
        base_url=(_get("LLM_BASE_URL") or preset["base_url"]).strip(),
        api_key=api_key,
        temperature=_env_float("LLM_TEMPERATURE", 1.0),
        top_p=_env_float("LLM_TOP_P", 0.95),
        max_tokens=_env_int("LLM_MAX_TOKENS", 16000),
        max_retries=_env_int("LLM_MAX_RETRIES", 5),
    )


def load_settings(*, require_llm: bool = True) -> Settings:
    """
    Build Settings from the environment.

    `require_llm=False` lets Anakin-only scripts (checkpoint 1) run before an
    LLM key exists.
    """
    root = Path(__file__).resolve().parent.parent

    if require_llm:
        llm = load_llm_config()
    else:
        try:
            llm = load_llm_config()
        except ConfigError:
            llm = LLMConfig(
                provider="unconfigured", model="", base_url="", api_key="",
                temperature=1.0, top_p=0.95, max_tokens=0, max_retries=0,
            )

    cache_dir = Path(_get("SCOUT_CACHE_DIR") or ".cache")
    if not cache_dir.is_absolute():
        cache_dir = root / cache_dir

    return Settings(
        anakin_api_key=(_get("ANAKIN_API_KEY") or "").strip() or None,
        llm=llm,
        cache_enabled=_env_bool("SCOUT_CACHE_ENABLED", True),
        cache_dir=cache_dir,
        profile_path=root / (_get("SCOUT_PROFILE") or "profile.yaml"),
        scrape_country=(_get("ANAKIN_COUNTRY") or "in").strip(),
        scrape_use_browser=_env_bool("ANAKIN_USE_BROWSER", False),
        max_listings=_env_int("SCOUT_MAX_LISTINGS", 18),
        discovery_limit=_env_int("SCOUT_DISCOVERY_LIMIT", 120),
        scrape_concurrency=_env_int("SCOUT_SCRAPE_CONCURRENCY", 4),
    )

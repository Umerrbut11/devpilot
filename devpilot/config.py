"""Settings: which model provider to use, read from environment variables or a .env file.

Every provider is reached through the same OpenAI-compatible "chat completions" API, so switching provider is
one setting (DEVPILOT_PROVIDER) and no code change.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROVIDERS: dict[str, dict[str, str]] = {
    # free tier, no card (Google AI Studio key): https://aistudio.google.com/apikey
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-3.8-flash",
        # tried in this order when a model is overloaded (503), over its free quota (429) or not available (404)
        "fallbacks": "gemini-3.6-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite",
        "key_env": "GEMINI_API_KEY",
    },
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
        "key_env": "GROQ_API_KEY",
    },
    "openai": {"base_url": "https://api.openai.com/v1", "model": "gpt-5-mini", "key_env": "OPENAI_API_KEY"},
    "claude": {
        "base_url": "https://api.anthropic.com/v1",
        "model": "claude-sonnet-5-5",
        "key_env": "ANTHROPIC_API_KEY",
    },
}


class ConfigError(Exception):
    """A setting is missing or wrong; the message says how to fix it."""


@dataclass(frozen=True)
class Settings:
    provider: str
    model: str
    base_url: str
    api_key: str
    max_steps: int = 25
    timeout_s: float = 120.0
    fallback_models: tuple[str, ...] = ()


def read_dotenv(path: Path) -> dict[str, str]:
    """Tiny .env reader (KEY=value lines). Does not change the process environment."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def load_settings(project_root: Path | None = None) -> Settings:
    # priority: real environment variables > project .devpilot.env > ~/.devpilot.env
    env = {**read_dotenv(Path.home() / ".devpilot.env")}
    if project_root is not None:
        env.update(read_dotenv(project_root / ".devpilot.env"))
    env.update(os.environ)
    provider = env.get("DEVPILOT_PROVIDER", "gemini").strip().lower()
    if provider not in PROVIDERS:
        raise ConfigError(f"Unknown DEVPILOT_PROVIDER '{provider}'. Choose one of: {', '.join(PROVIDERS)}.")
    p = PROVIDERS[provider]
    key = env.get(p["key_env"], "").strip()
    if not key:
        raise ConfigError(
            f"No API key for {provider}. Set {p['key_env']} (for example in ~/.devpilot.env). "
            + ("Get a free key at https://aistudio.google.com/apikey" if provider == "gemini" else "")
        )
    try:
        max_steps = int(env.get("DEVPILOT_MAX_STEPS", "25"))
    except ValueError as err:
        raise ConfigError("DEVPILOT_MAX_STEPS must be a whole number.") from err
    model = env.get("DEVPILOT_MODEL", p["model"]).strip()
    fallbacks = [m.strip() for m in env.get("DEVPILOT_FALLBACK_MODELS", p.get("fallbacks", "")).split(",") if m.strip()]
    return Settings(
        provider=provider,
        model=model,
        fallback_models=tuple(dict.fromkeys(m for m in fallbacks if m != model)),
        base_url=env.get("DEVPILOT_BASE_URL", p["base_url"]).rstrip("/"),
        api_key=key,
        max_steps=max(1, min(max_steps, 100)),
    )

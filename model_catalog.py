from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

import openai
import streamlit as st

from api_credentials import get_session_override

FALLBACK_MODELS = ("gpt-4o", "gpt-4o-mini", "gpt-4.1", "gpt-4.1-mini")
FALLBACK_MODELS_BY_PROVIDER = {
    "openai": FALLBACK_MODELS,
    "anthropic": ("claude-3-5-haiku-latest", "claude-sonnet-4-5"),
    "google": ("gemini-2.5-flash", "gemini-2.5-pro"),
    "local": ("llama3.2", "qwen2.5:7b"),
    "local_openai": ("llama3.2", "qwen2.5:7b"),
}
EXCLUDED_MODEL_PARTS = (
    "embedding", "whisper", "tts", "dall-e", "moderation", "audio",
    "realtime", "transcribe", "image", "sora", "babbage", "davinci",
)


@dataclass(frozen=True)
class ModelCatalog:
    models: tuple[str, ...]
    source: str
    message: str


@st.cache_data(ttl=600, max_entries=8, show_spinner=False)
def _fetch_models(
    fingerprint: str, _api_key: str, provider: str = "openai", _base_url: str = "",
) -> ModelCatalog:
    fallback = FALLBACK_MODELS_BY_PROVIDER[provider]
    label = {"openai": "OpenAI", "google": "Google", "anthropic": "Anthropic",
             "local": "local", "local_openai": "local OpenAI"}[provider]
    try:
        if provider == "google":
            import httpx
            from google import genai
            from google.genai import errors

            network_errors = (httpx.HTTPError,)
            try:
                import httpx2
            except ImportError:
                pass
            else:
                network_errors += (httpx2.HTTPError,)
            try:
                with genai.Client(
                    api_key=_api_key, vertexai=False,
                    http_options={"timeout": 5000, "retry_options": {"attempts": 1}},
                ) as client:
                    identifiers = [
                        item.name.removeprefix("models/")
                        for item in client.models.list()
                        if isinstance(item.name, str)
                        and "generateContent" in (item.supported_actions or ())
                    ]
            except errors.APIError as error:
                raise _ProviderError from error
            except network_errors as error:
                raise _ProviderError from error
        elif provider == "anthropic":
            import anthropic

            try:
                with anthropic.Anthropic(api_key=_api_key, timeout=5.0, max_retries=0) as client:
                    identifiers = [item.id for item in client.models.list()]
            except anthropic.AnthropicError as error:
                raise _ProviderError from error
        else:
            kwargs = {}
            if provider in {"local", "local_openai"}:
                from agent_trader import _strip_openai_identity_headers

                kwargs = {
                    "base_url": _base_url,
                    "http_client": openai.DefaultHttpxClient(
                        follow_redirects=False, trust_env=False,
                        event_hooks={"request": [_strip_openai_identity_headers]},
                    ),
                }
            with openai.OpenAI(
                api_key=_api_key, timeout=5.0, max_retries=0, **kwargs,
            ) as client:
                identifiers = [item.id for item in client.models.list()]
        models = tuple(sorted({
            identifier for identifier in identifiers
            if isinstance(identifier, str) and identifier.strip()
            and (_api_key not in identifier if _api_key else True)
            and (_base_url not in identifier if _base_url else True)
            and "://" not in identifier
            and not any(part in identifier.lower() for part in EXCLUDED_MODEL_PARTS)
        }))
    except (openai.OpenAIError, _ProviderError, ImportError, OSError, ValueError, TypeError, AttributeError):
        return ModelCatalog(
            fallback, "fallback",
            f"Catalogue {label} indisponible : liste de secours utilisée.",
        )
    if not models:
        return ModelCatalog(fallback, "fallback", f"Catalogue {label} vide : liste de secours utilisée.")
    return ModelCatalog(models, provider, f"Catalogue obtenu auprès de l'API {label}.")


class _ProviderError(Exception):
    pass


def discover_models(provider: str, *, force_refresh: bool = False) -> ModelCatalog:
    if provider not in FALLBACK_MODELS_BY_PROVIDER:
        raise ValueError("Fournisseur de catalogue non pris en charge.")
    names = {
        "openai": ("OPENAI_API_KEY",),
        "anthropic": ("ANTHROPIC_API_KEY",),
        "google": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
    }.get(provider, ())
    key = next((value.strip() for name in names if (value := get_session_override(name))), "")
    if not key:
        key = next((os.environ[name].strip() for name in names if os.environ.get(name, "").strip()), "")
    base_url = ""
    if provider in {"local", "local_openai"}:
        from agent_trader import _validated_local_base_url

        configured_url = (
            get_session_override("LOCAL_LLM_BASE_URL") or os.environ.get("LOCAL_LLM_BASE_URL")
            if provider == "local" else "http://localhost:1234/v1"
        )
        try:
            base_url = _validated_local_base_url(configured_url)
        except ValueError:
            return ModelCatalog(
                FALLBACK_MODELS_BY_PROVIDER[provider], "fallback",
                "Configuration locale absente ou invalide : liste de secours utilisée.",
            )
        key = "local-no-key-needed"
    elif not key:
        return ModelCatalog(
            FALLBACK_MODELS_BY_PROVIDER[provider], "fallback",
            f"Clé {provider} absente : liste de secours utilisée.",
        )
    identity = "\0".join((provider, key, base_url, *(
        os.environ.get(name, "") for name in
        ("OPENAI_ORG_ID", "OPENAI_ORGANIZATION", "OPENAI_PROJECT_ID", "OPENAI_BASE_URL")
        if provider == "openai"
    )))
    fingerprint = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    if force_refresh:
        _fetch_models.clear(fingerprint, key, provider, base_url)
    return _fetch_models(fingerprint, key, provider, base_url)


def discover_openai_models(*, force_refresh: bool = False) -> ModelCatalog:
    return discover_models("openai", force_refresh=force_refresh)

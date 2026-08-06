from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from llama_index.core.llms.llm import LLM
from llama_index.llms.openai_like import OpenAILike

from mobilerun.config_manager.credential_paths import USER_CONFIG_DIR

GIGACHAT_API_BASE_URL = "https://api.giga.chat/v1"
GIGACHAT_OAUTH_URL = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
GIGACHAT_DEFAULT_MODEL = "GigaChat-2-Pro"
GIGACHAT_MODELS = (
    "GigaChat-2-Pro",
    "GigaChat-2-Max",
    "GigaChat-2",
    "GigaChat-3-Ultra",
)
GIGACHAT_BUSINESS_MODELS = tuple(
    model for model in GIGACHAT_MODELS if model != "GigaChat-3-Ultra"
)
GIGACHAT_SCOPES = (
    "GIGACHAT_API_PERS",
    "GIGACHAT_API_B2B",
    "GIGACHAT_API_CORP",
)
GIGACHAT_DEFAULT_CA_BUNDLE = (
    USER_CONFIG_DIR / "certificates" / "russian_trusted_root_ca_pem.crt"
)


class GigaChatAuthenticationError(RuntimeError):
    """Raised when an Authorization Key cannot be exchanged for an access token."""


def _resolve_ca_bundle(ca_bundle_file: str | os.PathLike[str] | None) -> str | bool:
    configured = ca_bundle_file or os.environ.get("GIGACHAT_CA_BUNDLE")
    if configured:
        path = Path(configured).expanduser()
        if not path.is_file():
            raise ValueError(f"GigaChat CA bundle does not exist: {path}")
        return str(path)
    if GIGACHAT_DEFAULT_CA_BUNDLE.is_file():
        return str(GIGACHAT_DEFAULT_CA_BUNDLE)
    return True


def exchange_gigachat_access_token(
    authorization_key: str,
    *,
    scope: str,
    ca_bundle_file: str | os.PathLike[str] | None = None,
    timeout: float = 30.0,
) -> str:
    """Exchange a GigaChat Authorization Key for a short-lived access token."""
    if not authorization_key.strip():
        raise ValueError(
            "GigaChat requires an Authorization Key. Pass api_key explicitly or "
            "set GIGACHAT_AUTHORIZATION_KEY."
        )
    if scope not in GIGACHAT_SCOPES:
        supported = ", ".join(GIGACHAT_SCOPES)
        raise ValueError(f"Unsupported GigaChat scope {scope!r}. Use one of: {supported}.")

    try:
        response = httpx.post(
            GIGACHAT_OAUTH_URL,
            headers={
                "Accept": "application/json",
                "Content-Type": "application/x-www-form-urlencoded",
                "RqUID": str(uuid4()),
                "Authorization": f"Basic {authorization_key.strip()}",
            },
            data={"scope": scope},
            follow_redirects=True,
            verify=_resolve_ca_bundle(ca_bundle_file),
            timeout=timeout,
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        detail = ""
        try:
            payload = exc.response.json()
            detail = str(payload.get("message") or payload.get("error") or "").strip()
        except Exception:
            pass
        suffix = f": {detail}" if detail else ""
        raise GigaChatAuthenticationError(
            f"GigaChat OAuth returned HTTP {exc.response.status_code}{suffix}"
        ) from exc
    except httpx.TransportError as exc:
        hint = ""
        if "CERTIFICATE_VERIFY_FAILED" in repr(exc):
            hint = (
                " Set GIGACHAT_CA_BUNDLE to the Russian Trusted Root CA PEM file "
                "from the official GigaChat certificate instructions."
            )
        raise GigaChatAuthenticationError(f"Cannot connect to GigaChat OAuth.{hint}") from exc

    try:
        access_token = response.json()["access_token"]
    except (KeyError, TypeError, ValueError) as exc:
        raise GigaChatAuthenticationError(
            "GigaChat OAuth response did not contain access_token."
        ) from exc
    if not isinstance(access_token, str) or not access_token:
        raise GigaChatAuthenticationError(
            "GigaChat OAuth response contained an empty access_token."
        )
    return access_token


def load_gigachat(**kwargs: Any) -> LLM:
    """Create an OpenAI-compatible GigaChat LLM with a fresh access token."""
    authorization_key = kwargs.pop("authorization_key", None) or kwargs.pop(
        "api_key", None
    )
    if not authorization_key:
        authorization_key = os.environ.get("GIGACHAT_AUTHORIZATION_KEY", "")

    scope = kwargs.pop("scope", None) or os.environ.get(
        "GIGACHAT_SCOPE", "GIGACHAT_API_PERS"
    )
    ca_bundle_file = kwargs.pop("ca_bundle_file", None)
    verify = _resolve_ca_bundle(ca_bundle_file)
    access_token = exchange_gigachat_access_token(
        str(authorization_key or ""),
        scope=str(scope),
        ca_bundle_file=ca_bundle_file,
    )

    api_base = (
        kwargs.pop("api_base", None)
        or kwargs.pop("base_url", None)
        or GIGACHAT_API_BASE_URL
    )
    timeout = float(kwargs.get("timeout") or 60.0)
    kwargs.setdefault("model", GIGACHAT_DEFAULT_MODEL)
    kwargs.setdefault("context_window", 128_000)
    kwargs.setdefault("is_chat_model", True)
    # GigaChat's OpenAI-compatible endpoint uses the legacy `functions`
    # schema. Mobilerun's agents use text/XML actions, so keep native OpenAI
    # tool calling disabled and let LlamaIndex use text structured output.
    kwargs.setdefault("is_function_calling_model", False)

    return OpenAILike(
        api_key=access_token,
        api_base=api_base,
        http_client=httpx.Client(verify=verify, timeout=timeout),
        async_http_client=httpx.AsyncClient(verify=verify, timeout=timeout),
        **{key: value for key, value in kwargs.items() if value is not None},
    )

from __future__ import annotations

import base64
import binascii
import json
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
GIGACHAT_BUSINESS_MODELS = tuple(model for model in GIGACHAT_MODELS if model != "GigaChat-3-Ultra")
GIGACHAT_SCOPES = (
    "GIGACHAT_API_PERS",
    "GIGACHAT_API_B2B",
    "GIGACHAT_API_CORP",
)
GIGACHAT_DEFAULT_CA_BUNDLE = USER_CONFIG_DIR / "certificates" / "russian_trusted_root_ca_pem.crt"


class GigaChatAuthenticationError(RuntimeError):
    """Raised when an Authorization Key cannot be exchanged for an access token."""


def _decode_openai_image_url(value: Any) -> tuple[bytes, str] | None:
    if isinstance(value, dict):
        value = value.get("url")
    if not isinstance(value, str) or not value.startswith("data:"):
        return None

    metadata, separator, encoded = value.partition(",")
    if not separator or ";base64" not in metadata:
        raise ValueError("GigaChat vision requires a base64 data URL image.")
    mime_type = metadata[5:].split(";", 1)[0]
    if not mime_type or mime_type.lower() == "none":
        mime_type = "image/png"
    try:
        return base64.b64decode(encoded, validate=True), mime_type
    except (binascii.Error, ValueError) as exc:
        raise ValueError("GigaChat vision received invalid base64 image data.") from exc


def _clone_json_request(request: httpx.Request, payload: dict[str, Any]) -> httpx.Request:
    headers = dict(request.headers)
    headers.pop("content-length", None)
    headers["content-type"] = "application/json"
    content = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    return httpx.Request(
        method=request.method,
        url=request.url,
        headers=headers,
        content=content,
        extensions=dict(request.extensions),
    )


def _is_chat_completions_request(request: httpx.Request) -> bool:
    return request.url.path.rstrip("/").endswith("/chat/completions")


def _files_url(request: httpx.Request) -> str:
    return str(request.url).rsplit("/chat/completions", 1)[0] + "/files"


def _image_filename(mime_type: str) -> str:
    extension = {
        "image/jpeg": "jpg",
        "image/webp": "webp",
        "image/heic": "heic",
    }.get(mime_type.lower(), "png")
    return f"mobilerun-screenshot.{extension}"


def _extract_image_uploads(payload: dict[str, Any]) -> list[tuple[dict[str, Any], bytes, str]]:
    uploads: list[tuple[dict[str, Any], bytes, str]] = []
    for message in payload.get("messages") or []:
        if not isinstance(message, dict) or not isinstance(message.get("content"), list):
            continue

        text_parts: list[str] = []
        for part in message["content"]:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text" and isinstance(part.get("text"), str):
                text_parts.append(part["text"])
                continue
            if part.get("type") != "image_url":
                continue
            decoded = _decode_openai_image_url(part.get("image_url"))
            if decoded is None:
                raise ValueError(
                    "GigaChat vision only supports inline base64 images from Mobilerun."
                )
            image, mime_type = decoded
            uploads.append((message, image, mime_type))

        if any(upload[0] is message for upload in uploads):
            message["content"] = "\n".join(text_parts) or "Analyze the attached image."
    return uploads


class GigaChatHTTPClient(httpx.Client):
    """Translate OpenAI image blocks into GigaChat file attachments."""

    def _upload_image(self, request: httpx.Request, image: bytes, mime_type: str) -> str:
        upload_request = self.build_request(
            "POST",
            _files_url(request),
            headers={
                "Accept": "application/json",
                "Authorization": request.headers["Authorization"],
            },
            data={"purpose": "general"},
            files={"file": (_image_filename(mime_type), image, mime_type)},
        )
        response = super().send(upload_request)
        try:
            response.raise_for_status()
            file_id = response.json().get("id")
        finally:
            response.close()
        if not isinstance(file_id, str) or not file_id:
            raise ValueError("GigaChat file upload response did not contain an id.")
        return file_id

    def _delete_file(self, request: httpx.Request, file_id: str) -> None:
        delete_request = self.build_request(
            "POST",
            f"{_files_url(request)}/{file_id}/delete",
            headers={
                "Accept": "application/json",
                "Authorization": request.headers["Authorization"],
            },
        )
        try:
            response = super().send(delete_request)
            response.close()
        except httpx.HTTPError:
            pass

    def send(self, request: httpx.Request, *args: Any, **kwargs: Any) -> httpx.Response:
        file_ids: list[str] = []
        original_request = request
        if _is_chat_completions_request(request):
            payload = json.loads(request.content)
            uploads = _extract_image_uploads(payload)
            for message, image, mime_type in uploads:
                file_id = self._upload_image(original_request, image, mime_type)
                message.setdefault("attachments", []).append(file_id)
                file_ids.append(file_id)
            if uploads:
                request = _clone_json_request(request, payload)

        try:
            response = super().send(request, *args, **kwargs)
            if file_ids and kwargs.get("stream"):
                response.read()
            return response
        finally:
            for file_id in file_ids:
                self._delete_file(original_request, file_id)


class AsyncGigaChatHTTPClient(httpx.AsyncClient):
    """Async variant of the GigaChat attachment translating client."""

    async def _upload_image(self, request: httpx.Request, image: bytes, mime_type: str) -> str:
        upload_request = self.build_request(
            "POST",
            _files_url(request),
            headers={
                "Accept": "application/json",
                "Authorization": request.headers["Authorization"],
            },
            data={"purpose": "general"},
            files={"file": (_image_filename(mime_type), image, mime_type)},
        )
        response = await super().send(upload_request)
        try:
            response.raise_for_status()
            file_id = response.json().get("id")
        finally:
            await response.aclose()
        if not isinstance(file_id, str) or not file_id:
            raise ValueError("GigaChat file upload response did not contain an id.")
        return file_id

    async def _delete_file(self, request: httpx.Request, file_id: str) -> None:
        delete_request = self.build_request(
            "POST",
            f"{_files_url(request)}/{file_id}/delete",
            headers={
                "Accept": "application/json",
                "Authorization": request.headers["Authorization"],
            },
        )
        try:
            response = await super().send(delete_request)
            await response.aclose()
        except httpx.HTTPError:
            pass

    async def send(self, request: httpx.Request, *args: Any, **kwargs: Any) -> httpx.Response:
        file_ids: list[str] = []
        original_request = request
        if _is_chat_completions_request(request):
            payload = json.loads(request.content)
            uploads = _extract_image_uploads(payload)
            for message, image, mime_type in uploads:
                file_id = await self._upload_image(original_request, image, mime_type)
                message.setdefault("attachments", []).append(file_id)
                file_ids.append(file_id)
            if uploads:
                request = _clone_json_request(request, payload)

        try:
            response = await super().send(request, *args, **kwargs)
            if file_ids and kwargs.get("stream"):
                await response.aread()
            return response
        finally:
            for file_id in file_ids:
                await self._delete_file(original_request, file_id)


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
    authorization_key = kwargs.pop("authorization_key", None) or kwargs.pop("api_key", None)
    if not authorization_key:
        authorization_key = os.environ.get("GIGACHAT_AUTHORIZATION_KEY", "")

    scope = kwargs.pop("scope", None) or os.environ.get("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")
    ca_bundle_file = kwargs.pop("ca_bundle_file", None)
    verify = _resolve_ca_bundle(ca_bundle_file)
    access_token = exchange_gigachat_access_token(
        str(authorization_key or ""),
        scope=str(scope),
        ca_bundle_file=ca_bundle_file,
    )

    api_base = kwargs.pop("api_base", None) or kwargs.pop("base_url", None) or GIGACHAT_API_BASE_URL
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
        http_client=GigaChatHTTPClient(verify=verify, timeout=timeout),
        async_http_client=AsyncGigaChatHTTPClient(verify=verify, timeout=timeout),
        **{key: value for key, value in kwargs.items() if value is not None},
    )

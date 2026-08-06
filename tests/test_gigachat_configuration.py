from __future__ import annotations

import asyncio
import base64
import json

import httpx
import pytest

import mobilerun.agent.providers.gigachat as gigachat_provider
import mobilerun.config_manager.config_manager as config_manager_module
from mobilerun.agent.providers.gigachat import (
    GIGACHAT_API_BASE_URL,
    GIGACHAT_DEFAULT_MODEL,
    AsyncGigaChatHTTPClient,
    GigaChatHTTPClient,
    exchange_gigachat_access_token,
)
from mobilerun.agent.providers.registry import resolve_provider_variant
from mobilerun.agent.providers.setup_service import SetupSelection, create_profile_for_variant
from mobilerun.agent.utils.llm_picker import load_llm, normalize_provider_name
from mobilerun.config_manager.config_manager import LLMProfile
from mobilerun.config_manager.env_keys import ApiKeySources


def test_gigachat_registry_exposes_personal_scope_and_current_models() -> None:
    variant = resolve_provider_variant("gigachat", "GIGACHAT_API_PERS")

    assert variant.id == "GigaChatPers"
    assert variant.default_model == GIGACHAT_DEFAULT_MODEL
    assert variant.base_url == GIGACHAT_API_BASE_URL
    assert variant.models == (
        "GigaChat-2-Pro",
        "GigaChat-2-Max",
        "GigaChat-2",
        "GigaChat-3-Ultra",
    )


def test_gigachat_setup_profile_preserves_scope(monkeypatch) -> None:
    monkeypatch.setenv("GIGACHAT_AUTHORIZATION_KEY", "authorization-key")
    variant = resolve_provider_variant("gigachat", "GIGACHAT_API_PERS")
    profile = create_profile_for_variant(
        variant,
        SetupSelection(
            family_id="gigachat",
            variant_id=variant.id,
            auth_mode="GIGACHAT_API_PERS",
            model="GigaChat-2-Pro",
            api_key_source="env",
        ),
    )

    assert profile.provider == "GigaChat"
    assert profile.provider_family == "gigachat"
    assert profile.auth_mode == "GIGACHAT_API_PERS"
    assert profile.base_url == GIGACHAT_API_BASE_URL
    assert profile.to_load_llm_kwargs()["scope"] == "GIGACHAT_API_PERS"


def test_gigachat_profile_resolves_authorization_key_slot(monkeypatch) -> None:
    monkeypatch.setattr(
        config_manager_module,
        "load_env_key_sources",
        lambda: {
            "gigachat": ApiKeySources(
                shell="env-authorization-key",
                saved="saved-authorization-key",
            )
        },
    )
    profile = LLMProfile(
        provider="GigaChat",
        provider_family="gigachat",
        auth_mode="GIGACHAT_API_PERS",
        model="GigaChat-2-Pro",
        api_key_source="file",
    )

    kwargs = profile.to_load_llm_kwargs()

    assert kwargs["api_key"] == "saved-authorization-key"
    assert kwargs["scope"] == "GIGACHAT_API_PERS"


def test_gigachat_token_exchange_uses_basic_key_and_scope(monkeypatch) -> None:
    captured = {}

    class Response:
        def raise_for_status(self) -> None:
            return None

        def json(self):
            return {"access_token": "short-lived-token"}

    def fake_post(url, **kwargs):
        captured["url"] = url
        captured.update(kwargs)
        return Response()

    monkeypatch.setattr(gigachat_provider.httpx, "post", fake_post)

    token = exchange_gigachat_access_token(
        "authorization-key",
        scope="GIGACHAT_API_PERS",
    )

    assert token == "short-lived-token"
    assert captured["headers"]["Authorization"] == "Basic authorization-key"
    assert captured["data"] == {"scope": "GIGACHAT_API_PERS"}
    assert captured["headers"]["RqUID"]


def test_gigachat_loader_reuses_openai_compatible_transport(monkeypatch) -> None:
    monkeypatch.setattr(
        gigachat_provider,
        "exchange_gigachat_access_token",
        lambda *args, **kwargs: "short-lived-token",
    )
    monkeypatch.setattr(gigachat_provider, "_resolve_ca_bundle", lambda value: True)

    llm = load_llm(
        "GigaChat",
        model="GigaChat-2-Pro",
        api_key="authorization-key",
        scope="GIGACHAT_API_PERS",
    )

    assert normalize_provider_name("gigachat") == "GigaChat"
    assert type(llm).__name__ == "OpenAILike"
    assert llm.api_key == "short-lived-token"
    assert llm.api_base == GIGACHAT_API_BASE_URL
    assert llm.metadata.context_window == 128_000
    assert llm.metadata.is_function_calling_model is False


def _vision_request_body() -> dict:
    image = base64.b64encode(b"\x89PNG\r\n\x1a\nimage").decode()
    return {
        "model": "GigaChat-2-Pro",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is shown?"},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:None;base64,{image}"},
                    },
                ],
            }
        ],
    }


def test_gigachat_http_client_uploads_openai_image_as_attachment() -> None:
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        if request.url.path == "/v1/files":
            assert b"mobilerun-screenshot.png" in request.content
            return httpx.Response(200, request=request, json={"id": "image-file-id"})
        if request.url.path == "/v1/files/image-file-id/delete":
            return httpx.Response(200, request=request, json={"deleted": True})
        payload = json.loads(request.content)
        message = payload["messages"][0]
        assert message["content"] == "What is shown?"
        assert message["attachments"] == ["image-file-id"]
        return httpx.Response(200, request=request, json={"choices": []})

    with GigaChatHTTPClient(transport=httpx.MockTransport(handler)) as client:
        response = client.post(
            f"{GIGACHAT_API_BASE_URL}/chat/completions",
            headers={"Authorization": "Bearer token"},
            json=_vision_request_body(),
        )

    assert response.status_code == 200
    assert seen_paths == [
        "/v1/files",
        "/v1/chat/completions",
        "/v1/files/image-file-id/delete",
    ]


def test_async_gigachat_http_client_uploads_image_as_attachment() -> None:
    async def run_test() -> tuple[httpx.Response, list[str]]:
        seen_paths: list[str] = []

        async def handler(request: httpx.Request) -> httpx.Response:
            seen_paths.append(request.url.path)
            if request.url.path == "/v1/files":
                return httpx.Response(200, request=request, json={"id": "async-file-id"})
            if request.url.path == "/v1/files/async-file-id/delete":
                return httpx.Response(200, request=request, json={"deleted": True})
            payload = json.loads(request.content)
            assert payload["messages"][0]["attachments"] == ["async-file-id"]
            assert payload["messages"][0]["content"] == "What is shown?"
            return httpx.Response(200, request=request, json={"choices": []})

        transport = httpx.MockTransport(handler)
        async with AsyncGigaChatHTTPClient(transport=transport) as client:
            response = await client.post(
                f"{GIGACHAT_API_BASE_URL}/chat/completions",
                headers={"Authorization": "Bearer token"},
                json=_vision_request_body(),
            )
        return response, seen_paths

    response, seen_paths = asyncio.run(run_test())
    assert response.status_code == 200
    assert seen_paths == [
        "/v1/files",
        "/v1/chat/completions",
        "/v1/files/async-file-id/delete",
    ]


def test_gigachat_oauth_error_does_not_echo_authorization_key(monkeypatch) -> None:
    request = httpx.Request("POST", gigachat_provider.GIGACHAT_OAUTH_URL)
    response = httpx.Response(
        401,
        request=request,
        json={"message": "Unauthorized"},
    )

    def fake_post(*args, **kwargs):
        response.raise_for_status()

    monkeypatch.setattr(gigachat_provider.httpx, "post", fake_post)
    key = "secret-authorization-key"

    with pytest.raises(Exception) as exc_info:
        exchange_gigachat_access_token(key, scope="GIGACHAT_API_PERS")

    assert key not in str(exc_info.value)

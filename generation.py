import os
from enum import StrEnum
from typing import Literal
from urllib.parse import quote

import httpx
from pydantic import BaseModel


class Provider(StrEnum):
    OLLAMA = "ollama"
    GROQ = "groq"
    GEMINI = "gemini"


class Route(BaseModel):
    tier: Literal["low", "medium", "high"]
    provider: Provider
    model: str


class ProviderError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code


def generate_answer(route: Route, prompt: str, api_key: str | None) -> str:
    provider = route.provider
    provider_name = {Provider.OLLAMA: "Ollama", Provider.GROQ: "Groq", Provider.GEMINI: "Gemini"}[provider]
    if provider != Provider.OLLAMA:
        api_key = (api_key or "").strip()
        if not api_key:
            raise ProviderError(401, "key_required", f"Enter your {provider_name} API key and run the prompt again.")
        if not api_key.isascii() or any(char.isspace() for char in api_key):
            raise ProviderError(401, "key_rejected", f"Check your {provider_name} API key and run the prompt again.")

    headers = {}
    messages = [{"role": "user", "content": prompt}]
    if provider == Provider.OLLAMA:
        base_url = os.environ.get("CORTEX_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
        url = f"{base_url}/api/chat"
        payload = {"model": route.model, "messages": messages, "stream": False}
    elif provider == Provider.GROQ:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}"}
        payload = {"model": route.model, "messages": messages, "reasoning_format": "hidden"}
    else:
        model = quote(route.model, safe="")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {"x-goog-api-key": api_key}
        payload = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}

    try:
        response = httpx.post(url, headers=headers, json=payload, timeout=httpx.Timeout(120, connect=5))
    except httpx.TimeoutException:
        raise ProviderError(504, "provider_timeout", f"{provider_name} timed out. Run the prompt again.") from None
    except httpx.RequestError:
        message = (
            "Start Ollama and run the prompt again."
            if provider == Provider.OLLAMA
            else f"Could not connect to {provider_name}. Run the prompt again."
        )
        raise ProviderError(503, "provider_unavailable", message) from None

    if not response.is_success:
        raise provider_response_error(response, route, provider_name)

    try:
        result = response.json()
        if provider == Provider.OLLAMA:
            answer = result["message"]["content"]
        elif provider == Provider.GROQ:
            answer = result["choices"][0]["message"]["content"]
        else:
            parts = result["candidates"][0]["content"]["parts"]
            answer = "\n".join(part["text"] for part in parts if "text" in part and not part.get("thought"))
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        answer = None

    if not isinstance(answer, str) or not answer.strip():
        raise ProviderError(502, "no_answer", f"{provider_name} returned no answer. Try rephrasing the prompt.")
    return answer.strip()


def provider_response_error(response: httpx.Response, route: Route, provider_name: str) -> ProviderError:
    status = response.status_code
    if status == 429:
        return ProviderError(429, "rate_limit", f"{provider_name} reported a quota or rate limit. Check your provider quota.")
    if route.provider != Provider.OLLAMA:
        if status in (401, 403):
            return ProviderError(401, "key_rejected", f"Check your {provider_name} API key and model access.")
        if status == 400 and route.provider == Provider.GEMINI:
            try:
                details = response.json().get("error", {}).get("details", [])
                if any(item.get("reason") == "API_KEY_INVALID" for item in details):
                    return ProviderError(401, "key_rejected", "Check your Gemini API key and run the prompt again.")
            except (ValueError, AttributeError, TypeError):
                pass
    if status == 404:
        message = (
            f"Install the model with `ollama pull {route.model}` and try again."
            if route.provider == Provider.OLLAMA
            else f"{route.model} is unavailable on {provider_name}. Check model access."
        )
        return ProviderError(503, "model_unavailable", message)
    return ProviderError(502, "provider_error", f"{provider_name} could not answer this prompt. Try again or rephrase it.")

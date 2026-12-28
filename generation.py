import os
from urllib.parse import quote

import httpx

from routing.eligibility import Availability
from routing.types import Provider, Route


PROVIDER_NAMES = {Provider.OLLAMA: "Ollama", Provider.GROQ: "Groq", Provider.GEMINI: "Gemini"}


class ProviderError(Exception):
    def __init__(self, status: int, code: str, message: str, retry_after_seconds: int | None = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.retry_after_seconds = retry_after_seconds


def ollama_url() -> str:
    return os.environ.get("CORTEX_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")


def ollama_availability(model: str) -> Availability:
    try:
        response = httpx.get(f"{ollama_url()}/api/tags", timeout=2)
        if response.status_code == 429:
            return Availability.RATE_LIMIT
        response.raise_for_status()
        names = {entry["name"] for entry in response.json()["models"]}
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return Availability.PROVIDER_UNAVAILABLE
    model_name = model if ":" in model else f"{model}:latest"
    return Availability.AVAILABLE if model_name in names else Availability.MODEL_UNAVAILABLE


def generate_answer(
    route: Route, prompt: str, api_key: str | None, *, output_budget: int, context_window: int, timeout: float,
) -> str:
    provider = route.provider
    provider_name = PROVIDER_NAMES[provider]
    if provider != Provider.OLLAMA:
        api_key = (api_key or "").strip()
        if not api_key:
            raise ProviderError(401, "key_required", f"Enter your {provider_name} API key and run the prompt again.")
        if not api_key.isascii() or any(char.isspace() for char in api_key):
            raise ProviderError(401, "key_rejected", f"Check your {provider_name} API key and run the prompt again.")

    headers = {}
    messages = [{"role": "user", "content": prompt}]
    if provider == Provider.OLLAMA:
        url = f"{ollama_url()}/api/chat"
        payload = {
            "model": route.model, "messages": messages, "stream": False,
            "options": {"num_ctx": context_window, "num_predict": output_budget},
        }
    elif provider == Provider.GROQ:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}"}
        payload = {
            "model": route.model, "messages": messages, "reasoning_format": "hidden",
            "max_completion_tokens": output_budget,
        }
    else:
        model = quote(route.model, safe="")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers = {"x-goog-api-key": api_key}
        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"maxOutputTokens": output_budget},
        }

    try:
        response = httpx.post(url, headers=headers, json=payload, timeout=httpx.Timeout(timeout, connect=min(5, timeout)))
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
        retry_after = response.headers.get("retry-after", "")
        return ProviderError(
            429, "rate_limit", f"{provider_name} reported a quota or rate limit. Check your provider quota.",
            int(retry_after) if retry_after.isascii() and retry_after.isdecimal() and len(retry_after) <= 9 else None,
        )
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
    if status in (408, 500, 502, 503, 504):
        return ProviderError(502, "provider_error", f"{provider_name} is temporarily unable to answer.")
    return ProviderError(502, "provider_rejected", f"{provider_name} rejected the request. Try rephrasing the prompt.")

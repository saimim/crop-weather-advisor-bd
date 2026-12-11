"""One small client for every OpenAI-compatible chat API: OpenRouter, LM Studio, Ollama, or custom.

Only `requests` is needed. Switch providers in `.env` (LLM_PROVIDER) — no code changes.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

import requests

from .config import SETTINGS, Settings


class LLMError(RuntimeError):
    """Raised when no configured model could answer."""


@dataclass
class LLMResult:
    text: str
    model: str
    provider: str
    elapsed_s: float
    usage: dict = field(default_factory=dict)
    finish_reason: str | None = None

    @property
    def truncated(self) -> bool:
        """True when the model stopped because it hit max_tokens (finish_reason == "length")."""
        return (self.finish_reason or "").lower() in ("length", "max_tokens")


_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.S | re.I)


class LLMClient:
    def __init__(self, settings: Settings = SETTINGS) -> None:
        self.s = settings
        self.provider = settings.llm_provider

    # ------------------------------------------------------------------ config
    @property
    def base_url(self) -> str:
        return {
            "openrouter": self.s.openrouter_base_url,
            "lmstudio": self.s.lmstudio_base_url,
            "ollama": self.s.ollama_base_url,
            "openai_compatible": self.s.custom_base_url,
        }.get(self.provider, "").rstrip("/")

    @property
    def api_key(self) -> str:
        return {
            "openrouter": self.s.openrouter_api_key,
            "lmstudio": "lm-studio",
            "ollama": "ollama",
            "openai_compatible": self.s.custom_api_key,
        }.get(self.provider, "")

    @property
    def models(self) -> list[str]:
        if self.provider == "openrouter":
            return [self.s.openrouter_model, *self.s.openrouter_fallback_models]
        if self.provider == "lmstudio":
            return [self.s.lmstudio_model]
        if self.provider == "ollama":
            return [self.s.ollama_model]
        if self.provider == "openai_compatible":
            return [self.s.custom_model]
        return []

    def is_configured(self) -> tuple[bool, str]:
        if self.provider in ("", "none", "off", "offline"):
            return False, "LLM disabled (LLM_PROVIDER=none) — using rule-based answers"
        if self.provider not in ("openrouter", "lmstudio", "ollama", "openai_compatible"):
            return False, f"Unknown LLM_PROVIDER '{self.provider}'"
        if self.provider == "openrouter" and not self.api_key:
            return False, "OPENROUTER_API_KEY is empty — add it to .env (rule-based answers until then)"
        if self.provider == "openai_compatible" and not (self.base_url and self.models[0]):
            return False, "CUSTOM_BASE_URL / CUSTOM_MODEL missing"
        return True, "ok"

    def describe(self) -> str:
        ok, reason = self.is_configured()
        if not ok:
            return "Offline (rules only)"
        name = {"openrouter": "OpenRouter", "lmstudio": "LM Studio", "ollama": "Ollama"}.get(self.provider, "Custom API")
        return f"{name} · {self.models[0]}"

    def _headers(self) -> dict:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        if self.provider == "openrouter":
            h["HTTP-Referer"] = f"http://{self.s.app_host}:{self.s.app_port}"
            h["X-Title"] = "Crop & Weather Advisor"
        return h

    # ------------------------------------------------------------------ call
    def chat(
        self,
        messages: list[dict],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
    ) -> LLMResult:
        ok, reason = self.is_configured()
        if not ok:
            raise LLMError(reason)

        url = f"{self.base_url}/chat/completions"
        last_error = "no models configured"
        started = time.perf_counter()
        budget_s = 150  # stop retrying after this, so a web request never waits much longer than ~2.5 minutes
        for model in self.models:
            payload: dict = {
                "model": model,
                "messages": messages,
                "temperature": self.s.llm_temperature if temperature is None else temperature,
                "max_tokens": max_tokens or self.s.llm_max_tokens,
            }
            if self.provider == "openrouter":
                # Free reasoning models spend max_tokens on hidden "thinking" first; low effort leaves room
                # for the answer, and exclude keeps the thinking out of the reply.
                payload["reasoning"] = {"effort": "low", "exclude": True}
            use_json = json_mode and self.provider in ("openrouter", "openai_compatible")
            if use_json:
                payload["response_format"] = {"type": "json_object"}

            for attempt in range(4):
                t0 = time.perf_counter()
                try:
                    r = requests.post(url, headers=self._headers(), json=payload, timeout=self.s.llm_timeout)
                except requests.Timeout:
                    last_error = f"{model}: no answer within {self.s.llm_timeout}s (timeout)"
                    break
                except requests.ConnectionError as exc:
                    last_error = f"cannot reach {self.base_url} ({exc.__class__.__name__})"
                    if self.provider in ("lmstudio", "ollama"):
                        last_error += " — is the local server running?"
                    break

                if r.status_code == 200:
                    try:
                        data = r.json()
                    except ValueError:
                        last_error = f"{model}: invalid JSON response"
                        break
                    if "error" in data and not data.get("choices"):
                        last_error = f"{model}: {data['error']}"
                        break
                    text = self._extract_text(data)
                    try:
                        finish = data["choices"][0].get("finish_reason") or data["choices"][0].get("native_finish_reason")
                    except (KeyError, IndexError, TypeError, AttributeError):
                        finish = None
                    if not text:
                        # Empty content usually means a reasoning model used the whole budget on hidden
                        # thinking (finish_reason == "length"), or the router picked a model that failed.
                        # Retry with a larger budget; openrouter/free may also route to another model.
                        last_error = f"{model}: empty answer" + (
                            " (token budget used up by hidden reasoning)" if (finish or "").lower() == "length" else "")
                        if time.perf_counter() - started > budget_s:
                            break
                        payload["max_tokens"] = min(int(payload["max_tokens"]) * 2, 4096)
                        continue
                    return LLMResult(
                        text=text,
                        model=data.get("model", model),
                        provider=self.provider,
                        elapsed_s=round(time.perf_counter() - t0, 2),
                        usage=data.get("usage") or {},
                        finish_reason=finish,
                    )

                body = r.text[:300]
                if r.status_code in (401, 403):
                    raise LLMError(f"Authentication failed ({r.status_code}). Check your API key. {body}")
                if r.status_code == 402:
                    raise LLMError("OpenRouter says the account has no credit for this model (402). Use a ':free' model or openrouter/free.")
                if r.status_code == 400 and "response_format" in payload:
                    payload.pop("response_format")  # model does not support JSON mode
                    continue
                if r.status_code == 400 and payload.get("reasoning", {}).get("effort"):
                    payload["reasoning"] = {"exclude": True}  # model does not accept a reasoning effort
                    continue
                if r.status_code in (429, 500, 502, 503, 504):
                    last_error = f"{model}: HTTP {r.status_code} {body}"
                    if time.perf_counter() - started > budget_s:
                        break
                    time.sleep(2 * (attempt + 1))
                    continue
                last_error = f"{model}: HTTP {r.status_code} {body}"
                break
        raise LLMError(last_error)

    @staticmethod
    def _extract_text(data: dict) -> str:
        try:
            msg = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError):
            return ""
        content = msg.get("content") or ""
        if isinstance(content, list):  # some providers return content parts
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        return _THINK_RE.sub("", content).strip()

    def ping(self) -> LLMResult:
        return self.chat(
            [{"role": "user", "content": "Reply with exactly: OK (and then the same in Bangla)."}],
            max_tokens=400,
            temperature=0,
        )


CLIENT = LLMClient()

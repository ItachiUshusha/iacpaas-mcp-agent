"""OpenAI Responses API and local Ollama tool calling. No provider secrets in traces."""
from __future__ import annotations

import ipaddress
import json
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import httpx

from agent_core import AgentError, Call, Turn

MAX_MODEL_BYTES = 2_000_000
MAX_CONTEXT_BYTES = 1_000_000
MODEL_DIAGNOSTIC_DIR = Path(__file__).resolve().parent / "data/model-api-errors"


def is_local_model_host(hostname: str) -> bool:
    """Loopback and RFC1918/ULA hosts are a private model server, not a public one.

    This keeps plain HTTP acceptable for a LAN model such as LM Studio or Ollama
    without relaxing the HTTPS requirement for public providers.
    """
    if hostname in (None, "", "localhost"):
        return True
    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        return False
    # Link-local (169.254.0.0/16) includes cloud metadata endpoints, so it is
    # deliberately excluded even though it is technically a private range.
    return address.is_loopback or (address.is_private and not address.is_link_local)


async def save_model_failure(response, url, payload, headers):
    """Keep a small provider diagnostic locally, without prompts or auth headers."""
    hint = ""
    try:
        raw = bytearray()
        truncated = False
        async for chunk in response.aiter_bytes():
            remaining = 16_384 - len(raw)
            raw.extend(chunk[:remaining])
            if len(chunk) > remaining:
                truncated = True
                break
        try:
            data = json.loads(raw)
            body_format = "json"
        except ValueError:
            data = None
            body_format = "non_json" if raw else "empty"
        error = data.get("error", {}) if isinstance(data, dict) else {}
        if isinstance(error, str):
            error = {"message": error}
        if not isinstance(error, dict):
            error = {}
        metadata = error.get("metadata")
        details = {k: error[k] for k in ("code", "type", "param", "message") if isinstance(error.get(k), (str, int))}
        # Recognize standard transport errors without storing arbitrary plaintext
        # responses, which may echo prompts or credentials.
        if body_format == "non_json" and not truncated and bytes(raw).strip() == b"Invalid HTTP request received.":
            details = {"code": "invalid_http_request", "message": "Invalid HTTP request received."}
        if isinstance(data, dict):
            for key in ("code", "type", "message", "detail", "title"):
                if isinstance(data.get(key), (str, int)):
                    details.setdefault(key, data[key])
        if isinstance(metadata, dict):
            details.update({k: metadata[k] for k in ("provider_name", "raw", "limit_source") if isinstance(metadata.get(k), str)})
        if (urlsplit(url).hostname == "openrouter.ai" and response.status_code == 429
                and ("free-models-per-day" in str(details.get("message", ""))
                     or details.get("limit_source") == "openrouter_free_tier_per_day")):
            hint = " Исчерпан дневной лимит бесплатных моделей OpenRouter. Повторите после сброса лимита."
        secrets = [v for v in (headers or {}).values() if isinstance(v, str) and v]
        secrets += [v[7:] for v in secrets if v.startswith("Bearer ") and len(v) > 7]
        def clean(value):
            if isinstance(value, str):
                for secret in sorted(secrets, key=len, reverse=True):
                    value = value.replace(secret, "[REDACTED]")
                return value[:2000]
            return value
        report = {"host": urlsplit(url).hostname, "status": response.status_code,
                  "path": urlsplit(url).path,
                  "model": clean(payload.get("model")),
                  "max_output_tokens": payload.get("max_tokens", payload.get("max_output_tokens", payload.get("options", {}).get("num_predict"))),
                  "response": {
                      "format": body_format,
                      "captured_bytes": len(raw),
                      "truncated": truncated,
                      "headers": {name: clean(response.headers[name]) for name in
                                  ("content-type", "server", "cf-ray", "x-request-id", "retry-after", "x-ratelimit-reset")
                                  if name in response.headers},
                  },
                  "error": {k: clean(v) for k, v in details.items()}}
        MODEL_DIAGNOSTIC_DIR.mkdir(parents=True, exist_ok=True)
        file = MODEL_DIAGNOSTIC_DIR / ("model-error-" + uuid4().hex + ".json")
        with file.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
        return f"{hint} Локальная диагностика: {file.name}"
    except (OSError, httpx.HTTPError):
        return hint


async def post_json(client, url, payload, headers=None):
    body = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    if len(body) > MAX_CONTEXT_BYTES:
        raise AgentError("Контекст диалога превысил 1 МБ. Начните новый запуск с более узким вопросом.")
    try:
        async with client.stream("POST", url, content=body, headers={"Content-Type": "application/json", **(headers or {})}) as response:
            if response.status_code >= 300:
                diagnostic = await save_model_failure(response, url, payload, headers)
                raise AgentError(f"Модель: HTTP {response.status_code}. Провайдер отклонил запрос.{diagnostic}")
            chunks, size = [], 0
            async for chunk in response.aiter_bytes():
                size += len(chunk)
                if size > MAX_MODEL_BYTES:
                    raise AgentError("Ответ модели превысил 2 МБ.")
                chunks.append(chunk)
    except httpx.HTTPError:
        raise AgentError("Связь с провайдером модели прервалась. Диалог завершён.") from None
    try:
        result = json.loads(b"".join(chunks))
        if not isinstance(result, dict):
            raise ValueError
        return result
    except ValueError:
        raise AgentError("Провайдер модели вернул ответ в неожиданном формате. Диалог завершён.") from None


class OpenAIModel:
    def __init__(self, client, model, key, instructions, generation=None):
        self.client, self.model, self.key, self.instructions = client, model, key, instructions
        self.generation = generation
        self.history = []

    def add_user(self, text):
        self.history.append({"role": "user", "content": text})

    def add_assistant(self, text):
        self.history.append({"role": "assistant", "content": text})

    def add_result(self, call, result):
        self.history.append({"type": "function_call_output", "call_id": call.id,
                             "output": json.dumps(result, ensure_ascii=False, sort_keys=True)})

    async def step(self, tools):
        definitions = [{"type": "function", "name": t["name"], "description": t.get("description", ""),
                        "parameters": t["inputSchema"], "strict": False} for t in sorted(tools, key=lambda t: t['name'])]
        result = await post_json(self.client, "https://api.openai.com/v1/responses", {
            "model": self.model, "instructions": self.instructions, "input": self.history,
            "tools": definitions, "parallel_tool_calls": False, "store": False,
            "include": ["reasoning.encrypted_content"], "max_output_tokens": getattr(self.generation, "max_output_tokens", 4096),
        }, {"Authorization": f"Bearer {self.key}"})
        if result.get("status") != "completed" or not isinstance(result.get("output"), list):
            raise AgentError("Модель не завершила ответ. Проверьте лимит вывода и поддержку tool calling.")
        self.history.extend(result["output"])
        calls, text = [], []
        for item in result["output"]:
            if item.get("type") == "function_call":
                if not all(isinstance(item.get(k), str) for k in ("call_id", "name", "arguments")):
                    raise AgentError("Модель вернула некорректный function_call.")
                calls.append(Call(item["call_id"], item["name"], item["arguments"]))
            elif item.get("type") == "message":
                for part in item.get("content", []):
                    if part.get("type") == "output_text":
                        text.append(part["text"])
                    elif part.get("type") == "refusal":
                        text.append(part.get("refusal", "Модель отказалась выполнить запрос."))
        return Turn(calls, "\n".join(text))


class OllamaModel:
    def __init__(self, client, model, instructions, generation=None):
        self.client, self.model = client, model
        self.generation = generation
        self.history = [{"role": "system", "content": instructions}]

    def add_user(self, text):
        self.history.append({"role": "user", "content": text})

    def add_assistant(self, text):
        self.history.append({"role": "assistant", "content": text})

    def add_result(self, call, result):
        self.history.append({"role": "tool", "tool_name": call.name, "content": json.dumps(result, ensure_ascii=False, sort_keys=True)})

    async def step(self, tools):
        definitions = [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                        "parameters": t["inputSchema"]}} for t in sorted(tools, key=lambda t: t['name'])]
        result = await post_json(self.client, "http://127.0.0.1:11434/api/chat", {
            "model": self.model, "messages": self.history, "tools": definitions, "stream": False,
            "options": {"num_predict": getattr(self.generation, "max_output_tokens", 4096), **({"temperature": 0, "seed": self.generation.seed} if self.generation and self.generation.deterministic else {})},
        })
        message = result.get("message")
        if result.get("done") is not True or not isinstance(message, dict) or message.get("role") != "assistant":
            raise AgentError("Ollama вернула незавершённый или неожиданный ответ.")
        if result.get("done_reason") == "length":
            raise AgentError("Модель Ollama достигла лимита вывода. Итоговый ответ не завершён.")
        self.history.append(message)
        calls = []
        for i, item in enumerate(message.get("tool_calls") or []):
            function = item.get("function", {})
            if not isinstance(function.get("name"), str):
                raise AgentError("Ollama вернула некорректный вызов инструмента.")
            calls.append(Call(str(i), function["name"], function.get("arguments")))
        return Turn(calls, message.get("content") or "")


class CompatibleModel:
    """Chat completions with tool calling, e.g. free models on OpenRouter."""
    def __init__(self, client, model, key, instructions, base_url, generation=None):
        self.generation = generation
        if generation:
            generation.validate("compatible", model, base_url)
        parsed = urlsplit(base_url)
        if ((parsed.scheme != "https" and not (parsed.scheme == "http" and is_local_model_host(parsed.hostname)))
                or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment):
            raise AgentError("Адрес API должен быть HTTPS либо локальным HTTP (127.0.0.1 или приватная сеть), "
                             "без пароля и параметров в URL.")
        self.client, self.model, self.key = client, model, key
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.history = [{"role": "system", "content": instructions}]

    def add_user(self, text):
        self.history.append({"role": "user", "content": text})

    def add_assistant(self, text):
        self.history.append({"role": "assistant", "content": text})

    def add_result(self, call, result):
        self.history.append({"role": "tool", "tool_call_id": call.id,
                             "content": json.dumps(result, ensure_ascii=False, sort_keys=True)})

    async def step(self, tools):
        definitions = [{"type": "function", "function": {"name": t["name"],
            "description": t.get("description", ""), "parameters": t["inputSchema"]}} for t in sorted(tools, key=lambda t: t['name'])]
        payload = {"model": self.model, "messages": self.history, "tools": definitions,
                   "stream": False, "max_tokens": getattr(self.generation, "max_output_tokens", 4096)}
        is_openrouter = urlsplit(self.url).hostname == "openrouter.ai"
        if self.generation and self.generation.deterministic:
            payload.update(temperature=0, seed=self.generation.seed)
            # OpenRouter filters endpoints by supported parameters. Gemma's
            # Google AI Studio endpoint does not advertise parallel_tool_calls.
            if not is_openrouter:
                payload["parallel_tool_calls"] = False
        if is_openrouter:
            # Require tool support; never let automatic routing use a paid fallback.
            payload["provider"] = {"require_parameters": True, "max_price": {"prompt": 0, "completion": 0}}
            if not definitions and self.model in {"nvidia/nemotron-3.5-lightning:free", "nvidia/nemotron-3.5-lightning"}:
                payload["reasoning"] = {"effort": "none"}
            if self.generation and self.generation.deterministic:
                payload["provider"].update(only=[self.generation.model_provider], allow_fallbacks=False)
        result = await post_json(self.client, self.url, payload,
                                 {"Authorization": f"Bearer {self.key}"} if self.key else {})
        choices = result.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise AgentError("API модели не вернул choices. Проверьте поддержку Chat Completions.")
        choice = choices[0]
        message = choice.get("message")
        if choice.get("finish_reason") not in ("stop", "tool_calls") or not isinstance(message, dict) or message.get("role") != "assistant":
            raise AgentError("Модель не завершила ответ. Проверьте лимит вывода и поддержку инструментов.")
        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise AgentError("Модель вернула неожиданный формат текста.")
        raw_calls = message.get("tool_calls") or []
        if not isinstance(raw_calls, list):
            raise AgentError("Модель вернула некорректные tool_calls.")
        calls = []
        for item in raw_calls:
            if not isinstance(item, dict) or not isinstance(item.get("function"), dict):
                raise AgentError("Модель вернула некорректный вызов инструмента.")
            f = item["function"]
            if not all(isinstance(v, str) and v for v in (item.get("id"), f.get("name"))) or not isinstance(f.get("arguments"), str):
                raise AgentError("Модель вернула некорректные аргументы инструмента.")
            calls.append(Call(item["id"], f["name"], f["arguments"]))
        if len({c.id for c in calls}) != len(calls):
            raise AgentError("Модель вернула повторяющиеся ID вызовов.")
        # Preserve provider continuation fields, including reasoning_details.
        self.history.append(message)
        return Turn(calls, content or "")

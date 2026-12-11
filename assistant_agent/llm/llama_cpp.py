"""Local GGUF inference through the llama.cpp HTTP server."""

import json
from urllib.request import ProxyHandler, Request, build_opener

from assistant_agent.config import CHAT_REASONING_TOKENS, STRUCTURED_REASONING_TOKENS

from .qwen import GenerationError, check_output_budget


# Thinking-mode sampling from the Unsloth Qwen4-35B-A3B GGUF model card.
THINKING_SAMPLING = {
    "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0,
    "presence_penalty": 0.0, "repeat_penalty": 1.0,
}


class LlamaCppEngine:
    """Use llama-server's model, tokenizer, and grammar-constrained decoding."""

    def __init__(self, url: str, max_model_len: int):
        """Read the loaded model and cap the budget to the server's context."""
        self.url = url.rstrip("/")
        self.http = build_opener(ProxyHandler({}))
        props = self._request("/props", timeout=5)
        try:
            self.model_path = props["model_path"]
            self.model_limit = min(max_model_len, int(props["default_generation_settings"]["n_ctx"]))
        except (KeyError, TypeError, ValueError) as error:
            raise GenerationError("llama-server did not report a loaded model and context size.") from error

    def _request(self, path: str, payload: dict | None = None, *, timeout: int = 3600) -> dict:
        """Call the server directly and surface transport failures as inference errors."""
        request = Request(
            self.url + path, data=None if payload is None else json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with self.http.open(request, timeout=timeout) as response:
                result = json.load(response)
        except (OSError, ValueError) as error:
            raise GenerationError(f"llama-server request {path} failed. Check the server terminal.") from error
        if not isinstance(result, dict):
            raise GenerationError(f"llama-server returned an invalid response for {path}.")
        return result

    def complete(
        self, messages: list[dict[str, str]], max_tokens: int, schema: dict | None,
    ) -> tuple[str, str] | None:
        """Count the rendered prompt and request bounded reasoning plus a final answer."""
        reasoning_tokens = CHAT_REASONING_TOKENS if schema is None else STRUCTURED_REASONING_TOKENS
        output_budget = max_tokens + reasoning_tokens
        check_output_budget(output_budget, self.model_limit)
        payload = {
            **THINKING_SAMPLING,
            "messages": messages,
            "reasoning_effort": "high",
            "reasoning_format": "deepseek",
            "chat_template_kwargs": {"enable_thinking": True},
            "reasoning_budget_tokens": reasoning_tokens,
            "max_tokens": output_budget,
        }
        if schema is not None:
            payload["json_schema"] = schema
            # Graph decisions select an operation or records; sampling added avoidable variance.
            payload["temperature"] = 0

        count = self._request("/v1/chat/completions/input_tokens", payload, timeout=5).get("input_tokens")
        if not isinstance(count, int) or count <= 0:
            raise GenerationError("llama-server did not return the chat token count.")
        if count + output_budget > self.model_limit:
            return None

        result = self._request("/v1/chat/completions", payload)
        try:
            choice = result["choices"][0]
            text = choice["message"]["content"]
            finish_reason = choice["finish_reason"]
        except (KeyError, IndexError, TypeError) as error:
            raise GenerationError("llama-server returned an invalid chat completion.") from error
        if not isinstance(text, str) or finish_reason not in ("stop", "length"):
            raise GenerationError("llama-server did not finish a usable response.")
        return text, finish_reason

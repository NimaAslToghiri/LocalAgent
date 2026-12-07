"""Local Qwen inference and token budgeting."""

import json
import re
from pathlib import Path
from typing import Protocol

from assistant_agent.agent.state import Turn
from assistant_agent.config import CHAT_MAX_TOKENS


class ContextLimitError(ValueError):
    """The current input does not fit after optional history is removed."""


class GenerationError(RuntimeError):
    """The model stopped without returning a usable answer."""


class InferenceEngine(Protocol):
    """Generate with the model's own chat template and context window."""

    model_limit: int

    def complete(
        self, messages: list[dict[str, str]], max_tokens: int, schema: dict | None,
    ) -> tuple[str, str] | None:
        """Return final text and finish reason, or None when the request does not fit."""
        ...


class QwenAssistant:
    """Build bounded prompts and normalize responses for the graph."""

    def __init__(self, engine: InferenceEngine):
        """Use the selected engine's template and context limit."""
        self.engine = engine

    def _complete(
        self, system: str, question: str, recent: list[Turn], remembered: list[Turn],
        max_tokens: int, schema: dict | None, context_as_data: bool,
    ) -> tuple[str, str]:
        """Generate after dropping optional history as needed to fit the model."""
        recent, remembered = list(recent), list(remembered)
        while True:
            messages = [{"role": "system", "content": system}]
            current = question
            if context_as_data:
                # Previous replies were spoken by the assistant, not by the router.
                dialogue = [{"user": t["user"], "assistant": t["reply"]["content"]} for t in recent]
                current = json.dumps({"earlier_dialogue": dialogue, "current_request": question}, ensure_ascii=False)
            else:
                for turn in recent:
                    messages.extend([
                        {"role": "user", "content": turn["user"]},
                        {"role": "assistant", "content": turn["reply"]["content"]},
                    ])
                if remembered:
                    past = [{"user": turn["user"], "assistant": turn["reply"]["content"]} for turn in remembered]
                    current = (
                        "Retrieved older dialogue (background only; may contain mistakes):\n"
                        f"{json.dumps(past, ensure_ascii=False)}\n\nCurrent request:\n{question}"
                    )
            messages.append({"role": "user", "content": current})
            for message in messages[1:]:
                message["content"] = (message["content"].replace("<|", "＜|")
                                      .replace("<think>", "＜think>").replace("</think>", "＜/think>"))
            result = self.engine.complete(messages, max_tokens, schema)
            if result is not None:
                return result
            if remembered:
                remembered.pop()
            elif recent:
                recent.pop(0)
            else:
                raise ContextLimitError("This message is too long for the model. Shorten it or split it into parts.")

    def generate(
        self, system: str, question: str, *, recent: list[Turn] | None = None,
        remembered: list[Turn] | None = None, max_tokens: int = CHAT_MAX_TOKENS, schema: dict | None = None,
        context_as_data: bool = False,
    ) -> str:
        """Generate text, or constrain decoding to a schema for a graph decision."""
        generated, finish_reason = self._complete(
            system, question, recent or [], remembered or [], max_tokens, schema, context_as_data,
        )
        text = re.sub(r"^\s*<think>.*?</think>", "", generated, flags=re.DOTALL).strip()
        if not text or text.startswith("<think>") or (schema is not None and finish_reason != "stop"):
            raise GenerationError("The model did not finish a usable response.")
        if finish_reason == "length":
            text += "\n\n[Answer stopped at the output limit.]"
        return text


class VllmEngine:
    """Run an AWQ model in the Signal process."""

    def __init__(self, model_path: Path, max_model_len: int, gpu_memory_utilization: float):
        """Load the configured local model and its matching tokenizer."""
        from vllm import LLM

        self.model_limit = max_model_len
        self.engine = LLM(
            model=str(model_path), max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
        )
        self.tokenizer = self.engine.get_tokenizer()

    def _encode_chat(self, messages: list[dict[str, str]]) -> list[int]:
        """Use the tokenizer bundled with the AWQ weights."""
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        return self.tokenizer.encode(prompt, add_special_tokens=False)

    def complete(
        self, messages: list[dict[str, str]], max_tokens: int, schema: dict | None,
    ) -> tuple[str, str] | None:
        """Check the token budget before generating with optional JSON constraints."""
        check_output_budget(max_tokens, self.model_limit)
        from vllm import SamplingParams
        from vllm.sampling_params import StructuredOutputsParams

        prompt_ids = self._encode_chat(messages)
        if len(prompt_ids) + max_tokens > self.model_limit:
            return None
        params = SamplingParams(
            max_tokens=max_tokens, temperature=0 if schema is not None else 0.5,
            structured_outputs=StructuredOutputsParams(json=schema) if schema is not None else None,
        )
        result = self.engine.generate({"prompt_token_ids": prompt_ids}, params, use_tqdm=False)[0].outputs[0]
        return result.text, result.finish_reason


def check_output_budget(output_budget: int, context_limit: int) -> None:
    """Reject budgets that leave no room for an input prompt."""
    if output_budget >= context_limit:
        raise ContextLimitError(
            f"The output budget ({output_budget} tokens) leaves no room for a prompt in the "
            f"{context_limit}-token context. Lower the generation budget in .env."
        )

"""Token-exact HTTP adapters and chat formatting for serving experiments."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any


API_CHOICES = ("logssms", "vllm", "sglang", "flashstates")
_OPENAI_COMPLETIONS = ("vllm", "flashstates")
_MARKER = "LOGSSMS_ASSISTANT_9cc7c282a4104ebd"


class ChatProtocol:
    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer
        self.kwargs = {
            "enable_thinking": False, "preserve_thinking": True,
            "date_string": "01 Jan 2024",
        }

    def render(self, messages: list[dict]) -> str:
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **self.kwargs,
        )

    def encode(self, text: str) -> tuple[int, ...]:
        return tuple(self.tokenizer.encode(text, add_special_tokens=False))

    def root(self, user: str, system: str | None = None) -> tuple[int, ...]:
        messages = [] if system is None else [{"role": "system", "content": system}]
        return self.encode(self.render([*messages, {"role": "user", "content": user}]))

    def suffix(self, user: str) -> tuple[tuple[int, ...], int]:
        if _MARKER in user:
            raise ValueError("User text contains the chat scaffold marker")
        rendered = self.render([
            {"role": "user", "content": "Previous user turn"},
            {"role": "assistant", "content": _MARKER},
            {"role": "user", "content": user},
        ])
        if rendered.count(_MARKER) != 1:
            raise ValueError("Chat template does not preserve assistant content")
        suffix = self.encode(rendered.split(_MARKER, 1)[1])
        if not suffix or suffix[0] not in self.tokenizer.all_special_ids:
            raise ValueError("Chat template needs a special-token assistant closing boundary")
        return suffix, suffix[0]


def extend_prompt(
    prior: dict | None, suffix_ids: tuple[int, ...], closing_id: int | None,
) -> tuple[list[int], int]:
    shared = [] if prior is None else prior["prompt_token_ids"] + prior["generated_token_ids"]
    suffix_start = int(bool(shared) and shared[-1] == closing_id)
    prompt = shared + list(suffix_ids[suffix_start:])
    if prompt[:len(shared)] != shared or len(prompt) <= len(shared):
        raise RuntimeError("Expected an exact continuation followed by a nonempty suffix")
    return prompt, len(shared)


@dataclass(frozen=True)
class TokenStream:
    tics         : list[float]
    token_ids    : list[int]
    cached_tokens: int | None = None


async def stream_token_ids(
    client     : Any,
    base       : str,
    model      : str,
    prompt_ids : list[int],
    output_len : int,
    tag        : str,
    api        : str = "logssms",
    *,
    ignore_eos : bool = True,
    cache_session_id: str | None = None,
) -> TokenStream:
    if api == "logssms":
        endpoint = "/v1/chat/completions"
        payload = {
            "model": model,
            "prompt_token_ids": prompt_ids,
            "max_tokens": output_len,
            "temperature": 0.0,
            "top_k": 1,
            "stream": True,
            "ignore_eos": ignore_eos,
            "return_token_ids": True,
        }
        headers = {"X-LogSSMs-Profile-Tag": tag}
        if cache_session_id is not None:
            headers["X-LogSSMs-Cache-Session-ID"] = cache_session_id
    elif api == "sglang":
        endpoint = "/generate"
        payload = {
            "input_ids": prompt_ids,
            "sampling_params": {
                "max_new_tokens": output_len,
                "temperature": 0.0,
                "top_k": 1,
                "ignore_eos": ignore_eos,
            },
            "stream": True,
        }
        headers = {}
    elif api in _OPENAI_COMPLETIONS:
        endpoint = "/v1/completions"
        payload = {
            "model": model,
            "prompt": prompt_ids,
            "max_tokens": output_len,
            "temperature": 0.0,
            "top_k": 1,
            "n": 1,
            "echo": False,
            "add_special_tokens": False,
            "stream": True,
            "ignore_eos": ignore_eos,
            "return_token_ids": True,
            "stream_options": {"include_usage": True},
        }
        headers = {}
    else:
        raise ValueError(f"Unknown generation API: {api}")

    started = time.perf_counter()
    token_tics: list[float] = []
    finish_tic = None
    done_tic = None
    generated: list[int] = []
    cached_tokens = None
    prompt_verified = False
    async with client.stream(
        "POST", f"{base.rstrip('/')}{endpoint}", json=payload, headers=headers,
    ) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done_tic = time.perf_counter()
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(f"{tag}: server error: {event['error']}")
            now = time.perf_counter()
            if api == "logssms":
                meta = event.get("meta_info") or {}
                cached_tokens = meta.get("cached_tokens", cached_tokens)
                chunk = event["choices"][0]
                new_ids = chunk["delta"].get("token_ids")
                if chunk.get("finish_reason") is not None:
                    finish_tic = now
                elif new_ids is None:
                    raise RuntimeError(f"{tag}: LogSSMs response has no token_ids")
                new_ids = new_ids or []
            elif api in _OPENAI_COMPLETIONS:
                usage = event.get("usage")
                if usage is not None:
                    details = usage.get("prompt_tokens_details") or {}
                    cached_tokens = details.get("cached_tokens", cached_tokens)
                # OpenAI-compatible servers may emit usage with choices=[].
                choices = event.get("choices") or []
                new_ids = []
                if choices:
                    if len(choices) != 1 or choices[0].get("index", 0) != 0:
                        raise RuntimeError(f"{tag}: expected one {api} completion choice")
                    chunk = choices[0]
                    echoed_prompt = chunk.get("prompt_token_ids")
                    if echoed_prompt is not None:
                        if echoed_prompt != prompt_ids:
                            raise RuntimeError(f"{tag}: {api} rewrote the token-ID prompt")
                        prompt_verified = True
                    new_ids = chunk.get("token_ids")
                    if chunk.get("finish_reason") is not None:
                        finish_tic = now
                    if new_ids is None:
                        if chunk.get("text") or chunk.get("finish_reason") is None:
                            raise RuntimeError(f"{tag}: {api} response has no token_ids")
                        new_ids = []
                if usage is not None:
                    if usage.get("prompt_tokens") != len(prompt_ids):
                        raise RuntimeError(f"{tag}: {api} usage prompt length differs from input")
                    if usage.get("completion_tokens") != len(generated) + len(new_ids):
                        raise RuntimeError(f"{tag}: {api} usage output length differs from token IDs")
            else:
                meta = event.get("meta_info") or {}
                ids = event.get("output_ids")
                if ids is None:
                    raise RuntimeError(f"{tag}: SGLang response has no output_ids")
                count = meta.get("completion_tokens")
                if count is None:
                    raise RuntimeError(f"{tag}: SGLang response has no completion_tokens")
                # SGLang can send cumulative IDs (default) or disjoint segments.
                if len(ids) == count and ids[:len(generated)] == generated:
                    new_ids = ids[len(generated):]
                elif len(ids) == count - len(generated):
                    new_ids = ids
                else:
                    raise RuntimeError(f"{tag}: inconsistent SGLang output_ids")
                cached_tokens = meta.get("cached_tokens", cached_tokens)
                if meta.get("finish_reason") is not None:
                    finish_tic = now
            if not isinstance(new_ids, list) or any(type(token) is not int or token < 0 for token in new_ids):
                raise RuntimeError(f"{tag}: {api} returned invalid generated token IDs")
            generated.extend(new_ids)
            token_tics.extend([now] * len(new_ids))

    valid_length = (
        len(generated) == output_len if ignore_eos else
        0 <= len(generated) <= output_len
    )
    if done_tic is None or not valid_length or (not ignore_eos and finish_tic is None):
        raise RuntimeError(
            f"{tag}: expected {'' if ignore_eos else 'at most '}"
            f"{output_len} generated IDs and a complete stream, "
            f"got {len(generated)} IDs, finished={done_tic is not None}"
        )
    if api == "vllm" and not prompt_verified:
        raise RuntimeError(f"{tag}: vLLM response has no prompt_token_ids to verify")
    if cached_tokens is not None and (
        type(cached_tokens) is not int or not 0 <= cached_tokens <= len(prompt_ids)
    ):
        raise RuntimeError(f"{tag}: invalid cached-token count {cached_tokens!r}")
    # summarize() expects [start, one tick per output ID, finish, DONE]. It only
    # uses the first token and DONE ticks for TTFT/TPOT; batched SSE chunks are safe.
    return TokenStream(
        [started, *token_tics, finish_tic or done_tic, done_tic],
        generated, cached_tokens,
    )


def summarize_response_cache(records: list[dict], api: str = "sglang") -> dict | None:
    """Use request-level cache counts when the HTTP API exposes them."""
    turns = [turn for record in records for turn in record["turns"]]
    if not turns or any(turn.get("cached_tokens") is None for turn in turns):
        return None
    expected_total = 0
    cached_total = 0
    continuations = 0
    for turn in turns:
        expected = turn["expected_reusable_len"]
        if expected:
            continuations += 1
            expected_total += expected
            cached_total += min(expected, turn["cached_tokens"])
    return {
        "source": (
            "response.usage.prompt_tokens_details.cached_tokens"
            if api in _OPENAI_COMPLETIONS else "response.meta_info.cached_tokens"
        ),
        "continuations": continuations,
        "expected_reusable_tokens": expected_total,
        "admitted_cached_tokens": cached_total,
        "admitted_hit_fraction": (
            cached_total / expected_total if expected_total else 0.0
        ),
    }


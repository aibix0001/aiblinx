"""Async wrapper over any OpenAI-compatible chat + embeddings endpoint.

Works with Ollama, vLLM, LocalAI, llama.cpp's server, or a hosted provider — the
endpoint and credentials come from ``LLM_BASE_URL`` / ``LLM_TOKEN``, so switching
providers is a config change, not a code change. A small semaphore caps in-flight
requests (throughput protection, e.g. not thrashing a single GPU); quota
backoff for hosted providers is the SDK's retry on 429/5xx (``LLM_MAX_RETRIES``).

Chat and embedding use separate client instances so the two can point at
different endpoints (``LLM_EMBED_BASE_URL``). When that var is unset, the embed
client falls back to ``LLM_BASE_URL``. ``LLM_EMBED_TOKEN`` gives it its own key;
unset, it sends ``LLM_TOKEN``.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from typing import Any

import httpx
from openai import AsyncOpenAI

from ..config import Settings, get_settings


class LLMClient:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._sem = asyncio.Semaphore(self.settings.llm_concurrency)
        # Two clients so chat and embed can point at different endpoints
        # (e.g. a vLLM serving chat on one port, an embedding model on another).
        # The SDK retries 429 and 5xx with exponential backoff and honours
        # Retry-After, which is what hosted free tiers need.
        limits = {
            "timeout": self.settings.llm_timeout_s,
            "max_retries": self.settings.llm_max_retries,
        }
        self._chat_client = AsyncOpenAI(
            base_url=self.settings.llm_base_url,
            # SDK requires a non-empty key; a local Ollama ignores it, and hosted
            # endpoints 401 clearly if LLM_TOKEN was left unset.
            api_key=self.settings.llm_token or "unset",
            **limits,
        )
        self._embed_client = AsyncOpenAI(
            base_url=self.settings.llm_embed_base_url or self.settings.llm_base_url,
            api_key=self.settings.llm_embed_token or self.settings.llm_token or "unset",
            **limits,
        )

    async def embed_query(self, text: str) -> list[float]:
        """The vector of a search query, to compare with stored pages: with
        the model's query instruction in front (``LLM_EMBED_QUERY_PREFIX``),
        and as ``query`` where the endpoint tells queries from passages."""
        input_type = "query" if self.settings.llm_embed_input_type == "passage" else None
        prefixed = self.settings.llm_embed_query_prefix + text
        return (await self.embed([prefixed], input_type=input_type))[0]

    async def embed(self, texts: Sequence[str], input_type: str | None = None) -> list[list[float]]:
        if not texts:
            return []
        # NVIDIA NeMo Retriever embedders require input_type (+ truncate); plain
        # OpenAI / Ollama embedders reject them, so only send when configured.
        kwargs: dict[str, Any] = {}
        input_type = input_type or self.settings.llm_embed_input_type
        if input_type:
            kwargs["extra_body"] = {"input_type": input_type, "truncate": "END"}
        async with self._sem:
            try:
                resp = await self._embed_client.embeddings.create(
                    model=self.settings.llm_embed_model,
                    input=list(texts),
                    **kwargs,
                )
                return [item.embedding for item in resp.data]
            except AttributeError:
                # llama.cpp's native server returns a bare JSON array
                # [{ "index": 0, "embedding": [[...]] }] rather than OpenAI's
                # { "data": [{ "embedding": [...] }] }.  Fall back to a raw
                # HTTP call and unwrap the extra nesting layer.
                embed_url = str(self._embed_client.base_url) + "/embeddings"
                # httpx defaults to a 5 s timeout: a 25-page batch outlasts it
                async with httpx.AsyncClient(timeout=self.settings.llm_timeout_s) as http:
                    raw = await http.post(
                        embed_url,
                        json={
                            "model": self.settings.llm_embed_model,
                            "input": list(texts),
                            **kwargs.get("extra_body", {}),
                        },
                    )
                    raw.raise_for_status()
                    items = raw.json()
                    return [item["embedding"][0] for item in items]

    async def chat(self, messages: list[dict[str, str]], **kwargs: object) -> str:
        async with self._sem:
            resp = await self._chat_client.chat.completions.create(
                model=self.settings.llm_chat_model,
                messages=messages,  # type: ignore[arg-type]
                **kwargs,
            )
        return resp.choices[0].message.content or ""

    async def chat_stream(
        self, messages: list[dict[str, Any]], **kwargs: object
    ) -> AsyncIterator[tuple[str, Any]]:
        """Stream a reply: yields ``("text", piece)`` as it arrives, then
        ``("tool_calls", [{"id", "name", "arguments"}])`` when the model asks
        for tools. An error from the endpoint is raised before anything is
        yielded."""
        async with self._sem:
            stream = await self._chat_client.chat.completions.create(
                model=self.settings.llm_chat_model,
                messages=messages,  # type: ignore[arg-type]
                stream=True,
                **kwargs,
            )
            calls: dict[int, dict[str, str]] = {}
            async for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    yield "text", delta.content
                for part in delta.tool_calls or []:
                    call = calls.setdefault(part.index, {"id": "", "name": "", "arguments": ""})
                    call["id"] = part.id or call["id"]
                    if part.function:
                        call["name"] += part.function.name or ""
                        call["arguments"] += part.function.arguments or ""
            if calls:
                yield "tool_calls", [calls[i] for i in sorted(calls)]

    async def aclose(self) -> None:
        await self._chat_client.close()
        await self._embed_client.close()

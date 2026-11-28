"""memory-alpha client — the reader chat's long-term memory.

memory-alpha is an MCP server (streamable HTTP). ``READER_MEMORY_URL`` names
its endpoint together with the project the reader's memories live in, e.g.
``http://memory-alpha:8765/mcp?project=aiblinx-reader&agent=aiblinx-reader-chat``.
Each call opens its own connection: calls are few (one recall per chat
message, a write on request or on save) and take well under a second.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

from mcp import Client

from ..config import Settings, get_settings

TIMEOUT_S = 15.0


class MemoryUnavailable(Exception):
    """memory-alpha could not be reached, or refused the call."""


class MemoryClient:
    def __init__(self, settings: Settings | None = None) -> None:
        self.url = (settings or get_settings()).reader_memory_url

    async def _call(self, tool: str, arguments: dict[str, Any]) -> dict:
        async def call() -> Any:
            async with Client(self.url) as client:
                return await client.call_tool(tool, arguments)

        try:
            result = await asyncio.wait_for(call(), TIMEOUT_S)
        except Exception as exc:  # noqa: BLE001 - any transport fault is the same to callers
            raise MemoryUnavailable(f"{tool}: {type(exc).__name__}") from exc
        text = result.content[0].text if result.content else ""
        if result.is_error:
            raise MemoryUnavailable(f"{tool}: {text[:200]}")
        try:
            return json.loads(text)
        except ValueError as exc:
            raise MemoryUnavailable(f"{tool}: not JSON") from exc

    async def search(self, query: str, limit: int) -> list[dict]:
        """The memories that best match ``query``: ``{memory, created_at}``
        each, the best first."""
        data = await self._call("search_memory", {"query": query, "limit": limit})
        return [
            {"memory": hit["memory"], "created_at": hit.get("created_at") or ""}
            for hit in (data.get("results") or {}).get("results", [])
            if hit.get("memory")
        ]

    async def add(self, content: str, memory_class: str, tags: list[str]) -> str:
        """Store ``content`` verbatim; its memory id."""
        data = await self._call(
            "add_memory", {"content": content, "memory_class": memory_class, "tags": tags}
        )
        results = (data.get("result") or {}).get("results") or []
        if not data.get("stored") or not results:
            raise MemoryUnavailable(f"add_memory: not stored ({data.get('reason', '')})")
        return results[0]["id"]

    async def update(self, memory_id: str, content: str) -> None:
        """Replace a stored memory's text."""
        data = await self._call("update_memory", {"memory_id": memory_id, "content": content})
        if not data.get("updated"):
            raise MemoryUnavailable(f"update_memory: not updated ({data.get('reason', '')})")

    async def delete(self, memory_id: str) -> None:
        """Delete a stored memory; one already gone counts as deleted."""
        data = await self._call("delete_memory", {"memory_id": memory_id})
        if not data.get("deleted") and data.get("reason") != "memory not found":
            raise MemoryUnavailable(f"delete_memory: not deleted ({data.get('reason', '')})")

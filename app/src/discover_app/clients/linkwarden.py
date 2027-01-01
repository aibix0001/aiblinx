"""Linkwarden client: poll for saved links + write saves back.

Linkwarden has no webhook, so new saves are detected by polling and diffing
against the last-seen id. The list endpoint has no date params — any date
filtering must be done client-side. Pages are newest-first; passing the last
id of a page as ``cursor`` returns the next (older) page, so the full history
is reached by walking cursors until an empty page (see ingest_links).

Write contract (verified against the installed version, 2026-07-27):
``POST /links`` accepts ``{"url", "name", "collection": {"id": N}, "tags":
[{"name": ...}]}`` — the collection MUST be addressed by id (a mismatched name
silently creates a duplicate collection), and tags are created on the fly by
name. Tag replacement needs the full-object PUT: fetch the link,
mutate ``tags``, PUT the whole object back — a partial PUT body returns 400.
"""

from __future__ import annotations

from typing import Any

import httpx

from ..config import Settings, get_settings


class LinkwardenClient:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._client = httpx.AsyncClient(
            base_url=self.settings.linkwarden_base_url.rstrip("/") + "/api/v1",
            headers={"Authorization": f"Bearer {self.settings.linkwarden_token}"},
            timeout=30.0,
        )

    async def fetch_links(self, cursor: int | None = None) -> list[dict[str, Any]]:
        if not self.settings.linkwarden_token:
            return []
        params: dict[str, Any] = {}
        if cursor is not None:
            params["cursor"] = cursor
        resp = await self._client.get("/links", params=params)
        resp.raise_for_status()
        data = resp.json()
        # Linkwarden wraps list payloads as {"response": [...]}.
        if isinstance(data, dict):
            return data.get("response", [])
        return data  # type: ignore[return-value]

    async def create_link(
        self, url: str, name: str, collection_id: int, tags: list[str] | None = None
    ) -> dict[str, Any]:
        """Create a link ("+" capture). Collection is addressed by id — invariant."""
        payload = {
            "url": url,
            "name": name or "",
            "collection": {"id": int(collection_id)},
            "tags": [{"name": t} for t in (tags or [])],
        }
        resp = await self._client.post("/links", json=payload)
        resp.raise_for_status()
        data = resp.json()
        return data.get("response", data) if isinstance(data, dict) else data

    async def find_or_create_collection(self, name: str) -> int:
        """Id of the top-level collection called ``name``, created if missing."""
        resp = await self._client.get("/collections")
        resp.raise_for_status()
        data = resp.json()
        for collection in data.get("response", []) if isinstance(data, dict) else data:
            if collection.get("name") == name and not collection.get("parentId"):
                return int(collection["id"])
        resp = await self._client.post("/collections", json={"name": name})
        resp.raise_for_status()
        data = resp.json()
        return int((data.get("response", data) if isinstance(data, dict) else data)["id"])

    async def get_link(self, link_id: int) -> dict[str, Any]:
        resp = await self._client.get(f"/links/{link_id}")
        resp.raise_for_status()
        data = resp.json()
        return data.get("response", data) if isinstance(data, dict) else data

    async def update_link(self, link: dict[str, Any]) -> dict[str, Any]:
        """PUT the full link object back (partial bodies are rejected with 400).

        Callers fetch via get_link, mutate (typically ``tags``), and pass the
        whole object here — the verified tag-replacement contract.
        """
        resp = await self._client.put(f"/links/{link['id']}", json=link)
        resp.raise_for_status()
        data = resp.json()
        return data.get("response", data) if isinstance(data, dict) else data

    async def delete_link(self, link_id: int) -> None:
        """Delete a link with its archives; one that is already gone counts as
        deleted. Linkwarden answers a missing link with 401 "Collection is not
        accessible." (a bad token says "You must be logged in.")."""
        resp = await self._client.delete(f"/links/{int(link_id)}")
        if resp.status_code == 404 or (
            resp.status_code == 401 and _message(resp) == "Collection is not accessible."
        ):
            return
        resp.raise_for_status()

    async def upload_pdf(self, link_id: int, data: bytes, filename: str) -> None:
        """Put ``data`` into the link's PDF slot (``format=2``). A link has one
        PDF: this replaces the page PDF Linkwarden made, and the preservation
        worker leaves an uploaded one alone."""
        resp = await self._client.post(
            f"/archives/{int(link_id)}",
            params={"format": 2},
            files={"file": (filename, data, "application/pdf")},
            timeout=60.0,
        )
        resp.raise_for_status()

    async def upload_preview(self, link_id: int, data: bytes) -> None:
        """Set the link's preview picture from a JPEG (``preview=true``);
        Linkwarden scales it down itself."""
        resp = await self._client.post(
            f"/archives/{int(link_id)}",
            params={"format": 1, "preview": "true"},
            files={"file": ("preview.jpg", data, "image/jpeg")},
            timeout=60.0,
        )
        resp.raise_for_status()

    async def download_archive(self, link_id: int, fmt: int) -> bytes:
        """One preserved file of the link (0 PNG / 1 JPEG screenshot, 2 PDF,
        3 the readable copy as JSON: Readability's ``content`` HTML and more)."""
        resp = await self._client.get(f"/archives/{int(link_id)}", params={"format": fmt})
        resp.raise_for_status()
        return resp.content

    async def aclose(self) -> None:
        await self._client.aclose()


def _message(resp: httpx.Response) -> str | None:
    """Linkwarden's ``{"response": "..."}`` error text, if that is the body."""
    try:
        data = resp.json()
    except ValueError:
        return None
    return data.get("response") if isinstance(data, dict) else None

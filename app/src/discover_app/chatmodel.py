"""The reader chat's model, picked on the setup page.

The pick is any model the configured endpoint (``LLM_BASE_URL``) offers and
is kept in the ``meta`` table. It serves the reader chat only: ranking,
translation and the page checks stay on ``LLM_CHAT_MODEL``, which also
answers the chat while nothing is picked.
"""

from __future__ import annotations

import asyncio

from pydantic import BaseModel, Field

from .chat import Chat, ChatTurn
from .clients.llm import LLMClient
from .config import Settings
from .db import connection, get_meta, set_meta

_KEY = "reader_chat_model"
TRY_TIMEOUT_S = 60.0


class ChatModel(BaseModel):
    model: str = Field(max_length=200)  # empty: back to LLM_CHAT_MODEL


def load(settings: Settings) -> str:
    """The picked model, empty when there is none."""
    with connection(settings) as conn:
        return get_meta(conn, _KEY) or ""


def store(settings: Settings, model: str) -> None:
    with connection(settings) as conn:
        set_meta(conn, _KEY, model)


def chat_settings(settings: Settings, model: str) -> Settings:
    """Settings for an ``LLMClient`` that talks to ``model`` (empty: the
    default one)."""
    return settings.model_copy(update={"llm_chat_model": model}) if model else settings


async def answers(llm: LLMClient) -> bool:
    """Whether the model answers a short message sent the way the chat sends
    its own. An endpoint may list models it does not run. Raises what the
    call raises, ``TimeoutError`` after ``TRY_TIMEOUT_S``."""
    ask = ChatTurn(role="user", content="Reply with the word OK.")
    async with asyncio.timeout(TRY_TIMEOUT_S):
        events = [e async for e in Chat(llm, None, "This is a connection test.", [ask]).run()]
    return any(e["text"].strip() for e in events)

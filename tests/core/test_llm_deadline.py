"""One model call has a hard total deadline, even when the provider keeps trickling bytes.

SDK timeouts bound each network read, not the whole call: a server that sends a byte every so
often never trips them. In a live run an OpenRouter fallback took 420 s with a 60 s timeout.
These tests use a local server that behaves like that, so no network or key is needed.
"""

import asyncio
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from tenant_copilot.core import llm as llm_module
from tenant_copilot.core.config import Settings
from tenant_copilot.core.llm import DeadlineChatOpenAI, LLMStack, build_llm_stack

ENV_NAMES = (
    "GOOGLE_API_KEY",
    "MODEL_NAME",
    "EMBEDDING_MODEL",
    "MISTRAL_API_KEY",
    "MISTRAL_MODEL_NAME",
    "OPENROUTER_API_KEY",
    "OPENROUTER_MODEL_NAME",
    "LLM_MAX_RETRIES",
    "LLM_TIMEOUT_SECONDS",
    "LANGSMITH_TRACING",
)
TRICKLE_SECONDS = 4.0


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    yield


def make_settings(**overrides: Any) -> Settings:
    data: dict[str, Any] = {
        "google_api_key": "g-key",
        "model_name": "gemini-test",
        "embedding_model": "embed-test",
    } | overrides
    return Settings(_env_file=None, **data)


@asynccontextmanager
async def trickling_server() -> AsyncIterator[str]:
    """An HTTP server that answers 200 and then sends one byte every 0.1 s, for a while."""

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await reader.readuntil(b"\r\n\r\n")
            head = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n"
            writer.write(head)
            end = time.monotonic() + TRICKLE_SECONDS
            while time.monotonic() < end:
                writer.write(b" ")
                await writer.drain()
                await asyncio.sleep(0.1)
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    try:
        yield f"http://127.0.0.1:{port}/v1"
    finally:
        server.close()
        await server.wait_closed()


def hung_model(base_url: str, deadline: float) -> DeadlineChatOpenAI:
    # The per-read timeout is far larger than the trickle interval: only the deadline can cut.
    return DeadlineChatOpenAI(
        model="any",
        api_key="k",
        base_url=base_url,
        timeout=30,
        max_retries=0,
        deadline_seconds=deadline,
    )


async def test_a_provider_that_trickles_bytes_is_cut_at_the_total_deadline() -> None:
    async with trickling_server() as url:
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            await hung_model(url, deadline=0.5).ainvoke("hola")

    assert time.monotonic() - started < 2.0


async def test_the_next_provider_answers_when_the_primary_exceeds_its_deadline() -> None:
    fallback = GenericFakeChatModel(messages=iter([AIMessage(content="respaldo")]))
    async with trickling_server() as url:
        stack = LLMStack(primary=hung_model(url, deadline=0.5), fallbacks=(fallback,))

        reply = await stack.chat().ainvoke("hola")

    assert reply.content == "respaldo"


async def test_the_models_of_the_stack_carry_the_configured_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = make_settings(
        mistral_api_key="m",
        mistral_model_name="mistral-test",
        openrouter_api_key="o",
        openrouter_model_name="openrouter-test",
        llm_timeout_seconds=7.0,
    )

    stack = build_llm_stack(settings)

    assert [m.deadline_seconds for m in (stack.primary, *stack.fallbacks)] == [7.0, 7.0, 7.0]  # type: ignore[attr-defined]


async def test_the_built_openrouter_fallback_is_cut_at_the_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with trickling_server() as url:
        monkeypatch.setattr(llm_module, "OPENROUTER_BASE_URL", url)
        stack = build_llm_stack(
            make_settings(
                openrouter_api_key="o",
                openrouter_model_name="openrouter-test",
                llm_timeout_seconds=0.5,
                llm_max_retries=0,
            )
        )
        started = time.monotonic()
        with pytest.raises(TimeoutError):
            await stack.fallbacks[0].ainvoke("hola")

    assert time.monotonic() - started < 2.0

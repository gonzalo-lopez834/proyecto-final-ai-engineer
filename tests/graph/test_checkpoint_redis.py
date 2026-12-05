"""A paused run survives a restart because its state lives in Redis, not in process memory.

Integration test: needs Redis 8 (docker run -d --name tenant-redis -p 127.0.0.1:6379:6379 redis:8) and
skips itself without one.
"""

import asyncio
import os
from collections.abc import AsyncIterator
from typing import Any
from uuid import uuid4

import pytest
from langgraph.checkpoint.redis.aio import AsyncRedisSaver
from langgraph.graph import START, StateGraph
from langgraph.types import Command
from redis.asyncio import Redis

from tenant_copilot.graph.hitl import attach_hitl
from tenant_copilot.graph.state import OrchestratorState

pytestmark = pytest.mark.integration

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379")


@pytest.fixture
async def thread_id() -> AsyncIterator[str]:
    redis = Redis.from_url(REDIS_URL)
    try:
        await asyncio.wait_for(redis.ping(), timeout=2)
    except Exception:  # noqa: BLE001 - any connection problem means "no Redis here"
        await redis.aclose()
        pytest.skip(f"no Redis reachable at {REDIS_URL}")

    thread = f"test-{uuid4().hex[:10]}"
    yield thread
    async for key in redis.scan_iter(match=f"*{thread}*"):  # leave no test data behind
        await redis.delete(key)
    await redis.aclose()


async def compile_graph(saver: AsyncRedisSaver, outbox_dir) -> Any:
    async def synthesizer(state: OrchestratorState) -> dict[str, Any]:
        return {"final_answer": f"informe: {state['task']}"}

    builder = StateGraph(OrchestratorState)
    builder.add_node("synthesizer", synthesizer)
    builder.add_edge(START, "synthesizer")
    attach_hitl(builder, after="synthesizer", outbox_dir=outbox_dir)
    return builder.compile(checkpointer=saver)


async def test_a_paused_run_resumes_after_a_full_restart(thread_id: str, tmp_path) -> None:
    config = {"configurable": {"thread_id": thread_id}}

    # "First process": run until the approval pause, then shut everything down.
    async with AsyncRedisSaver.from_conn_string(REDIS_URL) as saver:
        await saver.asetup()
        graph = await compile_graph(saver, tmp_path)
        paused = await graph.ainvoke({"task": "revisá y publicá el informe"}, config)
        assert paused["__interrupt__"]

    # "Second process": a brand-new saver and graph, same Redis, same thread id.
    async with AsyncRedisSaver.from_conn_string(REDIS_URL) as saver:
        await saver.asetup()
        graph = await compile_graph(saver, tmp_path)
        snapshot = await graph.aget_state(config)
        assert snapshot.next == ("approval",)  # it remembers where it stopped

        result = await graph.ainvoke(Command(resume={"approved": True}), config)

    assert result["approved"] is True
    published = tmp_path / f"{thread_id}.md"
    assert published.read_text(encoding="utf-8") == "informe: revisá y publicá el informe"


async def test_threads_do_not_see_each_others_state(thread_id: str, tmp_path) -> None:
    async with AsyncRedisSaver.from_conn_string(REDIS_URL) as saver:
        await saver.asetup()
        graph = await compile_graph(saver, tmp_path)
        await graph.ainvoke({"task": "publicá A"}, {"configurable": {"thread_id": thread_id}})

        other = await graph.aget_state({"configurable": {"thread_id": thread_id + "-other"}})

    assert other.next == ()
    assert not other.values

"""Review a rental contract end to end: `python scripts/review_contract.py FILE "task"`.

Runs the whole graph in-process (no API, no persistence) and prints the routing trace and the
final answer. Useful to try prompts and tools before going through the API.
"""

import asyncio
import sys
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

from tenant_copilot.core.config import get_settings
from tenant_copilot.core.llm import build_llm_stack
from tenant_copilot.graph.builder import build_graph, initial_state
from tenant_copilot.graph.routing import Limits
from tenant_copilot.persistence.redis_client import create_redis
from tenant_copilot.rag.embeddings import build_embedder
from tenant_copilot.rag.redis_index import RedisChunkIndex
from tenant_copilot.rag.retrieval import HybridRetriever

DEFAULT_TASK = "Revisá este contrato contra la normativa vigente y señalá cláusulas dudosas."


async def main(contract_path: str, task: str) -> None:
    settings = get_settings()
    contract = Path(contract_path).read_text(encoding="utf-8")
    redis = await create_redis(settings)
    try:
        index = RedisChunkIndex(
            redis, name=settings.rag_index_name, dimensions=settings.embedding_dimensions
        )
        graph = build_graph(
            build_llm_stack(settings),
            HybridRetriever(index, build_embedder(settings)),
            limits=Limits(settings.max_supervisor_steps, settings.max_visits_per_agent),
            outbox_dir=settings.outbox_dir,
            checkpointer=InMemorySaver(),
        )
        config = {
            "recursion_limit": settings.recursion_limit,
            "configurable": {"thread_id": "cli-review"},
        }
        final: dict = {}
        async for event in graph.astream(initial_state(task, contract), config, stream_mode="updates"):
            for node, update in event.items():
                if node == "__interrupt__":
                    print("\n[PAUSA] Aprobación humana requerida; el informe no se publicó.")
                    continue
                note = update.get("supervisor_reasoning", "")
                print(f"-> {node}" + (f": {update['next_agent']} | {note}" if note else ""))
                final.update(update)
        print("\n" + final.get("final_answer", "(no final answer)"))
    finally:
        await redis.aclose()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else DEFAULT_TASK))

"""Write the agent graph as a Mermaid diagram to docs/graph.mmd (no API keys needed).

The diagram is generated from the compiled graph itself, so it cannot drift from the code.
Only the topology matters here, so the models are inert stand-ins and nothing is called.
"""

from pathlib import Path
from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.runnables import RunnableLambda

from tenant_copilot.core.config import ROOT_DIR
from tenant_copilot.core.llm import LLMStack
from tenant_copilot.graph.builder import build_graph
from tenant_copilot.graph.routing import Limits

OUTPUT = ROOT_DIR / "docs" / "graph.mmd"


class _TopologyOnlyModel(GenericFakeChatModel):
    def bind_tools(self, tools: Any, **kwargs: Any) -> "_TopologyOnlyModel":
        return self

    def with_structured_output(self, schema: Any, **kwargs: Any) -> RunnableLambda:
        return RunnableLambda(lambda _: None)


class _NoRetriever:
    async def search(self, question: str, k: int = 5) -> list[Any]:
        return []


def main() -> None:
    graph = build_graph(
        LLMStack(_TopologyOnlyModel(messages=iter([]))),
        _NoRetriever(),
        limits=Limits(max_steps=6, max_visits_per_agent=2),
        outbox_dir=Path("outbox"),
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(graph.get_graph().draw_mermaid(), encoding="utf-8")
    print(f"Mermaid diagram written to {OUTPUT}")


if __name__ == "__main__":
    main()

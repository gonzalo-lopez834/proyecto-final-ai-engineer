"""Human-in-the-loop: a deterministic criticality rule, the approval pause and the side effect.

Publishing a report is the only action with side effects. The decision to ask a human before it
happens is plain code, because an LLM must never be the one deciding whether it needs permission.
"""

import asyncio
import re
import unicodedata
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, StateGraph
from langgraph.types import interrupt

from tenant_copilot.graph.state import OrchestratorState

# Verb stems that signal the task asks for an action with side effects. Matched on accent-free,
# lowercase text, at the start of a word.
_CRITICAL_PATTERN = re.compile(
    r"\b(publica|publique|publish|envia|envie|enviar|send|mand[ae]|email|mail)",
)
_SAFE_JOB_ID = re.compile(r"[A-Za-z0-9_-]+")


def _normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def is_critical(task: str) -> bool:
    """True when the task asks to publish or send something."""
    return bool(_CRITICAL_PATTERN.search(_normalize(task)))


async def publish_report(report: str, job_id: str, outbox_dir: Path) -> Path:
    """Simulated side effect: "publish" the report by writing it to the outbox.

    The write runs in a worker thread so it never blocks the event loop.

    Raises:
        ValueError: if `job_id` could escape the outbox directory.
    """
    if not _SAFE_JOB_ID.fullmatch(job_id):
        raise ValueError(f"Unsafe job id: {job_id!r}")
    path = outbox_dir / f"{job_id}.md"

    def write() -> None:
        outbox_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(report, encoding="utf-8")

    await asyncio.to_thread(write)
    return path


def gate_node(state: OrchestratorState) -> dict[str, Any]:
    """Decide, deterministically, whether this run needs human approval."""
    return {"critical": is_critical(state["task"])}


def route_after_gate(state: OrchestratorState) -> str:
    return "approval" if state.get("critical") else END


def approval_node(state: OrchestratorState) -> dict[str, Any]:
    """Pause the graph until a human approves or rejects the draft report.

    `interrupt` checkpoints the state and stops the run. It resumes when the graph is invoked
    with `Command(resume=...)`; that value becomes the return value of `interrupt` and may be a
    bool or `{"approved": bool}`.
    """
    decision = interrupt({"action": "publish_report", "report": state["final_answer"]})
    approved = decision.get("approved") if isinstance(decision, dict) else decision
    return {"approved": bool(approved)}


def route_after_approval(state: OrchestratorState) -> str:
    return "publish" if state.get("approved") else END


def make_publish_node(
    outbox_dir: Path,
) -> Callable[[OrchestratorState, RunnableConfig], Awaitable[dict[str, Any]]]:
    """Build the node that runs the side effect. The thread id is the job id."""

    async def publish(state: OrchestratorState, config: RunnableConfig) -> dict[str, Any]:
        job_id = config["configurable"]["thread_id"]
        path = await publish_report(state["final_answer"], job_id=job_id, outbox_dir=outbox_dir)
        return {"published_path": str(path)}

    return publish


def attach_hitl(builder: StateGraph, *, after: str, outbox_dir: Path) -> None:
    """Wire `after -> gate -> [approval -> publish] -> END` into `builder`."""
    builder.add_node("gate", gate_node)
    builder.add_node("approval", approval_node)
    builder.add_node("publish", make_publish_node(outbox_dir))
    builder.add_edge(after, "gate")
    builder.add_conditional_edges("gate", route_after_gate, {"approval": "approval", END: END})
    builder.add_conditional_edges(
        "approval", route_after_approval, {"publish": "publish", END: END}
    )
    builder.add_edge("publish", END)

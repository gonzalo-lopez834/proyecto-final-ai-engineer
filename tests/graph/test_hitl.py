"""The criticality rule is deterministic code: the LLM never decides if a task needs approval."""

import pytest

from tenant_copilot.graph.hitl import is_critical, publish_report


@pytest.mark.parametrize(
    "task",
    [
        "Revisá el contrato y publicá el informe final",
        "Compará las cláusulas y enviá el reporte por email",
        "Review the contract and PUBLISH the report",
        "Analyze it and send a summary to the tenant",
        "Resumí todo y mandá el informe",
    ],
)
def test_a_task_requesting_a_side_effect_is_critical(task: str) -> None:
    assert is_critical(task) is True


@pytest.mark.parametrize(
    "task",
    [
        "Revisá este contrato contra la normativa vigente",
        "¿Cuál es el plazo mínimo de una locación?",
        "Compare the deposit clause with the law",
        "",
    ],
)
def test_a_read_only_task_is_not_critical(task: str) -> None:
    assert is_critical(task) is False


async def test_publish_report_writes_the_report_and_returns_its_path(tmp_path) -> None:
    path = await publish_report("final report body", job_id="job-1", outbox_dir=tmp_path)

    assert path == tmp_path / "job-1.md"
    assert path.read_text(encoding="utf-8") == "final report body"


@pytest.mark.parametrize("job_id", ["../escape", "a/b", "", "a b", "..\\x"])
async def test_publish_report_rejects_job_ids_that_could_escape_the_outbox(
    tmp_path, job_id: str
) -> None:
    with pytest.raises(ValueError, match="job id"):
        await publish_report("x", job_id=job_id, outbox_dir=tmp_path)

    assert list(tmp_path.iterdir()) == []

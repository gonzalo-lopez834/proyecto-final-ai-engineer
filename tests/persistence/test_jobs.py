"""Job state in Redis: a validated model in, a validated model out."""

import pytest
from fakeredis import FakeAsyncRedis
from pydantic import ValidationError

from tenant_copilot.persistence.jobs import Job, JobStatus, JobStore


@pytest.fixture
def redis() -> FakeAsyncRedis:
    return FakeAsyncRedis(decode_responses=True)


@pytest.fixture
def store(redis: FakeAsyncRedis) -> JobStore:
    return JobStore(redis)


async def test_a_new_job_is_pending_and_keeps_its_task(store: JobStore) -> None:
    job_id = await store.create("revisar contrato")

    job = await store.get(job_id)

    assert isinstance(job, Job)
    assert job.job_id == job_id
    assert job.status is JobStatus.PENDING
    assert job.task == "revisar contrato"
    assert job.result is None and job.draft is None and job.error is None
    assert job.created_at <= job.updated_at


async def test_job_ids_are_unique(store: JobStore) -> None:
    assert await store.create("a") != await store.create("a")


async def test_an_unknown_job_returns_none(store: JobStore) -> None:
    assert await store.get("does-not-exist") is None


async def test_update_changes_only_the_given_fields(store: JobStore) -> None:
    job_id = await store.create("t")

    await store.update(job_id, status=JobStatus.WAITING_APPROVAL, draft="borrador")
    await store.update(job_id, status=JobStatus.DONE, result="final")

    job = await store.get(job_id)
    assert job is not None
    assert (job.status, job.draft, job.result) == (JobStatus.DONE, "borrador", "final")


async def test_update_refreshes_the_modification_time(store: JobStore) -> None:
    job_id = await store.create("t")
    before = await store.get(job_id)

    await store.update(job_id, status=JobStatus.RUNNING)

    after = await store.get(job_id)
    assert before is not None and after is not None
    assert after.updated_at >= before.updated_at
    assert after.created_at == before.created_at


async def test_jobs_expire_so_redis_does_not_grow_forever(
    redis: FakeAsyncRedis, store: JobStore
) -> None:
    job_id = await store.create("t")

    assert 0 < await redis.ttl(f"job:{job_id}") <= 24 * 60 * 60


async def test_the_resume_can_be_claimed_only_once(store: JobStore) -> None:
    job_id = await store.create("t")

    assert await store.claim_resume(job_id) is True
    assert await store.claim_resume(job_id) is False


async def test_the_resume_claim_is_not_exposed_in_the_job(store: JobStore) -> None:
    job_id = await store.create("t")
    await store.claim_resume(job_id)

    job = await store.get(job_id)

    assert job is not None
    assert "resume_claimed" not in job.model_dump()


async def test_a_corrupted_status_in_redis_fails_loudly(
    redis: FakeAsyncRedis, store: JobStore
) -> None:
    job_id = await store.create("t")
    await redis.hset(f"job:{job_id}", "status", "HACKED")

    with pytest.raises(ValidationError):
        await store.get(job_id)

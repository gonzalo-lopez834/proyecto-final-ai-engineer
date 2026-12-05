"""Job state persisted in Redis.

Each job is a hash at `job:<id>`. Writes accept only known fields and reads come back as a
validated `Job`, so a corrupted or tampered entry fails loudly instead of leaking into the API.
The Redis client must be created with `decode_responses=True`.
"""

import time
import uuid
from enum import StrEnum
from typing import Any

from pydantic import Field
from redis.asyncio import Redis

from tenant_copilot.domain.models import DomainModel

JOB_TTL_SECONDS = 24 * 60 * 60
_RESUME_CLAIM_FIELD = "resume_claimed"


class JobStatus(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    WAITING_APPROVAL = "WAITING_APPROVAL"
    DONE = "DONE"
    FAILED = "FAILED"
    REJECTED = "REJECTED"


class Job(DomainModel):
    """What a client can see about a job."""

    job_id: str
    status: JobStatus
    task: str
    created_at: float
    updated_at: float
    result: str | None = Field(default=None, description="Final answer, once the run finished.")
    draft: str | None = Field(default=None, description="Report awaiting human approval.")
    published_path: str | None = Field(default=None, description="Where an approved report went.")
    error: str | None = Field(default=None, description="Why the run failed.")


class JobStore:
    """Creates, updates and reads jobs."""

    def __init__(self, redis: Redis, ttl_seconds: int = JOB_TTL_SECONDS) -> None:
        self._redis = redis
        self._ttl = ttl_seconds

    @staticmethod
    def _key(job_id: str) -> str:
        return f"job:{job_id}"

    async def create(self, task: str) -> str:
        job_id = str(uuid.uuid4())
        now = str(time.time())
        key = self._key(job_id)
        await self._redis.hset(
            key,
            mapping={
                "job_id": job_id,
                "status": JobStatus.PENDING.value,
                "task": task,
                "created_at": now,
                "updated_at": now,
            },
        )
        await self._redis.expire(key, self._ttl)
        return job_id

    async def get(self, job_id: str) -> Job | None:
        fields: dict[str, Any] = await self._redis.hgetall(self._key(job_id))
        if not fields:
            return None
        fields.pop(_RESUME_CLAIM_FIELD, None)  # internal bookkeeping, not part of the job
        return Job.model_validate(fields)

    async def claim_resume(self, job_id: str) -> bool:
        """Atomically reserve the one-time right to resume a paused job.

        `HSETNX` succeeds for the first caller only, so two simultaneous approvals cannot both
        resume the same graph run.
        """
        return bool(await self._redis.hsetnx(self._key(job_id), _RESUME_CLAIM_FIELD, "1"))

    async def update(
        self,
        job_id: str,
        *,
        status: JobStatus | None = None,
        result: str | None = None,
        draft: str | None = None,
        published_path: str | None = None,
        error: str | None = None,
    ) -> None:
        """Set the given fields (None means "leave as is") and refresh the modification time."""
        changes: dict[str, str] = {"updated_at": str(time.time())}
        if status is not None:
            changes["status"] = status.value
        for name, value in (
            ("result", result),
            ("draft", draft),
            ("published_path", published_path),
            ("error", error),
        ):
            if value is not None:
                changes[name] = value
        await self._redis.hset(self._key(job_id), mapping=changes)

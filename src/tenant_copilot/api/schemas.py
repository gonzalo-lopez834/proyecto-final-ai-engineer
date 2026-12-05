"""HTTP request and response models: the validated contract of the API."""

from pydantic import Field

from tenant_copilot.domain.models import DomainModel
from tenant_copilot.persistence.jobs import JobStatus

MAX_TASK_CHARS = 2_000
MAX_CONTRACT_CHARS = 50_000


class TaskRequest(DomainModel):
    task: str = Field(min_length=1, max_length=MAX_TASK_CHARS, description="What to do.")
    contract_text: str = Field(
        default="",
        max_length=MAX_CONTRACT_CHARS,
        description="Text of the rental contract to review, if any.",
    )


class ApprovalRequest(DomainModel):
    approved: bool


class JobAccepted(DomainModel):
    job_id: str
    status: JobStatus


class HealthResponse(DomainModel):
    status: str

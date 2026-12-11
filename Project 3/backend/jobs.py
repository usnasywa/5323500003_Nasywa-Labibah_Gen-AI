import asyncio
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum

from backend.crew import ContentBrief, build_crew


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    id: str
    brief: ContentBrief
    model: str
    status: JobStatus = JobStatus.PENDING
    progress: list[str] = field(default_factory=list)
    result: str | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)


class JobManager:
    def __init__(self):
        self.jobs: dict[str, Job] = {}

    def create(self, brief: ContentBrief, model: str) -> str:
        job_id = str(uuid.uuid4())[:8]
        self.jobs[job_id] = Job(job_id, brief, model)
        return job_id

    async def run(self, job_id: str) -> None:
        job = self.jobs[job_id]
        job.status = JobStatus.RUNNING
        job.progress.append(f"Pipeline started with {job.model} (4 agents running sequentially...)")
        try:
            result = await asyncio.get_running_loop().run_in_executor(
                None,
                lambda: build_crew(job.brief, job.model).kickoff(),
            )
            job.result = str(result)
            job.status = JobStatus.COMPLETED
            job.progress.append("Pipeline completed")
        except Exception as exc:
            job.error = str(exc)
            job.status = JobStatus.FAILED
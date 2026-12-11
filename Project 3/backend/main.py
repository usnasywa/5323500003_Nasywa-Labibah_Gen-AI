import asyncio
import json
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.crew import ContentBrief, default_model
from backend.jobs import JobManager, JobStatus


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.jobs = JobManager()
    yield


app = FastAPI(title="Content Studio API (Gemini)", lifespan=lifespan)


class ContentRequest(BaseModel):
    topic: str = Field(min_length=3, max_length=200)
    audience: str = "software developers"
    tone: str = "professional"
    target_words: int = Field(default=800, ge=300, le=3000)
    primary_keyword: str = Field(min_length=2, max_length=100)
    model: str | None = None


@app.post("/jobs", status_code=202)
async def create(body: ContentRequest, tasks: BackgroundTasks):
    brief = ContentBrief(
        body.topic,
        body.audience,
        body.tone,
        body.target_words,
        body.primary_keyword,
    )
    selected_model = body.model or default_model()
    job_id = app.state.jobs.create(brief, selected_model)
    tasks.add_task(app.state.jobs.run, job_id)
    return {"job_id": job_id, "model": selected_model}


@app.get("/jobs/{job_id}")
def get(job_id: str):
    if job_id not in app.state.jobs.jobs:
        raise HTTPException(404, "Job not found")
    return app.state.jobs.jobs[job_id]


@app.get("/jobs/{job_id}/stream")
def stream(job_id: str):
    async def events():
        sent = 0
        while True:
            job = app.state.jobs.jobs.get(job_id)
            if not job:
                yield f"data: {json.dumps({'type': 'error', 'message': 'Job not found'})}\n\n"
                return
            for line in job.progress[sent:]:
                yield f"data: {json.dumps({'type': 'progress', 'message': line})}\n\n"
                sent += 1
            if job.status == JobStatus.COMPLETED:
                yield f"data: {json.dumps({'type': 'done', 'result': job.result})}\n\n"
                return
            if job.status == JobStatus.FAILED:
                yield f"data: {json.dumps({'type': 'error', 'message': job.error})}\n\n"
                return
            await asyncio.sleep(1)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/health")
def health():
    return {"status": "ok", "default_model": default_model()}
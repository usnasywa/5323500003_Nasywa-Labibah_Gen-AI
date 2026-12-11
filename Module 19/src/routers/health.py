import os
import time
from fastapi import APIRouter, Request
from src.models.responses import HealthResponse

router = APIRouter()

@router.get("/health", response_model=HealthResponse)
async def health(request: Request):
    return HealthResponse(status="ok", uptime_s=round(time.time() - request.app.state.start_time, 1), version=os.getenv("APP_VERSION", "1.0.0"))

@router.get("/metrics")
async def metrics(request: Request):
    return {"uptime_seconds": round(time.time() - request.app.state.start_time, 1), "requests_total": getattr(request.app.state, "requests_total", 0)}

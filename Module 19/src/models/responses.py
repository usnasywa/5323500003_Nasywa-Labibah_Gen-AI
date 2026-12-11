from pydantic import BaseModel

class ChatResponse(BaseModel):
    response: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float

class HealthResponse(BaseModel):
    status: str
    uptime_s: float
    version: str

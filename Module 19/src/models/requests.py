from typing import Literal
from pydantic import BaseModel, Field

class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=10_000)

class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=100)
    model: str = "amanai/claude-sonnet-5.5"
    max_tokens: int = Field(default=1024, ge=1, le=8192)
    system_prompt: str | None = Field(default=None, max_length=10_000)
    session_id: str | None = None

class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=100)
    model: str = "amanai/bge-m3"

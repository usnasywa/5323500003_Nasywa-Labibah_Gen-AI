import json
import time

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from src.middleware.auth import verify_api_key
from src.models.requests import ChatRequest
from src.models.responses import ChatResponse

router = APIRouter()


def messages(body: ChatRequest) -> list[dict]:
    result = []
    if body.system_prompt:
        result.append({"role": "system", "content": body.system_prompt})
    result.extend(message.model_dump() for message in body.messages)
    return result


@router.post("/chat", response_model=ChatResponse)
async def chat(body: ChatRequest, request: Request, _key: str = Depends(verify_api_key)):
    start = time.perf_counter()
    response = await request.app.state.openai.chat.completions.create(model=body.model, max_tokens=body.max_tokens, messages=messages(body))
    usage = response.usage
    return ChatResponse(
        response=response.choices[0].message.content or "",
        model=body.model,
        input_tokens=usage.prompt_tokens if usage else 0,
        output_tokens=usage.completion_tokens if usage else 0,
        latency_ms=(time.perf_counter() - start) * 1000,
    )


async def events(client, body: ChatRequest):
    try:
        stream = await client.chat.completions.create(model=body.model, max_tokens=body.max_tokens, messages=messages(body), stream=True)
        output_tokens = 0
        async for event in stream:
            token = event.choices[0].delta.content
            if token:
                output_tokens += 1
                yield f"data: {json.dumps({'type': 'token', 'content': token})}\n\n"
        yield f"data: {json.dumps({'type': 'done', 'output_tokens': output_tokens})}\n\n"
    except Exception as exc:
        yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"


@router.post("/chat/stream")
async def chat_stream(body: ChatRequest, request: Request, _key: str = Depends(verify_api_key)):
    return StreamingResponse(events(request.app.state.openai, body), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

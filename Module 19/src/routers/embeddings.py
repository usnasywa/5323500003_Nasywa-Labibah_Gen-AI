from fastapi import APIRouter, Depends, Request
from src.middleware.auth import verify_api_key
from src.models.requests import EmbedRequest

router = APIRouter()

@router.post("/embed")
async def embed(body: EmbedRequest, request: Request, _key: str = Depends(verify_api_key)) -> dict:
    response = await request.app.state.openai.embeddings.create(model=body.model, input=body.texts)
    return {"model": body.model, "embeddings": [item.embedding for item in sorted(response.data, key=lambda item: item.index)]}

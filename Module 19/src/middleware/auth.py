import os
from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader

header = APIKeyHeader(name="X-API-Key", auto_error=True)

async def verify_api_key(api_key: str = Security(header)) -> str:
    if api_key not in set(os.getenv("API_KEYS", "dev-key-123").split(",")):
        raise HTTPException(status_code=401, detail="Invalid API key")
    return api_key

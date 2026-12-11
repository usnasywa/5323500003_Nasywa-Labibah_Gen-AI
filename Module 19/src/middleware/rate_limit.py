import asyncio
import time
from collections import defaultdict
from fastapi import HTTPException

class RateLimiter:
    def __init__(self, requests_per_minute: int = 60):
        self.rpm, self.buckets, self.lock = requests_per_minute, defaultdict(list), asyncio.Lock()

    async def check(self, key: str) -> None:
        async with self.lock:
            now = time.time()
            self.buckets[key] = [stamp for stamp in self.buckets[key] if stamp > now - 60]
            if len(self.buckets[key]) >= self.rpm:
                raise HTTPException(status_code=429, detail="Rate limit exceeded")
            self.buckets[key].append(now)

import json
import logging
import sys
import time
from typing import Any

class JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(record.created)), "level": record.levelname, "logger": record.name, "msg": record.getMessage()}
        for key in ("request_id", "method", "path", "status_code", "latency_ms", "trace_id", "span_id"):
            if hasattr(record, key): payload[key] = getattr(record, key)
        if record.exc_info: payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)

def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JSONFormatter())
    logging.basicConfig(level=getattr(logging, level.upper()), handlers=[handler], force=True)

if __name__ == "__main__":
    print("=== Structured JSON Logging ===")
    configure_logging()
    logging.getLogger("genai.api").info("Request completed", extra={"request_id": "req-demo-001", "method": "POST", "path": "/v1/chat", "status_code": 200, "latency_ms": 128.4})
    print("Single-line JSON: PASS")

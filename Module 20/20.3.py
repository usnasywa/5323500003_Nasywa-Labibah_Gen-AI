import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field

@dataclass
class Span:
    name: str
    trace_id: str
    parent_id: str | None = None
    span_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    start: float = field(default_factory=time.perf_counter)
    end: float | None = None
    attributes: dict = field(default_factory=dict)
    status: str = "ok"

    @property
    def duration_ms(self) -> float:
        return round(((self.end or time.perf_counter()) - self.start) * 1000, 2)

class Tracer:
    def __init__(self): self.spans = []

    @contextmanager
    def span(self, name: str, trace_id: str | None = None, parent_id: str | None = None, **attributes):
        span = Span(name, trace_id or str(uuid.uuid4())[:8], parent_id, attributes=attributes)
        try:
            yield span
        except Exception as exc:
            span.status, span.attributes["error"] = "error", str(exc)
            raise
        finally:
            span.end = time.perf_counter()
            self.spans.append(span)

    def get_trace(self, trace_id: str) -> list[Span]:
        return [span for span in self.spans if span.trace_id == trace_id]


if __name__ == "__main__":
    tracer = Tracer()
    with tracer.span("rag.request", model="amanai/claude-sonnet-5.5") as root:
        time.sleep(.01)
        with tracer.span("embedding", trace_id=root.trace_id, parent_id=root.span_id, dimensions=1024):
            time.sleep(.005)
        with tracer.span("generation", trace_id=root.trace_id, parent_id=root.span_id):
            time.sleep(.008)
    print("=== In-Process Request Tracing ===")
    print(f"Trace ID: {root.trace_id}")
    print(f"Spans:    {len(tracer.get_trace(root.trace_id))}")
    for span in tracer.get_trace(root.trace_id):
        print(f"- {span.name:12} status={span.status} duration={span.duration_ms:.2f} ms parent={span.parent_id or '-'}")

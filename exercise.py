from collections import defaultdict
from dataclasses import dataclass
from datetime import date
import random

@dataclass
class CostEvent:
    session_id: str
    model: str
    input_tokens: int
    output_tokens: int
    input_rate: float
    output_rate: float
    day: str = str(date.today())

    @property
    def cost(self) -> float:
        return self.input_tokens / 1_000_000 * self.input_rate + self.output_tokens / 1_000_000 * self.output_rate

class CostAttribution:
    def __init__(self): self.events: list[CostEvent] = []
    def record(self, event: CostEvent) -> None: self.events.append(event)
    def by_session(self, session_id: str) -> float: return round(sum(e.cost for e in self.events if e.session_id == session_id), 6)
    def daily(self) -> dict[str, float]:
        totals = defaultdict(float)
        for event in self.events: totals[event.day] += event.cost
        return {day: round(cost, 6) for day, cost in totals.items()}

def should_sample(rate: float = .1, rng: random.Random | None = None) -> bool:
    return (rng or random).random() < rate


if __name__ == "__main__":
    attribution = CostAttribution()
    attribution.record(CostEvent("session-a", "amanai/claude-sonnet-5.5", 1200, 300, 7.5, 37.5))
    attribution.record(CostEvent("session-a", "amanai/bge-m3", 500, 0, .75, 0))
    attribution.record(CostEvent("session-b", "amanai/gpt-5.6-sol", 900, 200, 10, 50))
    rng = random.Random(7)
    samples = sum(should_sample(.25, rng) for _ in range(20))
    print("=== Cost Attribution and Evaluation Sampling ===")
    print(f"Recorded events:       {len(attribution.events)}")
    print(f"Session A cost units:  {attribution.by_session('session-a'):.6f}")
    print(f"Session B cost units:  {attribution.by_session('session-b'):.6f}")
    print(f"Daily totals:          {attribution.daily()}")
    print(f"Hallucination samples: {samples}/20 at 25% target rate")

from dataclasses import dataclass, field
from typing import Callable


@dataclass
class Entity:
    name: str
    type: str
    attributes: dict = field(default_factory=dict)

    def update(self, attributes: dict) -> None:
        self.attributes.update(attributes)

    def to_context_string(self) -> str:
        values = "; ".join(f"{key}: {value}" for key, value in self.attributes.items())
        return f"{self.name} ({self.type})" + (f" - {values}" if values else "")


class EntityMemory:
    def __init__(self, extractor: Callable[[str], list[dict]]):
        self.extractor, self.entities = extractor, {}

    def extract_and_update(self, text: str) -> list[str]:
        updated = []
        for raw in self.extractor(text):
            name = raw.get("name", "").strip()
            if not name:
                continue
            entity = self.entities.setdefault(name, Entity(name, raw.get("type", "UNKNOWN")))
            entity.update(raw.get("attributes", {}))
            updated.append(name)
        return updated

    def get_relevant_context(self, text: str) -> str:
        mentioned = [entity.to_context_string() for name, entity in self.entities.items() if name.lower() in text.lower()]
        return "Known context:\n- " + "\n- ".join(mentioned) if mentioned else ""


if __name__ == "__main__":
    def extractor(text: str) -> list[dict]:
        return [
            {"name": "Herwin", "type": "PERSON", "attributes": {"interest": "Generative AI"}},
            {"name": "Python-For-GenAI", "type": "PROJECT", "attributes": {"phase": 4, "topic": "RAG"}},
        ]

    memory = EntityMemory(extractor)
    updated = memory.extract_and_update("Herwin is building the Python-For-GenAI project.")
    print("=== Structured Entity Memory ===")
    print(f"Updated entities: {updated}")
    print(f"Stored entities:  {len(memory.entities)}\n")
    print(memory.get_relevant_context("What is Herwin doing in Python-For-GenAI?"))

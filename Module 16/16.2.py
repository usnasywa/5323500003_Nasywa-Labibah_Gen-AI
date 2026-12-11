from typing import Any
from pydantic import BaseModel, Field


class MetadataFilter(BaseModel):
    field: str
    operator: str = Field(pattern="^(eq|ne|gt|gte|lt|lte|in)$")
    value: Any


class ParsedQuery(BaseModel):
    semantic_query: str
    filters: list[MetadataFilter] = []
    explanation: str = ""


def apply_filters_to_chroma(filters: list[MetadataFilter]) -> dict | None:
    if not filters:
        return None
    operators = {name: f"${name}" for name in ("eq", "ne", "gt", "gte", "lt", "lte", "in")}
    clauses = [{item.field: {operators[item.operator]: item.value}} for item in filters]
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def self_query_parse(query: str, parser) -> ParsedQuery:
    """Parser can be an LLM-backed callable; injection keeps this testable offline."""
    return ParsedQuery.model_validate(parser(query))


if __name__ == "__main__":
    parsed = ParsedQuery(semantic_query="RAG tutorial", filters=[MetadataFilter(field="year", operator="gte", value=2024)])
    print("=== Self-Query with Metadata Filters ===")
    print(f"Semantic query: {parsed.semantic_query}")
    print(f"Parsed filters: {parsed.filters}")
    print(f"Chroma filter:  {apply_filters_to_chroma(parsed.filters)}")

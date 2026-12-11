MEMORY_TYPES = {
    "window": "Recent turn pairs for short conversations",
    "summary": "Compressed older context for medium conversations",
    "entity": "Structured facts about people, products, and concepts",
    "vector": "Semantic retrieval over long conversation histories",
}

if __name__ == "__main__":
    print("=== Memory Strategy Catalogue ===")
    for name, use in MEMORY_TYPES.items():
        print(f"{name:>7}: {use}")

from typing import Callable


class SummaryMemory:
    def __init__(self, summarizer: Callable[[str, str], str], max_recent_turns: int = 6):
        self.summarizer, self.max_recent = summarizer, max_recent_turns
        self.recent: list[dict] = []
        self.summary = ""

    def add(self, role: str, content: str) -> None:
        self.recent.append({"role": role, "content": content})
        if len(self.recent) > self.max_recent * 2:
            old, self.recent = self.recent[:self.max_recent], self.recent[self.max_recent:]
            formatted = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in old)
            self.summary = self.summarizer(self.summary, formatted)

    def get_messages(self, system_prompt: str = "") -> list[dict]:
        system = system_prompt
        if self.summary:
            system += f"\n\nConversation summary:\n{self.summary}"
        return ([{"role": "system", "content": system.strip()}] if system.strip() else []) + list(self.recent)

    def stats(self) -> dict:
        return {"recent_messages": len(self.recent), "summary_chars": len(self.summary), "has_summary": bool(self.summary)}


if __name__ == "__main__":
    def summarizer(existing: str, new_messages: str) -> str:
        facts = "Herwin is learning Python RAG and prefers multilingual retrieval."
        return f"{existing} {facts}".strip()

    memory = SummaryMemory(summarizer, max_recent_turns=2)
    turns = [
        ("user", "My name is Herwin."),
        ("assistant", "Nice to meet you."),
        ("user", "I am learning Python RAG."),
        ("assistant", "We can use BGE-M3 embeddings."),
        ("user", "I prefer multilingual retrieval."),
        ("assistant", "I will keep that preference."),
    ]
    for role, content in turns:
        memory.add(role, content)
    print("=== Summary + Recent Window Memory ===")
    print(f"Stats: {memory.stats()}")
    print(f"Summary: {memory.summary}")
    print("\nMessages sent to the model:")
    for message in memory.get_messages("You are a helpful assistant."):
        print(f"{message['role']:>9}: {message['content']}")

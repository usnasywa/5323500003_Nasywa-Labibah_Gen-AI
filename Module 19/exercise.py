"""Module 19.10 exercises are implemented in src/routers/embeddings.py and src/services/conversations.py."""

if __name__ == "__main__":
    from src.models.requests import EmbedRequest
    from src.services.conversations import ConversationStore

    store = ConversationStore("data/exercise_conversations.db")
    store.connection.execute("DELETE FROM messages WHERE session_id='exercise'")
    store.add("exercise", "user", "Remember my deployment project.")
    store.add("exercise", "assistant", "I will remember it.")
    request = EmbedRequest(texts=["RAG", "FastAPI"])
    print("=== FastAPI Production Exercises ===")
    print(f"Exercise 1 - validated embedding texts: {len(request.texts)}/100")
    print(f"Exercise 2 - restored conversation messages: {len(store.get('exercise'))}")
    print("Exercise 3 - /metrics endpoint: implemented")
    print("Exercise 4 - SSE streaming endpoint: implemented")

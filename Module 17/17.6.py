import json
import sqlite3
import time
from pathlib import Path


class PersistentSession:
    def __init__(self, db_path: str, session_id: str, max_window: int = 20):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.session_id, self.max_window = session_id, max_window
        self.connection = sqlite3.connect(db_path)
        self.connection.executescript("""
            CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT, timestamp REAL);
            CREATE TABLE IF NOT EXISTS entities (session_id TEXT, name TEXT, type TEXT, attributes TEXT, updated_at REAL, PRIMARY KEY(session_id, name));
            CREATE TABLE IF NOT EXISTS summaries (session_id TEXT PRIMARY KEY, content TEXT, updated_at REAL);
        """)

    def add_message(self, role: str, content: str) -> None:
        self.connection.execute("INSERT INTO messages(session_id,role,content,timestamp) VALUES(?,?,?,?)", (self.session_id, role, content, time.time()))
        self.connection.commit()

    def get_recent_messages(self, n: int | None = None) -> list[dict]:
        rows = self.connection.execute("SELECT role,content FROM messages WHERE session_id=? ORDER BY id DESC LIMIT ?", (self.session_id, n or self.max_window)).fetchall()
        return [{"role": role, "content": content} for role, content in reversed(rows)]

    def upsert_entity(self, name: str, entity_type: str, attributes: dict) -> None:
        current = self.connection.execute("SELECT attributes FROM entities WHERE session_id=? AND name=?", (self.session_id, name)).fetchone()
        merged = json.loads(current[0]) if current else {}
        merged.update(attributes)
        self.connection.execute("INSERT OR REPLACE INTO entities VALUES(?,?,?,?,?)", (self.session_id, name, entity_type, json.dumps(merged), time.time()))
        self.connection.commit()

    def save_summary(self, content: str) -> None:
        self.connection.execute("INSERT OR REPLACE INTO summaries VALUES(?,?,?)", (self.session_id, content, time.time()))
        self.connection.commit()

    def load_summary(self) -> str | None:
        row = self.connection.execute("SELECT content FROM summaries WHERE session_id=?", (self.session_id,)).fetchone()
        return row[0] if row else None

    def export(self) -> dict:
        entities = self.connection.execute("SELECT name,type,attributes FROM entities WHERE session_id=?", (self.session_id,)).fetchall()
        return {"session_id": self.session_id, "messages": self.get_recent_messages(1_000_000), "entities": [{"name": n, "type": t, "attributes": json.loads(a)} for n, t, a in entities], "summary": self.load_summary()}

    def close(self) -> None:
        self.connection.close()


if __name__ == "__main__":
    db_path = "data/demo_sessions.db"
    session_id = "module17-demo"
    session = PersistentSession(db_path, session_id)
    session.connection.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
    session.connection.execute("DELETE FROM entities WHERE session_id=?", (session_id,))
    session.connection.execute("DELETE FROM summaries WHERE session_id=?", (session_id,))
    session.connection.commit()
    session.add_message("user", "My name is Nasywa.")
    session.add_message("assistant", "Nice to meet you, Nasywa.")
    session.upsert_entity("Nasywa", "PERSON", {"interest": "RAG"})
    session.save_summary("Nasywa is learning retrieval-augmented generation.")
    session.close()

    restored = PersistentSession(db_path, session_id)
    exported = restored.export()
    print("=== Persistent SQLite Session ===")
    print(f"Database:          {db_path}")
    print(f"Session restored:  {exported['session_id']}")
    print(f"Messages restored: {len(exported['messages'])}")
    print(f"Entities restored: {len(exported['entities'])}")
    print(f"Summary:           {exported['summary']}")
    restored.close()

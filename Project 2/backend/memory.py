import json
import sqlite3
import time
from pathlib import Path

class SessionMemory:
    def __init__(self, path: str = "data/sessions.db"):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, check_same_thread=False)
        self.connection.execute("CREATE TABLE IF NOT EXISTS messages(session_id TEXT, role TEXT, content TEXT, ts REAL)")
        self.connection.execute("CREATE TABLE IF NOT EXISTS notes(session_id TEXT, title TEXT, content TEXT, ts REAL)")

    def add_message(self, session_id: str, role: str, content: str) -> None:
        self.connection.execute("INSERT INTO messages VALUES(?,?,?,?)", (session_id, role, content, time.time()))
        self.connection.commit()

    def history(self, session_id: str) -> list[dict]:
        rows = self.connection.execute("SELECT role,content FROM messages WHERE session_id=? ORDER BY ts", (session_id,)).fetchall()
        return [{"role": role, "content": content} for role, content in rows]

    def save_note(self, session_id: str, title: str, content: str) -> None:
        self.connection.execute("INSERT INTO notes VALUES(?,?,?,?)", (session_id, title, content, time.time()))
        self.connection.commit()

    def notes(self, session_id: str) -> list[dict]:
        rows = self.connection.execute("SELECT title,content FROM notes WHERE session_id=? ORDER BY ts", (session_id,)).fetchall()
        return [{"title": title, "content": content} for title, content in rows]

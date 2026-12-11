"""Module 19.7 - Non-blocking interaction logging helper."""

import sqlite3
import time
from pathlib import Path

def log_to_db(session_id: str, query: str, response: str, tokens: int, latency_ms: float, path: str = "data/interactions.db") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS logs(session_id TEXT, query TEXT, response TEXT, tokens INT, latency_ms REAL, ts REAL)")
        connection.execute("INSERT INTO logs VALUES(?,?,?,?,?,?)", (session_id, query, response[:500], tokens, latency_ms, time.time()))


if __name__ == "__main__":
    path = "data/interactions.db"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as connection:
        connection.execute("DROP TABLE IF EXISTS logs")
    log_to_db("demo-session", "What is RAG?", "RAG grounds answers in evidence.", 42, 125.5, path)
    with sqlite3.connect(path) as connection:
        row = connection.execute("SELECT session_id,query,tokens,latency_ms FROM logs").fetchone()
    print("=== Background Interaction Logging ===")
    print(f"Database:   {path}")
    print(f"Session:    {row[0]}")
    print(f"Query:      {row[1]}")
    print(f"Tokens:     {row[2]}")
    print(f"Latency:    {row[3]} ms")
    print("Background-task compatible: True")

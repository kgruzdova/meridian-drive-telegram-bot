import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict
from pathlib import Path

from .domain import Draft, Session


class Store:
    """One short-lived connection per operation; no network or raw-text logging."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                "CREATE TABLE IF NOT EXISTS sessions (chat_id INTEGER PRIMARY KEY, body TEXT NOT NULL)"
            )

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            yield db

    def load(self, chat_id: int) -> Session:
        with self.connect() as db:
            row = db.execute("SELECT body FROM sessions WHERE chat_id=?", (chat_id,)).fetchone()
        if row is None:
            return Session()
        body = json.loads(row[0])
        body["drafts"] = {k: Draft(**v) for k, v in body.get("drafts", {}).items()}
        return Session(**body)

    def save(self, chat_id: int, session: Session) -> None:
        payload = json.dumps(asdict(session), ensure_ascii=False)
        with self.connect() as db:
            db.execute(
                "INSERT INTO sessions(chat_id, body) VALUES(?, ?) "
                "ON CONFLICT(chat_id) DO UPDATE SET body=excluded.body",
                (chat_id, payload),
            )

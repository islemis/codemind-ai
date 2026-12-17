"""
Historique des conversations (SQLite, sans dependance externe).

Tables :
  conversations(id, project_path, title, created_at, updated_at)
  messages(id, conversation_id, role, content, sources, tools_used, created_at,
           auto_search)
"""
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "codemind.db"

# Nombre de messages precedents envoyes au LLM (5 questions + 5 reponses)
HISTORY_LIMIT = 10


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with _connect() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                project_path TEXT NOT NULL,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL
                    REFERENCES conversations(id) ON DELETE CASCADE,
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                sources TEXT,
                tools_used TEXT,
                created_at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_messages_conversation
                ON messages(conversation_id, id);
            CREATE INDEX IF NOT EXISTS idx_conversations_project
                ON conversations(project_path, updated_at);
        """)
        # auto_search : 1 si CodeMind a lance search_code lui-meme avant le LLM.
        # Colonne ajoutee ensuite : NULL pour les messages plus anciens.
        columns = {row["name"] for row in conn.execute("PRAGMA table_info(messages)")}
        if "auto_search" not in columns:
            conn.execute("ALTER TABLE messages ADD COLUMN auto_search INTEGER")


def create_conversation(project_path: str, first_question: str) -> str:
    conversation_id = str(uuid.uuid4())
    title = " ".join(first_question.split())[:80] or "New conversation"
    now = _now()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO conversations VALUES (?, ?, ?, ?, ?)",
            (conversation_id, project_path, title, now, now),
        )
    return conversation_id


def get_conversation(conversation_id: str) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
        ).fetchone()
    return dict(row) if row else None


def list_conversations(project_path: str | None = None) -> list[dict]:
    query = """
        SELECT c.*, COUNT(m.id) AS message_count
        FROM conversations c LEFT JOIN messages m ON m.conversation_id = c.id
    """
    params: tuple = ()
    if project_path:
        query += " WHERE c.project_path = ?"
        params = (project_path,)
    query += " GROUP BY c.id ORDER BY c.updated_at DESC"
    with _connect() as conn:
        return [dict(row) for row in conn.execute(query, params)]


def add_message(conversation_id: str, role: str, content: str,
                sources: list | None = None, tools_used: list | None = None,
                auto_search: bool | None = None):
    now = _now()
    with _connect() as conn:
        conn.execute(
            "INSERT INTO messages (conversation_id, role, content, sources, tools_used, "
            "created_at, auto_search) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (conversation_id, role, content,
             json.dumps(sources) if sources is not None else None,
             json.dumps(tools_used) if tools_used is not None else None,
             now,
             int(auto_search) if auto_search is not None else None),
        )
        conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))


def get_messages(conversation_id: str, limit: int | None = None) -> list[dict]:
    """Messages dans l'ordre chronologique ; limit = les N derniers."""
    with _connect() as conn:
        if limit:
            rows = conn.execute(
                "SELECT * FROM (SELECT * FROM messages WHERE conversation_id = ? "
                "ORDER BY id DESC LIMIT ?) ORDER BY id",
                (conversation_id, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id",
                (conversation_id,),
            ).fetchall()
    messages = []
    for row in rows:
        item = dict(row)
        item["sources"] = json.loads(item["sources"]) if item["sources"] else []
        item["tools_used"] = json.loads(item["tools_used"]) if item["tools_used"] else []
        if item["auto_search"] is None:
            # Message plus ancien que la colonne : a l'epoque, chaque reponse
            # commencait par un search_code lance automatiquement par CodeMind
            item["auto_search"] = item["role"] == "assistant" and item["tools_used"][:1] == ["search_code"]
        item["auto_search"] = bool(item["auto_search"])
        messages.append(item)
    return messages


def delete_conversation(conversation_id: str) -> bool:
    with _connect() as conn:
        cursor = conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
    return cursor.rowcount > 0


def delete_conversations_for_project(project_path: str) -> int:
    """Supprimer toutes les conversations d'un projet (projet retire)."""
    with _connect() as conn:
        cursor = conn.execute("DELETE FROM conversations WHERE project_path = ?", (project_path,))
    return cursor.rowcount


init_db()

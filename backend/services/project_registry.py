"""
Registre des projets CodeMind (SQLite, meme base que l'historique).

Un projet = un dossier de code (local ou clone GitHub) identifie par un
project_id stable. Le chemin reste un detail interne : l'API et le
frontend utilisent l'identifiant.

Table projects :
  id              "prj_" + 12 hex, identifiant public
  name            nom affiche
  source_type     'local' | 'github'
  local_path      chemin absolu reel (unique) -> cle "project_path" dans Qdrant
  github_url      https://github.com/owner/repo (GitHub uniquement)
  branch          branche clonee (GitHub)
  visibility      'public' | 'private' (GitHub)
  auth_provider   fournisseur d'identifiants utilise pour un depot prive
  head_commit     commit actuellement dans le dossier clone
  indexed_commit  commit exact du dernier index reussi
  status          'registered' | 'queued' | 'indexing' | 'indexed' | 'failed'
  status_message  detail (etape, erreur)
  file_count      fichiers indexes
  chunk_count     chunks indexes
  index_version   version d'index active dans Qdrant
  last_indexed_at date du dernier index reussi (UTC ISO)
  owner_id        proprietaire ('local' aujourd'hui ; utilisateur GitHub App plus tard)
  created_at, updated_at
"""
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

from backend.services.history_service import DB_PATH

LOCAL_OWNER = "local"

COLUMNS = (
    "id", "name", "source_type", "local_path", "github_url", "branch",
    "visibility", "auth_provider", "head_commit", "indexed_commit",
    "status", "status_message", "file_count", "chunk_count", "index_version",
    "last_indexed_at", "owner_id", "created_at", "updated_at",
)

STATUSES = {"registered", "queued", "indexing", "indexed", "failed"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def _connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_registry():
    with _connect() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                source_type TEXT NOT NULL CHECK (source_type IN ('local', 'github')),
                local_path TEXT NOT NULL UNIQUE,
                github_url TEXT,
                branch TEXT,
                visibility TEXT,
                auth_provider TEXT,
                head_commit TEXT,
                indexed_commit TEXT,
                status TEXT NOT NULL DEFAULT 'registered',
                status_message TEXT,
                file_count INTEGER NOT NULL DEFAULT 0,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                index_version TEXT,
                last_indexed_at TEXT,
                owner_id TEXT NOT NULL DEFAULT 'local',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
        """)
        _ensure_github_unique_index(conn)


def _ensure_github_unique_index(conn):
    """Un depot GitHub + une branche = un seul projet, sans tenir compte des
    majuscules de l'URL : GitHub ignore la casse de owner/repo.
    La branche, elle, reste sensible a la casse (comme dans Git)."""
    try:
        conn.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_projects_github_nocase
                ON projects(owner_id, github_url COLLATE NOCASE, branch)
                WHERE github_url IS NOT NULL
        """)
    except sqlite3.IntegrityError:
        # Doublons deja presents (meme depot, casse differente) : ancien index garde
        print("[registry] GitHub projects differing only by URL case exist; "
              "keeping the case-sensitive unique index.")
        conn.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_projects_github
                ON projects(owner_id, github_url, branch)
                WHERE github_url IS NOT NULL
        """)
        return
    # Remplace l'ancien index sensible a la casse
    conn.execute("DROP INDEX IF EXISTS idx_projects_github")


def new_project_id() -> str:
    return "prj_" + uuid.uuid4().hex[:12]


def create_project(**fields) -> dict:
    now = _now()
    data = {
        "id": fields.pop("id", None) or new_project_id(),
        "status": "registered",
        "file_count": 0,
        "chunk_count": 0,
        "owner_id": LOCAL_OWNER,
        "created_at": now,
        "updated_at": now,
        **fields,
    }
    unknown = set(data) - set(COLUMNS)
    if unknown:
        raise ValueError(f"Unknown project fields: {sorted(unknown)}")
    keys = list(data)
    with _connect() as conn:
        conn.execute(
            f"INSERT INTO projects ({', '.join(keys)}) VALUES ({', '.join('?' for _ in keys)})",
            [data[k] for k in keys],
        )
    return get_project(data["id"])


def update_project(project_id: str, **fields) -> dict | None:
    unknown = set(fields) - set(COLUMNS)
    if unknown:
        raise ValueError(f"Unknown project fields: {sorted(unknown)}")
    if "status" in fields and fields["status"] not in STATUSES:
        raise ValueError(f"Invalid status: {fields['status']}")
    fields["updated_at"] = _now()
    with _connect() as conn:
        conn.execute(
            f"UPDATE projects SET {', '.join(f'{k} = ?' for k in fields)} WHERE id = ?",
            [*fields.values(), project_id],
        )
    return get_project(project_id)


def get_project(project_id: str, owner_id: str = LOCAL_OWNER) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM projects WHERE id = ? AND owner_id = ?", (project_id, owner_id)
        ).fetchone()
    return dict(row) if row else None


def find_by_path(local_path: str, owner_id: str = LOCAL_OWNER) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM projects WHERE local_path = ? AND owner_id = ?", (local_path, owner_id)
        ).fetchone()
    return dict(row) if row else None


def find_github(github_url: str, branch: str, owner_id: str = LOCAL_OWNER) -> dict | None:
    with _connect() as conn:
        row = conn.execute(
            # URL sans tenir compte de la casse, branche exacte
            "SELECT * FROM projects WHERE github_url = ? COLLATE NOCASE "
            "AND branch = ? AND owner_id = ?",
            (github_url, branch, owner_id),
        ).fetchone()
    return dict(row) if row else None


def list_projects(owner_id: str = LOCAL_OWNER) -> list[dict]:
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM projects WHERE owner_id = ? ORDER BY name COLLATE NOCASE", (owner_id,)
        ).fetchall()
    return [dict(r) for r in rows]


def delete_project(project_id: str) -> bool:
    with _connect() as conn:
        cursor = conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))
    return cursor.rowcount > 0


def recover_interrupted_jobs():
    """Au demarrage : une indexation en cours lors de l'arret n'a pas abouti.
    L'index precedent (s'il existe) est toujours valide dans Qdrant."""
    with _connect() as conn:
        conn.execute("""
            UPDATE projects
            SET status = CASE WHEN chunk_count > 0 THEN 'indexed' ELSE 'failed' END,
                status_message = 'Indexing was interrupted (server restarted). '
                                 || CASE WHEN chunk_count > 0
                                         THEN 'The previous index is still used.'
                                         ELSE 'Run indexing again.' END,
                updated_at = ?
            WHERE status IN ('queued', 'indexing')
        """, (_now(),))


init_registry()

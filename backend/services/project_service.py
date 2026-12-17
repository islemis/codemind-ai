"""
Gestion des projets : enregistrement (local / GitHub), indexation en
arriere-plan, reindexation sure, suppression.

Le pipeline existant est reutilise tel quel :
  scan_project_files -> analyze_project (LangChain) -> Jina -> Qdrant
  (collection partagee codemind_code_jina, isolee par "project_path").
"""
import hashlib
import queue
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from backend.analyzers.chunking_analyzer import ALIASES, SUPPORTED_LANGUAGES, analyze_project
from backend.analyzers.file_scanner import scan_project_files
from backend.local_project_service import REPOS_DIR, resolve_allowed_path
from backend.services import github_service, history_service, project_registry as registry
from backend.services.qdrant_service import (
    delete_project_index,
    indexed_project_paths,
    project_index_stats,
    replace_project_index,
)

# Garde-fou : au-dela, l'indexation CPU prendrait des heures
MAX_INDEX_FILES = 3000


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ======================================
# VALIDATION D'UN DOSSIER
# ======================================

def count_source_files(root: Path, limit: int = MAX_INDEX_FILES + 1) -> dict:
    """Fichiers texte acceptes par le scanner, dont fichiers de code connus."""
    total = source = 0
    for path in scan_project_files(str(root)):
        total += 1
        extension = path.suffix.lower()
        if ALIASES.get(extension, extension.lstrip(".")) in SUPPORTED_LANGUAGES:
            source += 1
        if total >= limit:
            break
    return {"text_files": total, "source_files": source}


def _require_source_files(root: Path):
    counts = count_source_files(root)
    if counts["source_files"] == 0:
        raise ValueError("No supported source files found in this folder.")
    if counts["text_files"] > MAX_INDEX_FILES:
        raise ValueError(
            f"This project has more than {MAX_INDEX_FILES} files: too large to index on this machine."
        )
    return counts


# ======================================
# ENREGISTREMENT
# ======================================

def public_view(project: dict) -> dict:
    """Donnees renvoyees par l'API (le chemin d'un clone GitHub est interne)."""
    view = dict(project)
    view["chat_ready"] = project["chunk_count"] > 0
    view["progress"] = _progress.get(project["id"])
    # Resultat de la derniere indexation (memoire seulement) : chunks
    # recalcules / reutilises, affiche par l'interface a la fin
    view["last_index"] = _last_index.get(project["id"])
    if project["source_type"] == "github":
        view["local_path"] = None
    return view


def register_local(path: str, name: str | None = None) -> tuple[dict, bool]:
    root = resolve_allowed_path(path)
    if root.is_relative_to(REPOS_DIR):
        raise ValueError("This folder is managed by CodeMind: import it as a GitHub repository.")

    existing = registry.find_by_path(str(root))
    if existing:
        return existing, False

    _require_source_files(root)

    # Un index existe deja dans Qdrant (ex : AlloService) : le reutiliser
    stats = project_index_stats(str(root))
    project = registry.create_project(
        name=(name or root.name).strip()[:100],
        source_type="local",
        local_path=str(root),
        status="indexed" if stats["chunks"] else "registered",
        status_message="Existing index found in Qdrant." if stats["chunks"] else None,
        file_count=stats["files"],
        chunk_count=stats["chunks"],
    )
    return project, True


def import_github(url: str, branch: str | None = None, name: str | None = None) -> tuple[dict, bool]:
    info = github_service.inspect_repository(url)
    if not info["accessible"]:
        raise github_service.GitHubError(info.get("error_code", "auth_required"), info["message"])

    branch = github_service.validate_branch(branch or info["branch_hint"] or info["default_branch"] or "")
    if info["branches"] and branch not in info["branches"]:
        raise github_service.GitHubError("invalid_branch", f"Branch '{branch}' does not exist in this repository.")

    existing = registry.find_github(info["url"], branch)
    if existing:
        return existing, False

    project_id = registry.new_project_id()
    destination = REPOS_DIR / project_id
    head = github_service.clone_repository(info["url"], branch, destination, info["auth_provider"])
    try:
        _require_source_files(destination)
        label = info["repo"] if branch == info["default_branch"] else f"{info['repo']} ({branch})"
        project = registry.create_project(
            id=project_id,
            name=(name or label).strip()[:100],
            source_type="github",
            local_path=str(destination),
            github_url=info["url"],
            branch=branch,
            visibility="private" if info["visibility"] == "private" else "public",
            auth_provider=info["auth_provider"],
            head_commit=head,
        )
    except Exception:
        github_service.remove_clone(destination)
        raise
    return project, True


def import_existing_indexes() -> list[dict]:
    """Compatibilite : enregistrer les projets deja indexes avant le registre
    (ex : AlloService), sans recalculer leurs embeddings."""
    imported = []
    for path in sorted(indexed_project_paths()):
        try:
            root = resolve_allowed_path(path)
        except ValueError:
            continue
        if root.is_relative_to(REPOS_DIR) or registry.find_by_path(str(root)):
            continue
        stats = project_index_stats(str(root))
        imported.append(registry.create_project(
            name=root.name,
            source_type="local",
            local_path=str(root),
            status="indexed",
            status_message="Existing index found in Qdrant.",
            file_count=stats["files"],
            chunk_count=stats["chunks"],
        ))
    return imported


# ======================================
# INDEXATION EN ARRIERE-PLAN
# ======================================

_jobs: "queue.Queue[tuple[str, bool]]" = queue.Queue()
_progress: dict[str, dict] = {}
_last_index: dict[str, dict] = {}
_jobs_lock = threading.Lock()

STAGE_LABELS = {
    "queued": "Waiting for another indexing job",
    "updating": "Fetching the latest commit from GitHub",
    "scanning": "Scanning and chunking files",
    "comparing": "Comparing with the existing index",
    "embedding": "Computing Jina embeddings",
    "saving": "Saving chunks to Qdrant",
    "cleaning": "Removing stale chunks",
}


def _set_stage(project_id: str, stage: str, count: int | None = None):
    _progress[project_id] = {
        **_progress.get(project_id, {}),
        "stage": stage,
        "label": STAGE_LABELS.get(stage, stage),
        "count": count,
        "stage_started_at": _now(),
    }
    registry.update_project(project_id, status_message=STAGE_LABELS.get(stage, stage))


def enqueue_index(project_id: str, update_source: bool = True) -> dict:
    with _jobs_lock:
        project = registry.get_project(project_id)
        if project is None:
            raise KeyError(project_id)
        if project["status"] in {"queued", "indexing"}:
            return project
        project = registry.update_project(
            project_id, status="queued", status_message=STAGE_LABELS["queued"]
        )
        _progress[project_id] = {"stage": "queued", "label": STAGE_LABELS["queued"],
                                 "started_at": _now(), "count": None}
        _jobs.put((project_id, update_source))
    return project


def _worker():
    while True:
        project_id, update_source = _jobs.get()
        try:
            run_index(project_id, update_source)
        finally:
            _progress.pop(project_id, None)
            _jobs.task_done()


def _skip_identical_files(root: Path, components: list[dict]) -> tuple[list[dict], int]:
    """Un fichier au contenu identique a un autre n'est indexe qu'une fois.
    Le fichier garde (premier par ordre alphabetique) liste ses copies dans
    "duplicate_files" : le LLM sait ainsi qu'elles existent."""
    groups: dict[str, list[str]] = {}
    for file in sorted({component["file"] for component in components}):
        try:
            digest = hashlib.sha256((root / file).read_bytes()).hexdigest()
        except OSError:
            digest = f"unreadable:{file}"   # garde tel quel
        groups.setdefault(digest, []).append(file)

    copies = {files[0]: files[1:] for files in groups.values()}
    kept = []
    for component in components:
        if component["file"] not in copies:
            continue   # copie d'un fichier deja indexe
        if copies[component["file"]]:
            component = {**component, "duplicate_files": copies[component["file"]]}
        kept.append(component)
    return kept, sum(len(files) - 1 for files in groups.values())


def run_index(project_id: str, update_source: bool = True) -> dict:
    """Indexer ou reindexer un projet (sans toucher aux autres projets).
    Seuls les chunks nouveaux ou modifies sont recalcules par Jina."""
    project = registry.get_project(project_id)
    if project is None:
        raise KeyError(project_id)

    _last_index.pop(project_id, None)
    started = time.perf_counter()
    stage = {"name": "scanning"}

    def on_stage(name, count=None):
        stage["name"] = name
        _set_stage(project_id, name, count)

    registry.update_project(project_id, status="indexing")
    try:
        root = resolve_allowed_path(project["local_path"])
        head = None
        if project["source_type"] == "github":
            if update_source:
                on_stage("updating")
                head = github_service.update_repository(root, project["branch"], project["auth_provider"])
            else:
                head = github_service.current_commit(root)
            registry.update_project(project_id, head_commit=head)

        on_stage("scanning")
        components = analyze_project(str(root))
        files = len({c["file"] for c in components})
        if files > MAX_INDEX_FILES:
            raise ValueError(f"Too many files ({files} > {MAX_INDEX_FILES}).")
        components, duplicates = _skip_identical_files(root, components)

        result = replace_project_index(str(root), components, on_stage)

        stats = project_index_stats(str(root))   # verification dans Qdrant
        seconds = time.perf_counter() - started
        _last_index[project_id] = {
            "embedded": result["embedded"],
            "reused": result["reused"],
            "stale_removed": result["stale_removed"],
            "duplicate_files": duplicates,
            "seconds": round(seconds),
        }
        message = (
            f"Indexed {stats['chunks']} chunks from {stats['files']} files in {seconds:.0f}s: "
            f"{result['embedded']} new or modified, {result['reused']} unchanged; "
            f"{result['stale_removed']} stale chunks removed"
        )
        if duplicates:
            message += f"; {duplicates} duplicate files skipped (same content as another file)"
        return registry.update_project(
            project_id,
            status="indexed",
            status_message=message + ".",
            file_count=stats["files"],
            chunk_count=stats["chunks"],
            index_version=result["index_version"],
            indexed_commit=head,
            last_indexed_at=_now(),
        )
    except Exception as error:   # noqa: BLE001 - toute erreur doit etre rapportee
        message = github_service.sanitize(str(error)) or type(error).__name__
        current = registry.get_project(project_id) or project
        if stage["name"] in {"saving", "cleaning"}:
            detail = "The index may be partially updated: run reindexing again."
        elif current["chunk_count"]:
            detail = "The previous index is kept and still used for chat."
        else:
            detail = "Nothing was indexed."
        print(f"[index] {project_id} failed at '{stage['name']}': {message}")
        return registry.update_project(
            project_id,
            status="indexed" if current["chunk_count"] else "failed",
            status_message=f"Indexing failed at step '{stage['name']}': {message}. {detail}",
        )


def start_worker():
    registry.recover_interrupted_jobs()
    threading.Thread(target=_worker, name="codemind-indexer", daemon=True).start()


# ======================================
# SUPPRESSION
# ======================================

def delete_index(project: dict) -> int:
    if project["status"] in {"queued", "indexing"}:
        raise ValueError("This project is being indexed. Wait for the end of indexing.")
    removed = delete_project_index(project["local_path"])
    registry.update_project(
        project["id"], status="registered", status_message="Index deleted.",
        file_count=0, chunk_count=0, index_version=None, indexed_commit=None,
    )
    return removed


def unregister(project: dict) -> dict:
    """Retirer un projet : son index, ses conversations et (GitHub) son clone.
    Les fichiers d'un projet local ne sont jamais modifies."""
    removed = delete_index(project)
    conversations = history_service.delete_conversations_for_project(project["local_path"])
    if project["source_type"] == "github":
        github_service.remove_clone(Path(project["local_path"]))
    registry.delete_project(project["id"])
    return {"chunks_removed": removed, "conversations_removed": conversations}

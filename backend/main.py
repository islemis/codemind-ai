import os
import re
from contextlib import asynccontextmanager

import groq
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.local_project_service import load_local_project
from backend.services.qdrant_service import search_components
from backend.services.chat_service import chat_with_code
from backend.services import (
    github_service,
    history_service,
    project_registry as registry,
    project_service,
)
from backend.services.github_service import GitHubError


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Indexations interrompues par un arret -> statut corrige, puis worker
    project_service.start_worker()
    # Compatibilite : les projets deja indexes (ex : AlloService) sont enregistres
    try:
        for project in project_service.import_existing_indexes():
            print(f"[projects] registered existing index: {project['name']} ({project['id']})")
    except Exception as error:   # Qdrant arrete : l'API demarre quand meme
        print(f"[projects] could not read existing indexes: {error}")
    yield


app = FastAPI(title="CodeMind AI", lifespan=lifespan)

# Le frontend tourne a part (python frontend/app.py, port 8501) :
# autoriser ses appels vers l'API
FRONTEND_ORIGINS = os.getenv(
    "CODEMIND_FRONTEND_ORIGINS",
    "http://localhost:8501,http://127.0.0.1:8501"
).split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=FRONTEND_ORIGINS,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)


# ======================================
# MODELES
# ======================================

# Modèle pour sélectionner un projet local (routes historiques)
class ProjectRequest(BaseModel):
    project_path: str


# Modèle pour rechercher dans Qdrant
class SearchRequest(ProjectRequest):
    query: str
    top_k: int = Field(default=7, ge=1, le=20)


class QueryRequest(BaseModel):
    query: str
    top_k: int = Field(default=7, ge=1, le=20)


# Modèle pour poser une question au chatbot
class ChatRequest(BaseModel):
    question: str
    # Nouveau : identifiant du projet (recommande)
    project_id: str | None = None
    # Ancien : chemin du projet (garde pour compatibilite)
    project_path: str | None = None
    top_k: int = Field(default=7, ge=1, le=20)
    # Absent = nouvelle conversation ; sinon on continue celle-ci
    conversation_id: str | None = None


class LocalProjectRequest(BaseModel):
    path: str
    name: str | None = Field(default=None, max_length=100)
    index: bool = False


class GitHubImportRequest(BaseModel):
    url: str
    branch: str | None = None
    name: str | None = Field(default=None, max_length=100)
    index: bool = True


class IndexRequest(BaseModel):
    # GitHub : recuperer le dernier commit de la branche avant d'indexer
    update_source: bool = True


# ======================================
# OUTILS
# ======================================

GITHUB_STATUS = {
    "invalid_url": 400, "invalid_branch": 400, "auth_required": 401,
    "forbidden": 403, "not_found": 404, "network": 502, "git_error": 502,
    "timeout": 504, "too_large": 413,
}


def _http_error(error: Exception) -> HTTPException:
    if isinstance(error, GitHubError):
        return HTTPException(
            status_code=GITHUB_STATUS.get(error.code, 400),
            detail={"code": error.code, "message": str(error)},
        )
    return HTTPException(status_code=400, detail=str(error))


def _project_or_404(project_id: str) -> dict:
    project = registry.get_project(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail="Project not found.")
    return project


def _require_confirmation(project: dict, confirm: str | None):
    """Suppression : l'appelant doit renvoyer le nom ou l'id du projet."""
    if confirm not in {project["name"], project["id"]}:
        raise HTTPException(
            status_code=400,
            detail="Confirmation required: pass ?confirm=<project name> to delete.",
        )


def _is_local_client(request: Request) -> bool:
    return request.client is not None and request.client.host in {"127.0.0.1", "::1", "localhost"}


# Vérifier que l'API fonctionne
@app.get("/")
def health():
    return {
        "message": "CodeMind AI is running"
    }


# ======================================
# PROJETS
# ======================================

@app.get("/projects")
def list_projects():
    return {"projects": [project_service.public_view(p) for p in registry.list_projects()]}


@app.post("/projects/local")
def add_local_project(request: LocalProjectRequest):
    try:
        project, created = project_service.register_local(request.path, request.name)
    except ValueError as error:
        raise _http_error(error) from error
    if request.index and project["chunk_count"] == 0:
        project = project_service.enqueue_index(project["id"])
    return {"created": created, "project": project_service.public_view(project)}


@app.post("/projects/github")
def import_github_project(request: GitHubImportRequest):
    try:
        project, created = project_service.import_github(request.url, request.branch, request.name)
    except ValueError as error:
        raise _http_error(error) from error
    if request.index and project["chunk_count"] == 0 and project["status"] not in {"queued", "indexing"}:
        project = project_service.enqueue_index(project["id"], update_source=False)
    return {"created": created, "project": project_service.public_view(project)}


# Analyser et indexer un projet (route historique, par chemin, synchrone)
@app.post("/projects/index")
def index_project(request: ProjectRequest):
    try:
        project, _ = project_service.register_local(request.project_path)
        if project["status"] in {"queued", "indexing"}:
            raise ValueError("This project is already being indexed.")
        project = project_service.run_index(project["id"], update_source=False)
    except ValueError as error:
        raise _http_error(error) from error
    if project["status"] != "indexed" or not project["last_indexed_at"]:
        raise HTTPException(status_code=500, detail=project["status_message"])
    return {
        "message": "Project indexed successfully",
        "project_id": project["id"],
        "project_name": project["name"],
        "total_components": project["chunk_count"],
        "index": {"files": project["file_count"], "index_version": project["index_version"]},
    }


# Tester directement la recherche dans Qdrant (route historique, par chemin)
@app.post("/projects/search")
def search_project(request: SearchRequest):
    try:
        project = load_local_project(request.project_path)
        results = search_components(project["project_path"], request.query, top_k=request.top_k)
        return {"results": results}
    except ValueError as error:
        raise _http_error(error) from error


@app.get("/projects/{project_id}")
def get_project(project_id: str):
    return {"project": project_service.public_view(_project_or_404(project_id))}


@app.get("/projects/{project_id}/status")
def project_status(project_id: str):
    project = project_service.public_view(_project_or_404(project_id))
    return {key: project[key] for key in (
        "id", "status", "status_message", "progress", "file_count", "chunk_count",
        "chat_ready", "indexed_commit", "head_commit", "last_indexed_at",
    )}


@app.post("/projects/{project_id}/index")
def index_registered_project(project_id: str, request: IndexRequest | None = Body(default=None)):
    _project_or_404(project_id)
    update_source = request.update_source if request else True
    return {"project": project_service.public_view(
        project_service.enqueue_index(project_id, update_source=update_source)
    )}


@app.post("/projects/{project_id}/reindex")
def reindex_project(project_id: str, request: IndexRequest | None = Body(default=None)):
    return index_registered_project(project_id, request)


@app.post("/projects/{project_id}/search")
def search_registered_project(project_id: str, request: QueryRequest):
    project = _project_or_404(project_id)
    try:
        results = search_components(project["local_path"], request.query, top_k=request.top_k)
    except ValueError as error:
        raise _http_error(error) from error
    return {"project_id": project_id, "results": results}


@app.delete("/projects/{project_id}/index")
def delete_registered_index(project_id: str, confirm: str | None = None):
    project = _project_or_404(project_id)
    _require_confirmation(project, confirm)
    try:
        removed = project_service.delete_index(project)
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return {"project_id": project_id, "chunks_removed": removed}


@app.delete("/projects/{project_id}")
def delete_registered_project(project_id: str, confirm: str | None = None):
    project = _project_or_404(project_id)
    _require_confirmation(project, confirm)
    try:
        result = project_service.unregister(project)
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return {"project_id": project_id, "deleted": True, **result}


# ======================================
# GITHUB
# ======================================

@app.get("/github/inspect")
def inspect_github(url: str):
    """Public / prive, acces, branches : avant l'import."""
    try:
        info = github_service.inspect_repository(url)
    except ValueError as error:
        raise _http_error(error) from error
    existing = [
        {"id": p["id"], "name": p["name"], "branch": p["branch"]}
        # GitHub ignore la casse de owner/repo
        for p in registry.list_projects()
        if (p["github_url"] or "").lower() == info["url"].lower()
    ]
    return {**info, "already_imported": existing}


@app.get("/github/auth")
def github_auth_status():
    return github_service.auth_status()


@app.post("/github/connect")
def connect_github(request: Request):
    """Ouvre la connexion Git Credential Manager sur CE poste (local seulement)."""
    if not _is_local_client(request):
        raise HTTPException(status_code=403, detail="GitHub connection is only available on the local machine.")
    try:
        return github_service.start_gcm_login()
    except ValueError as error:
        raise _http_error(error) from error


# ======================================
# CHAT
# ======================================

def _resolve_chat_project(request: ChatRequest) -> tuple[str, str]:
    """(chemin, nom) du projet de la question (par id, ou ancien chemin)."""
    if request.project_id:
        project = _project_or_404(request.project_id)
        if project["chunk_count"] == 0:
            raise HTTPException(
                status_code=409,
                detail="This project is not indexed yet. Index it before chatting.",
            )
        return project["local_path"], project["name"]
    if request.project_path:
        project = load_local_project(request.project_path)
        return project["project_path"], project["project_name"]
    raise ValueError("project_id is required.")


# Poser une question à CodeMind AI
@app.post("/chat")
def chat_project(request: ChatRequest):

    try:
        project_path, project_name = _resolve_chat_project(request)

        # 1. Retrouver ou creer la conversation
        if request.conversation_id:
            conversation = history_service.get_conversation(
                request.conversation_id
            )
            if conversation is None:
                raise HTTPException(status_code=404, detail="Conversation not found.")
            # Jamais l'historique d'un autre projet
            if conversation["project_path"] != project_path:
                raise ValueError("Conversation belongs to another project.")
            conversation_id = request.conversation_id
            history = history_service.get_messages(
                conversation_id, limit=history_service.HISTORY_LIMIT
            )
        else:
            if not request.question.strip():
                raise ValueError("Question cannot be empty.")
            # Creee seulement apres une reponse reussie (pas de conversation vide)
            conversation_id = None
            history = []

        # 2. Repondre avec les derniers messages comme contexte
        # (outils reconstruits pour CE projet a chaque question)
        result = chat_with_code(
            project_path,
            request.question,
            top_k=request.top_k,
            history=history,
            project_name=project_name,
        )

        # 3. Enregistrer la question et la reponse
        if conversation_id is None:
            conversation_id = history_service.create_conversation(
                project_path, request.question
            )
        history_service.add_message(conversation_id, "user", request.question)
        history_service.add_message(
            conversation_id, "assistant", result["answer"],
            sources=result["sources"], tools_used=result["tools_used"],
            auto_search=result["auto_search"]
        )

        return {"conversation_id": conversation_id, "project_id": request.project_id, **result}

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    # Erreurs du LLM Groq : message clair au lieu d'une erreur 500
    except groq.RateLimitError as error:
        raise HTTPException(
            status_code=429,
            detail="Limite Groq atteinte (requetes ou tokens). "
                   "Reessaie plus tard. Detail : " + _groq_message(error)
        ) from error
    except groq.APIStatusError as error:
        status = 413 if error.status_code == 413 else 502
        raise HTTPException(
            status_code=status,
            detail="Erreur du LLM Groq : " + _groq_message(error)
        ) from error
    except groq.APIConnectionError as error:
        raise HTTPException(
            status_code=503,
            detail="Impossible de joindre Groq (connexion internet ?)."
        ) from error


def _groq_message(error: Exception) -> str:
    body = getattr(error, "body", None)
    message = str(error)
    if isinstance(body, dict):
        message = (body.get("error") or {}).get("message") or message
    # Ne pas renvoyer l'identifiant de l'organisation Groq au client
    return re.sub(r" in organization `[^`]*`", "", message)


# ======================================
# HISTORIQUE DES CONVERSATIONS
# ======================================

@app.get("/conversations")
def list_conversations(project_id: str | None = None, project_path: str | None = None):
    if project_id:
        project_path = _project_or_404(project_id)["local_path"]
    elif project_path:
        try:
            project_path = load_local_project(project_path)["project_path"]
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error
    return {"conversations": history_service.list_conversations(project_path)}


@app.get("/conversations/{conversation_id}")
def get_conversation(conversation_id: str):
    conversation = history_service.get_conversation(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {
        **conversation,
        "messages": history_service.get_messages(conversation_id)
    }


@app.delete("/conversations/{conversation_id}")
def delete_conversation(conversation_id: str):
    if not history_service.delete_conversation(conversation_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return {"deleted": conversation_id}

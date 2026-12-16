
from pathlib import Path

import os
import re

import groq
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from qdrant_client import models

from backend.local_project_service import load_local_project
from backend.analyzers.chunking_analyzer import analyze_project

from backend.services.qdrant_service import (
    client,
    COLLECTION_NAME,
    index_components,
    search_components,
)

from backend.services.chat_service import chat_with_code
from backend.services import history_service


app = FastAPI(title="CodeMind AI")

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


# Modèle pour sélectionner un projet local
class ProjectRequest(BaseModel):
    project_path: str


# Modèle pour rechercher dans Qdrant
class SearchRequest(ProjectRequest):
    query: str
    top_k: int = Field(default=7, ge=1, le=20)


# Modèle pour poser une question au chatbot
class ChatRequest(ProjectRequest):
    question: str
    top_k: int = Field(default=7, ge=1, le=20)
    # Absent = nouvelle conversation ; sinon on continue celle-ci
    conversation_id: str | None = None


# Vérifier que l'API fonctionne
@app.get("/")
def health():
    return {
        "message": "CodeMind AI is running"
    }


# Analyser et indexer un projet
@app.post("/projects/index")
def index_project(request: ProjectRequest):

    try:
        # 1. Vérifier que le projet local est autorisé
        project = load_local_project(
            request.project_path
        )

        project_path = str(
            Path(project["project_path"]).resolve()
        )

        # 2. Analyser le projet avec LangChain
        components = analyze_project(project_path)

        if not components:
            raise ValueError(
                "No text chunks found in this project."
            )

        # 3. Supprimer les anciens chunks
        # uniquement pour ce projet
        if client.collection_exists(COLLECTION_NAME):

            client.delete(
                collection_name=COLLECTION_NAME,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="project_path",
                                match=models.MatchValue(
                                    value=project_path
                                )
                            )
                        ]
                    )
                ),
                wait=True
            )

        # 4. Générer les embeddings
        # et enregistrer les chunks dans Qdrant
        result = index_components(
            project_path,
            components
        )

        return {
            "message": "Project indexed successfully",
            "project_name": project["project_name"],
            "total_components": len(components),
            "index": result
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error


# Tester directement la recherche dans Qdrant
@app.post("/projects/search")
def search_project(request: SearchRequest):

    try:
        project = load_local_project(
            request.project_path
        )

        results = search_components(
            project["project_path"],
            request.query,
            top_k=request.top_k
        )

        return {
            "results": results
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error


# Poser une question à CodeMind AI
@app.post("/chat")
def chat_project(request: ChatRequest):

    try:
        project = load_local_project(
            request.project_path
        )

        project_path = project["project_path"]

        # 1. Retrouver ou creer la conversation
        if request.conversation_id:
            conversation = history_service.get_conversation(
                request.conversation_id
            )
            if conversation is None:
                raise HTTPException(status_code=404, detail="Conversation not found.")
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
        result = chat_with_code(
            project_path,
            request.question,
            top_k=request.top_k,
            history=history
        )

        # 3. Enregistrer la question et la reponse
        if conversation_id is None:
            conversation_id = history_service.create_conversation(
                project_path, request.question
            )
        history_service.add_message(conversation_id, "user", request.question)
        history_service.add_message(
            conversation_id, "assistant", result["answer"],
            sources=result["sources"], tools_used=result["tools_used"]
        )

        return {"conversation_id": conversation_id, **result}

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


# Historique des conversations
@app.get("/conversations")
def list_conversations(project_path: str | None = None):
    if project_path:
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

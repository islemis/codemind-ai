"""
Dossiers de projets autorises.

CodeMind ne lit que des projets places sous une racine autorisee :
  - CODEMIND_PROJECTS_DIR   (defaut : ~/Desktop/projects, comme avant)
  - CODEMIND_REPOS_DIR      (depots GitHub clones par CodeMind)
  - CODEMIND_ALLOWED_ROOTS  (racines supplementaires, separees par ';' sous Windows)

Cela protege contre la lecture de dossiers arbitraires (ex : C:\\Windows,
le dossier utilisateur entier) et contre les chemins de type "../..".
"""
import os
from pathlib import Path

# Racine historique des projets locaux (relative au dossier utilisateur)
PROJECTS_DIR = Path(
    os.getenv("CODEMIND_PROJECTS_DIR", str(Path.home() / "Desktop" / "projects"))
).expanduser().resolve()
PROJECTS_DIR.mkdir(parents=True, exist_ok=True)

# Depots GitHub importes : un sous-dossier par projet
REPOS_DIR = Path(
    os.getenv("CODEMIND_REPOS_DIR", str(Path(__file__).resolve().parent / "data" / "repos"))
).expanduser().resolve()
REPOS_DIR.mkdir(parents=True, exist_ok=True)


def allowed_roots() -> list[Path]:
    roots = [PROJECTS_DIR, REPOS_DIR]
    for item in os.getenv("CODEMIND_ALLOWED_ROOTS", "").split(os.pathsep):
        if item.strip():
            roots.append(Path(item.strip()).expanduser().resolve())
    return roots


def resolve_allowed_path(project_path: str) -> Path:
    """Chemin absolu reel du projet, s'il est sous une racine autorisee."""
    if not project_path or not str(project_path).strip():
        raise ValueError("Project path is required.")

    # resolve() suit les liens et supprime les "..", puis on verifie la racine
    path = Path(str(project_path).strip()).expanduser().resolve()

    if not path.is_dir():
        raise ValueError("Project directory not found.")

    for root in allowed_roots():
        if path != root and path.is_relative_to(root):
            return path

    raise ValueError(
        "Project must be inside an allowed projects directory "
        f"({PROJECTS_DIR}). Configure CODEMIND_ALLOWED_ROOTS to allow other folders."
    )


def load_local_project(project_path: str):
    path = resolve_allowed_path(project_path)
    return {
        "project_name": path.name,
        "project_path": str(path)
    }

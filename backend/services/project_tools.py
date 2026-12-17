
import json
from pathlib import Path

from langchain_core.tools import tool

from backend.analyzers.file_scanner import scan_project_files
from backend.services.qdrant_service import search_components
from backend.services.context_budget import (
    READ_FILE_TOKEN_BUDGET,
    SEARCH_CODE_MAX_CHARS_PER_CHUNK,
    SEARCH_CODE_TOKEN_BUDGET,
    fit_search_results,
    tokens_to_chars,
    truncate_lines,
)


# Taille maximale du code d'un chunk avant le budget global de search_code
MAX_SEARCH_CODE_CHARS = SEARCH_CODE_MAX_CHARS_PER_CHUNK


def number_lines(code: str, start_line: int, max_chars: int = MAX_SEARCH_CODE_CHARS) -> str:
    """'12: ligne' pour chaque ligne ; coupe sur une fin de ligne si trop long."""
    numbered = []
    size = 0
    for offset, line in enumerate(code.splitlines()):
        text = f"{start_line + offset}: {line}"
        if size + len(text) + 1 > max_chars:
            numbered.append("... (truncated, use read_project_file for the rest)")
            break
        numbered.append(text)
        size += len(text) + 1
    return "\n".join(numbered)


def build_project_tools(project_path: str, top_k: int = 7):
    root = Path(project_path).resolve()

    # Only allow files selected by our scanner
    files = {
        path.relative_to(root).as_posix(): path
        for path in scan_project_files(str(root))
    }

    @tool
    def list_project_files(name_filter: str = "") -> str:
        """List the project's file paths (names only, not contents). Optionally filter by part of the path or an extension, e.g. 'Controller' or '.java'."""
        matches = [
            name for name in sorted(files)
            if name_filter.lower() in name.lower()
        ]

        return json.dumps({
            "total": len(matches),
            "files": matches[:150]
        })

    @tool
    def read_project_file(file_path: str, start_line: int = 1) -> str:
        """Read a project file by its relative path (as given by list_project_files or search_code), 200 lines at a time. If has_more is true, call again with start_line to continue."""
        path = files.get(file_path.replace("\\", "/"))

        if not path or not path.resolve().is_relative_to(root):
            return "File not found or not allowed."

        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return "Could not read file."

        if "\x00" in text:
            return "File blocked: binary  content."

        lines = text.splitlines()

        if start_line < 1 or start_line > max(1, len(lines)):
            return "Invalid start line."

        selected = lines[start_line - 1:start_line + 199]

        content = "\n".join(
            f"{start_line + i}: {line}"
            for i, line in enumerate(selected)
        )

        # Budget de tokens : couper sur une fin de ligne et indiquer
        # la vraie derniere ligne lue, pour continuer avec start_line
        content = truncate_lines(
            content, tokens_to_chars(READ_FILE_TOKEN_BUDGET),
            note="... (truncated; call read_project_file again with start_line)"
        )
        shown = [l for l in content.splitlines() if l[:1].isdigit()]
        end_line = int(shown[-1].split(":", 1)[0]) if shown else start_line

        return json.dumps({
            "file": file_path,
            "start_line": start_line,
            "end_line": end_line,
            "total_lines": len(lines),
            "content": content,
            "has_more": end_line < len(lines)
        })

    @tool
    def search_code(query: str) -> str:
        """Search the project's code, documentation and configuration by meaning, to find where or how something is implemented. Returns the most relevant chunks with file and line numbers."""
        try:
            results = search_components(
                str(root), query, top_k=top_k
            )
        except ValueError as error:
            return str(error)

        safe_results = []

        for item in results:
            if item["file"] not in files:
                continue

            # Numeroter chaque ligne avec son vrai numero dans le fichier
            # (comme read_project_file), pour que le LLM cite les bonnes lignes
            # au lieu de les compter lui-meme.
            code = number_lines(item.get("code", ""), item["start_line"])

            result = {
                "file": item["file"],
                "name": item.get("name"),
                "type": item.get("type"),
                "start_line": item["start_line"],
                "end_line": item["end_line"],
                "score": round(item["score"], 4),
                "code": code
            }
            # "dependency" = ajoute car utilise par un resultat de la recherche
            if item.get("retrieval") == "dependency":
                result["retrieval"] = "dependency"
                result["dependency_of"] = item.get("dependency_of")
            # Fichiers au contenu identique, indexes une seule fois
            copies = [f for f in item.get("duplicate_files") or [] if f in files]
            if copies:
                result["identical_copies"] = copies
            safe_results.append(result)

        # Budget de tokens : tous les resultats restent (fichier + lignes),
        # le code des derniers rangs est raccourci si besoin
        safe_results = fit_search_results(safe_results, SEARCH_CODE_TOKEN_BUDGET)

        return json.dumps({"results": safe_results}, separators=(",", ":"))

    return [
        list_project_files,
        read_project_file,
        search_code
    ]

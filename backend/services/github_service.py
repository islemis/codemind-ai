"""
Import de depots GitHub (publics et prives) pour CodeMind.

Principes de securite :
  - Seul `git` est execute (ls-remote, clone, fetch, reset) : aucun script
    du depot n'est lance. Hooks desactives, liens symboliques desactives,
    seul le protocole https est autorise, LFS non telecharge.
  - Aucun token ne passe par CodeMind : les identifiants sont fournis a git
    par un "credential helper" (Git Credential Manager ou GitHub CLI) via le
    protocole credential de git. Jamais dans l'URL, la config git du depot,
    les logs, Qdrant ou le prompt du LLM.
  - L'acces est verifie par GitHub lui-meme : on ne peut importer que les
    depots auxquels le compte connecte a acces.

Fournisseurs d'authentification (extensibles) :
  - "public"  : aucune authentification (depots publics)
  - "gcm"     : Git Credential Manager (Windows), compte deja connecte
  - "gh"      : GitHub CLI (`gh auth login`)
  - plus tard : "github_app" (multi-utilisateurs, jeton d'installation
    "contents: read" genere par requete et passe a git via GIT_ASKPASS).
"""
import os
import re
import shutil
import stat
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

from backend.local_project_service import REPOS_DIR

GIT = shutil.which("git") or "git"
LS_REMOTE_TIMEOUT = int(os.getenv("CODEMIND_GIT_LS_TIMEOUT", 45))
CLONE_TIMEOUT = int(os.getenv("CODEMIND_GIT_CLONE_TIMEOUT", 600))
MAX_BRANCHES = 200

# Dossier de hooks vide : aucun hook git ne peut s'executer
EMPTY_HOOKS_DIR = REPOS_DIR / ".no-hooks"
EMPTY_HOOKS_DIR.mkdir(parents=True, exist_ok=True)

OWNER_RE = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})"
REPO_RE = r"[A-Za-z0-9._-]{1,100}"
URL_RE = re.compile(
    rf"^(?:https://)?(?:www\.)?github\.com/({OWNER_RE})/({REPO_RE}?)(?:\.git)?"
    rf"(?:/tree/(?P<branch>[^?#]+))?/?(?:[?#].*)?$",
    re.IGNORECASE,
)
BRANCH_RE = re.compile(r"^(?!-)(?!.*\.\.)(?!.*//)[A-Za-z0-9._/-]{1,200}(?<![./])$")


class GitHubError(ValueError):
    """Erreur presentable a l'utilisateur. code : invalid_url, invalid_branch,
    auth_required, not_found, network, timeout, git_error, too_large."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


# ======================================
# URL ET BRANCHE
# ======================================

def parse_github_url(url: str) -> dict:
    text = (url or "").strip()
    match = URL_RE.match(text)
    if not match:
        raise GitHubError(
            "invalid_url",
            "Invalid GitHub URL. Expected https://github.com/<owner>/<repository>."
        )
    owner, repo = match.group(1), match.group(2)
    if repo in {".", ".."} or repo.endswith(".git"):
        raise GitHubError("invalid_url", "Invalid repository name.")
    branch = match.group("branch")
    return {
        "owner": owner,
        "repo": repo,
        "url": f"https://github.com/{owner}/{repo}",
        "branch_hint": branch.rstrip("/") if branch else None,
    }


def validate_branch(branch: str) -> str:
    branch = (branch or "").strip()
    if not BRANCH_RE.match(branch):
        raise GitHubError("invalid_branch", "Invalid branch name.")
    return branch


# ======================================
# FOURNISSEURS D'AUTHENTIFICATION
# ======================================

@dataclass
class AuthProvider:
    name: str
    label: str

    def available(self) -> bool:
        return False

    def helper_args(self) -> list[str]:
        """Options git (pour CETTE commande seulement, jamais ecrites dans
        une config) qui choisissent le credential helper."""
        return ["-c", "credential.helper="]

    def status(self) -> dict:
        return {"name": self.name, "label": self.label, "available": self.available()}


class PublicProvider(AuthProvider):
    def __init__(self):
        super().__init__("public", "No authentication (public repositories)")

    def available(self) -> bool:
        return True


class GitCredentialManagerProvider(AuthProvider):
    """Identifiants stockes par GCM dans le gestionnaire d'identifiants Windows."""

    def __init__(self):
        super().__init__("gcm", "Git Credential Manager")

    def available(self) -> bool:
        return _run_quiet([GIT, "credential-manager", "--version"]) is not None

    def helper_args(self) -> list[str]:
        return ["-c", "credential.helper=", "-c", "credential.helper=manager"]

    def accounts(self) -> list[str]:
        output = _run_quiet(
            [GIT, "credential-manager", "github", "list"],
            env={"GCM_INTERACTIVE": "never"},
        )
        return [line.strip() for line in (output or "").splitlines() if line.strip()]

    def status(self) -> dict:
        available = self.available()
        return {
            "name": self.name, "label": self.label, "available": available,
            "accounts": self.accounts() if available else [],
        }


class GitHubCliProvider(AuthProvider):
    """Identifiants de `gh auth login` (gh joue le role de credential helper)."""

    def __init__(self):
        super().__init__("gh", "GitHub CLI")

    def available(self) -> bool:
        return shutil.which("gh") is not None and _run_quiet(
            ["gh", "auth", "status", "--hostname", "github.com"]
        ) is not None

    def helper_args(self) -> list[str]:
        return ["-c", "credential.helper=", "-c", "credential.helper=!gh auth git-credential"]


PROVIDERS: dict[str, AuthProvider] = {
    "public": PublicProvider(),
    "gcm": GitCredentialManagerProvider(),
    "gh": GitHubCliProvider(),
}


def get_provider(name: str | None) -> AuthProvider:
    return PROVIDERS.get(name or "public", PROVIDERS["public"])


def auth_status() -> dict:
    return {
        "providers": [p.status() for p in PROVIDERS.values() if p.name != "public"],
        "connect": _connect_state(),
        "recommended_permissions": (
            "Read-only access to repository contents. With a fine-grained "
            "personal access token: 'Contents: Read-only' (+ 'Metadata: Read-only') "
            "on the selected repositories only."
        ),
    }


# ======================================
# EXECUTION DE GIT
# ======================================

_SECRET_PATTERNS = [
    (re.compile(r"(https?://)[^/\s@]+@"), r"\1<redacted>@"),
    (re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"), "<redacted>"),
]


def sanitize(text: str) -> str:
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text or "")
    return text


def _git_env(extra: dict | None = None) -> dict:
    env = dict(os.environ)
    env.update({
        "GIT_TERMINAL_PROMPT": "0",      # jamais de saisie dans le terminal du serveur
        "GCM_INTERACTIVE": "never",      # GCM : identifiants deja stockes uniquement
        "GIT_ASKPASS": "",
        "SSH_ASKPASS": "",
        "GIT_LFS_SKIP_SMUDGE": "1",      # ne pas telecharger les fichiers LFS
    })
    env.update(extra or {})
    return env


def _hardening_args() -> list[str]:
    return [
        "-c", f"core.hooksPath={EMPTY_HOOKS_DIR.as_posix()}",
        "-c", "core.symlinks=false",
        "-c", "protocol.allow=never",
        "-c", "protocol.https.allow=always",
        "-c", "advice.detachedHead=false",
        "-c", "core.longpaths=true",
    ]


def run_git(args: list[str], provider: AuthProvider, timeout: int, cwd: Path | None = None) -> str:
    command = [GIT, *provider.helper_args(), *_hardening_args(), *args]
    try:
        result = subprocess.run(
            command, cwd=cwd, env=_git_env(), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
            stdin=subprocess.DEVNULL,
        )
    except subprocess.TimeoutExpired as error:
        raise GitHubError("timeout", "GitHub did not answer in time. Try again later.") from error
    except FileNotFoundError as error:
        raise GitHubError("git_error", "git is not installed on the server.") from error
    if result.returncode != 0:
        raise _classify_git_error(sanitize(result.stderr or result.stdout))
    return result.stdout


def _classify_git_error(stderr: str) -> GitHubError:
    text = stderr.lower()
    if "remote branch" in text and "not found" in text:
        return GitHubError("invalid_branch", "This branch does not exist in the repository.")
    if any(s in text for s in ("could not read username", "terminal prompts disabled",
                               "authentication failed", "invalid username or password",
                               "returned error: 401", "cannot prompt")):
        return GitHubError(
            "auth_required",
            "Authentication required: this repository is private or does not exist. "
            "Connect your GitHub account, then try again."
        )
    if "returned error: 403" in text or ("permission" in text and "denied" in text):
        return GitHubError(
            "forbidden",
            "Access denied by GitHub: your credentials are expired or lack read access to this repository."
        )
    if "repository not found" in text or ("repository" in text and "not found" in text):
        return GitHubError("not_found", "Repository not found, or your GitHub account has no access to it.")
    if any(s in text for s in ("could not resolve host", "failed to connect", "connection timed out",
                               "network is unreachable", "recv failure", "connection reset",
                               "ssl", "timed out")):
        return GitHubError("network", "Network error while contacting GitHub. Check your internet connection.")
    lines = [line for line in stderr.strip().splitlines() if line.strip()]
    return GitHubError("git_error", f"git failed: {(lines[-1] if lines else 'unknown error')[:300]}")


def _run_quiet(command: list[str], env: dict | None = None) -> str | None:
    """Commande d'information (version, comptes) : None si elle echoue."""
    try:
        result = subprocess.run(
            command, env=_git_env(env), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=20, stdin=subprocess.DEVNULL,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.stdout if result.returncode == 0 else None


# ======================================
# INSPECTION, CLONE, MISE A JOUR
# ======================================

def _parse_ls_remote(output: str) -> tuple[str | None, list[str]]:
    default_branch, branches = None, []
    for line in output.splitlines():
        if line.startswith("ref: ") and line.endswith("\tHEAD"):
            default_branch = line[len("ref: refs/heads/"):-len("\tHEAD")]
            continue
        parts = line.split("\t")
        if len(parts) == 2 and parts[1].startswith("refs/heads/"):
            branches.append(parts[1][len("refs/heads/"):])
    branches.sort(key=lambda b: (b != default_branch, b.lower()))
    return default_branch, branches[:MAX_BRANCHES]


def inspect_repository(url: str) -> dict:
    """Public ou prive ? Accessible ? Branches ? (sans rien cloner)"""
    info = parse_github_url(url)
    args = ["ls-remote", "--symref", info["url"], "HEAD", "refs/heads/*"]

    # 1. Sans authentification
    try:
        output = run_git(args, PROVIDERS["public"], LS_REMOTE_TIMEOUT)
        default, branches = _parse_ls_remote(output)
        return {**info, "visibility": "public", "accessible": True, "auth_required": False,
                "auth_provider": "public", "default_branch": default, "branches": branches,
                "message": "Public repository."}
    except GitHubError as error:
        if error.code not in {"auth_required", "not_found", "forbidden"}:
            raise

    # 2. Avec les identifiants deja connectes (GCM, puis gh)
    last_error = None
    tried = []
    for provider in (PROVIDERS["gcm"], PROVIDERS["gh"]):
        if not provider.available():
            continue
        tried.append(provider.name)
        try:
            output = run_git(args, provider, LS_REMOTE_TIMEOUT)
            default, branches = _parse_ls_remote(output)
            return {**info, "visibility": "private", "accessible": True, "auth_required": True,
                    "auth_provider": provider.name, "default_branch": default,
                    "branches": branches,
                    "message": f"Private repository, accessible with {provider.label}."}
        except GitHubError as error:
            last_error = error
            if error.code == "network":
                raise

    code = last_error.code if last_error else "auth_required"
    if not tried:
        message = ("This repository is private or does not exist. "
                   "Connect a GitHub account (Git Credential Manager or GitHub CLI) to import private repositories.")
    elif code == "not_found":
        message = ("Repository not found, or the connected GitHub account has no access to it. "
                   "Check the URL or connect an account that can read this repository.")
    elif code == "forbidden":
        message = "Access denied: the connected credentials are expired or lack read permission."
    else:
        message = "Authentication required: connect your GitHub account, then check again."
    return {**info, "visibility": "private_or_missing", "accessible": False, "auth_required": True,
            "auth_provider": None, "default_branch": None, "branches": [],
            "error_code": code, "message": message}


def clone_repository(url: str, branch: str, destination: Path, provider_name: str) -> str:
    """Clone superficiel d'une branche dans destination ; renvoie le commit."""
    info = parse_github_url(url)
    branch = validate_branch(branch)
    destination = _safe_repo_dir(destination)
    if destination.exists():
        raise GitHubError("git_error", "Destination folder already exists.")
    provider = get_provider(provider_name)
    try:
        run_git(
            ["clone", "--depth", "1", "--single-branch", "--no-tags",
             "--branch", branch, "--", info["url"], str(destination)],
            provider, CLONE_TIMEOUT,
        )
        return current_commit(destination)
    except Exception:
        remove_clone(destination)
        raise


def update_repository(destination: Path, branch: str, provider_name: str) -> str:
    """Recuperer le dernier commit de la branche (pour reindexer)."""
    destination = _safe_repo_dir(destination)
    branch = validate_branch(branch)
    provider = get_provider(provider_name)
    run_git(["fetch", "--depth", "1", "--no-tags", "origin", f"refs/heads/{branch}"],
            provider, CLONE_TIMEOUT, cwd=destination)
    run_git(["reset", "--hard", "FETCH_HEAD"], PROVIDERS["public"], 120, cwd=destination)
    run_git(["clean", "-ffd"], PROVIDERS["public"], 120, cwd=destination)
    return current_commit(destination)


def current_commit(destination: Path) -> str:
    return run_git(["rev-parse", "HEAD"], PROVIDERS["public"], 30, cwd=destination).strip()


def _safe_repo_dir(path: Path) -> Path:
    """Les clones vivent uniquement dans REPOS_DIR/<project_id>."""
    path = Path(path).resolve()
    if path.parent != REPOS_DIR or not re.fullmatch(r"prj_[0-9a-f]{12}", path.name):
        raise GitHubError("git_error", "Refusing to use a folder outside the repositories directory.")
    return path


def remove_clone(path: Path):
    """Supprimer un clone (jamais en dehors de REPOS_DIR)."""
    path = _safe_repo_dir(path)
    if not path.exists():
        return

    def _make_writable(func, target, _exc):
        # Les objets git sont en lecture seule sous Windows
        os.chmod(target, stat.S_IWRITE)
        func(target)

    shutil.rmtree(path, onexc=_make_writable)


# ======================================
# CONNEXION D'UN COMPTE GITHUB (poste local)
# ======================================

_connect_lock = threading.Lock()
_connect = {"state": "idle", "message": None}


def _connect_state() -> dict:
    return dict(_connect)


def start_gcm_login() -> dict:
    """Ouvre la fenetre de connexion de Git Credential Manager sur ce poste.
    Le jeton reste dans le gestionnaire d'identifiants Windows : CodeMind
    ne le voit jamais."""
    if not PROVIDERS["gcm"].available():
        raise GitHubError(
            "auth_required",
            "Git Credential Manager is not available. Install Git for Windows, "
            "or run `gh auth login` with GitHub CLI."
        )
    with _connect_lock:
        if _connect["state"] == "running":
            return _connect_state()
        _connect.update(state="running", message="Complete the sign-in in the Git Credential Manager window.")

    def worker():
        try:
            result = subprocess.run(
                [GIT, "credential-manager", "github", "login"],
                env=_git_env({"GCM_INTERACTIVE": "always"}),
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=600, stdin=subprocess.DEVNULL,
            )
            if result.returncode == 0:
                _connect.update(state="connected", message="GitHub account connected.")
            else:
                _connect.update(state="failed", message=sanitize(
                    (result.stderr or result.stdout).strip().splitlines()[-1]
                    if (result.stderr or result.stdout).strip() else "Sign-in cancelled."))
        except subprocess.TimeoutExpired:
            _connect.update(state="failed", message="Sign-in timed out.")
        except OSError as error:
            _connect.update(state="failed", message=str(error))

    threading.Thread(target=worker, daemon=True).start()
    return _connect_state()

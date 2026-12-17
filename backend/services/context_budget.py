"""
Budget de tokens pour chaque requete envoyee au LLM (Groq).

Groq compte, pour la limite TPM d'une requete :
    tokens du prompt (system + historique + question + outils + resultats)
  + max_tokens reserves pour la generation.
Avec openai/gpt-oss-120b en offre gratuite, une requete ne peut pas
depasser 8000 tokens : au-dela, Groq renvoie "Request too large" (413).

Ce module :
  - estime les tokens de chaque partie de la requete ;
  - reduit le contexte AVANT l'appel pour rester dans le budget :
      1. historique de conversation (messages les plus anciens d'abord),
      2. resultats d'outils (code coupe sur fin de ligne) : les recherches
         ajoutees par le LLM d'abord, puis la recherche automatique et les
         fichiers lus (partage equitable),
  - produit un diagnostic lisible de l'utilisation des tokens.

Le retriever n'est pas touche : seul le texte envoye au LLM est reduit.
Tout est configurable avec des variables d'environnement (.env).
"""
import json
import math
import os
from dataclasses import dataclass, field

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)


def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


# ======================================
# CONFIGURATION
# ======================================

# Limite totale d'une requete (prompt + generation) : TPM Groq du modele
LLM_REQUEST_TOKEN_LIMIT = _env_int("LLM_REQUEST_TOKEN_LIMIT", 8000)
# Tokens reserves pour la reponse (raisonnement gpt-oss inclus)
LLM_MAX_OUTPUT_TOKENS = _env_int("LLM_MAX_OUTPUT_TOKENS", 2048)
# Marge pour l'erreur d'estimation et le formatage interne du modele
LLM_SAFETY_MARGIN_TOKENS = _env_int("LLM_SAFETY_MARGIN_TOKENS", 400)
# Estimation : caracteres par token. Mesure sur Groq/gpt-oss : ~3.7 a 4.2
# selon la requete (code + JSON) ; 3.5 surestime un peu (marge de securite).
CHARS_PER_TOKEN = _env_float("LLM_CHARS_PER_TOKEN", 3.5)
# Cout fixe de chaque message (role, separateurs)
MESSAGE_OVERHEAD_TOKENS = 6

# Taille maximale d'un resultat d'outil
SEARCH_CODE_TOKEN_BUDGET = _env_int("SEARCH_CODE_TOKEN_BUDGET", 3200)
SEARCH_CODE_MAX_CHARS_PER_CHUNK = _env_int("SEARCH_CODE_MAX_CHARS_PER_CHUNK", 1600)
SEARCH_CODE_MIN_CHARS_PER_CHUNK = _env_int("SEARCH_CODE_MIN_CHARS_PER_CHUNK", 300)
READ_FILE_TOKEN_BUDGET = _env_int("READ_FILE_TOKEN_BUDGET", 2200)

# Historique : longueur maximale d'un ancien message
HISTORY_MESSAGE_MAX_CHARS = _env_int("HISTORY_MESSAGE_MAX_CHARS", 1500)
# Messages d'historique gardes en priorite (dernier echange user + assistant)
HISTORY_KEEP_LAST = _env_int("HISTORY_KEEP_LAST", 2)
# Un resultat d'outil n'est jamais reduit sous ce nombre de tokens
MIN_TOOL_OUTPUT_TOKENS = 250

TRUNCATION_NOTE = "... (truncated to fit the token budget; use read_project_file for more)"

# Identifiant de la recherche automatique faite avec la question complete
# (chat_service) : elle ne compte pas comme un tour d'outil, et son resultat
# n'est coupe qu'apres les recherches ajoutees par le LLM
INITIAL_RETRIEVAL_ID = "initial_retrieval"


def prompt_token_budget() -> int:
    """Tokens disponibles pour le prompt d'une requete."""
    return LLM_REQUEST_TOKEN_LIMIT - LLM_MAX_OUTPUT_TOKENS - LLM_SAFETY_MARGIN_TOKENS


# ======================================
# ESTIMATION
# ======================================

def estimate_tokens(text: str) -> int:
    return math.ceil(len(text or "") / CHARS_PER_TOKEN)


def tokens_to_chars(tokens: int) -> int:
    return max(0, int(tokens * CHARS_PER_TOKEN))


def _content_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, list):
        return "\n".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content or "")


def message_tokens(message: BaseMessage) -> int:
    tokens = MESSAGE_OVERHEAD_TOKENS + estimate_tokens(_content_text(message))
    if isinstance(message, AIMessage) and message.tool_calls:
        tokens += estimate_tokens(json.dumps(
            [{"name": c["name"], "args": c["args"]} for c in message.tool_calls]
        ))
    return tokens


# ======================================
# REDUCTION DU TEXTE
# ======================================

def truncate_lines(text: str, max_chars: int, note: str = TRUNCATION_NOTE) -> str:
    """Couper sur une fin de ligne (les numeros de ligne restent justes)."""
    if len(text) <= max_chars:
        return text
    kept, size = [], 0
    limit = max(0, max_chars - len(note) - 1)
    for line in text.splitlines():
        if size + len(line) + 1 > limit:
            if limit - size > 200:
                kept.append(line[:limit - size])   # tres longue ligne : la couper
            break
        kept.append(line)
        size += len(line) + 1
    kept.append(note)
    return "\n".join(kept)


def fair_share(sizes: list[int], total: int, floor: int = 0) -> list[int]:
    """Partage equitable ("water-filling") d'un budget entre plusieurs textes :
    les petits gardent leur taille, le reste est partage entre les grands."""
    caps = [0] * len(sizes)
    remaining = max(total, floor * len(sizes))
    order = sorted(range(len(sizes)), key=lambda i: sizes[i])
    for position, index in enumerate(order):
        share = remaining // (len(sizes) - position)
        caps[index] = min(sizes[index], max(share, floor))
        remaining -= caps[index]
    return caps


def priority_share(sizes: list[int], cut_first: list[bool],
                   total: int, floor: int = 0) -> list[int]:
    """Comme fair_share, mais les textes marques cut_first sont coupes en premier :
    les autres se partagent d'abord le budget, en laissant leur minimum aux
    textes cut_first, qui se partagent ensuite ce qui reste."""
    keep = [i for i, first in enumerate(cut_first) if not first]
    cut = [i for i, first in enumerate(cut_first) if first]
    caps = [0] * len(sizes)
    reserved = sum(min(sizes[i], floor) for i in cut)
    for i, cap in zip(keep, fair_share([sizes[i] for i in keep], total - reserved, floor)):
        caps[i] = cap
    left = total - sum(caps[i] for i in keep)
    for i, cap in zip(cut, fair_share([sizes[i] for i in cut], left, floor)):
        caps[i] = cap
    return caps


def fit_search_results(results: list[dict], max_tokens: int,
                       rank_first: bool = False) -> list[dict]:
    """Limiter le code des resultats de search_code a max_tokens au total.
    Tous les resultats restent (fichier + lignes) ; seul le code est raccourci,
    en donnant la priorite aux premiers resultats (meilleur rang).

    rank_first=True (reduction d'un resultat deja recu, pour tenir dans une
    requete) : les meilleurs rangs gardent leur code entier, les derniers
    perdent le leur en premier. Avec le partage normal et peu de place,
    chaque resultat ne garderait que ses imports."""
    meta_chars = len(json.dumps(
        [{k: v for k, v in r.items() if k != "code"} for r in results],
        separators=(",", ":")
    ))
    code_budget = max(0, tokens_to_chars(max_tokens) - meta_chars)

    sizes = [min(len(r.get("code") or ""), SEARCH_CODE_MAX_CHARS_PER_CHUNK) for r in results]
    caps = list(sizes)
    if sum(sizes) > code_budget and rank_first:
        remaining = code_budget
        for i, size in enumerate(sizes):
            caps[i] = min(size, remaining)
            remaining -= caps[i]
    elif sum(sizes) > code_budget:
        # 1. Un minimum pour chaque resultat (le debut du code : signature)
        caps = [min(size, SEARCH_CODE_MIN_CHARS_PER_CHUNK) for size in sizes]
        if sum(caps) > code_budget:
            caps = fair_share(sizes, code_budget)
        # 2. Le reste du budget va aux meilleurs rangs d'abord
        remaining = code_budget - sum(caps)
        for i, size in enumerate(sizes):
            extra = min(size - caps[i], remaining)
            caps[i] += extra
            remaining -= extra

    fitted = []
    for result, cap in zip(results, caps):
        item = dict(result)
        code = item.get("code") or ""
        if cap < 80:
            item["code"] = None
            item["note"] = "code omitted (token budget); use read_project_file"
        else:
            item["code"] = truncate_lines(code, cap)
        fitted.append(item)
    return fitted


def shrink_tool_output(content: str, max_tokens: int) -> str:
    """Reduire un resultat d'outil en gardant un JSON valide si possible."""
    if estimate_tokens(content) <= max_tokens:
        return content

    # Resultat aplati pour la reponse finale : "[Result of tool X]\n{json}"
    if content.startswith("[Result of tool") and "\n" in content:
        header, body = content.split("\n", 1)
        return header + "\n" + shrink_tool_output(
            body, max_tokens - estimate_tokens(header) - 1
        )
    try:
        data = json.loads(content)
    except (ValueError, TypeError):
        data = None

    if isinstance(data, dict) and isinstance(data.get("results"), list):
        # Code entier pour les meilleurs rangs : quelques chunks complets
        # valent mieux que les imports de tous les chunks
        data["results"] = fit_search_results(data["results"], max_tokens, rank_first=True)
        shrunk = json.dumps(data, separators=(",", ":"))
        if estimate_tokens(shrunk) <= max_tokens:
            return shrunk
        # Encore trop grand : garder seulement les premiers resultats
        while data["results"] and estimate_tokens(shrunk) > max_tokens:
            data["results"].pop()
            data["dropped_results"] = data.get("dropped_results", 0) + 1
            shrunk = json.dumps(data, separators=(",", ":"))
        return shrunk

    if isinstance(data, dict) and isinstance(data.get("content"), str):
        overhead = len(json.dumps({**data, "content": ""}))
        data["content"] = truncate_lines(
            data["content"], tokens_to_chars(max_tokens) - overhead
        )
        data["truncated"] = True
        return json.dumps(data)

    return truncate_lines(content, tokens_to_chars(max_tokens))


# ======================================
# AJUSTEMENT D'UNE REQUETE COMPLETE
# ======================================

class ContextBudgetError(ValueError):
    """La partie non reductible (system + question) depasse deja le budget."""


@dataclass
class BudgetReport:
    budget: int
    tools_schema: int
    before: dict = field(default_factory=dict)
    after: dict = field(default_factory=dict)
    history_dropped: int = 0
    tool_outputs_shrunk: int = 0

    def as_dict(self) -> dict:
        return {
            "prompt_budget": self.budget,
            "max_output_tokens": LLM_MAX_OUTPUT_TOKENS,
            "request_limit": LLM_REQUEST_TOKEN_LIMIT,
            "estimated_before": self.before,
            "estimated_after": self.after,
            "history_messages_dropped": self.history_dropped,
            "tool_outputs_shrunk": self.tool_outputs_shrunk,
        }


def _breakdown(messages: list[BaseMessage], kinds: list[str], tools_schema: int) -> dict:
    parts = {"system": 0, "history": 0, "question": 0, "tool_calls": 0, "tool_outputs": 0}
    for message, kind in zip(messages, kinds):
        parts[kind] += message_tokens(message)
    parts["tools_schema"] = tools_schema
    parts["total"] = sum(parts.values())
    return parts


def _classify(messages: list[BaseMessage], history_count: int) -> list[str]:
    """Role de chaque message dans la requete."""
    kinds = []
    for index, message in enumerate(messages):
        if isinstance(message, SystemMessage):
            kinds.append("system")
        elif isinstance(message, ToolMessage):
            kinds.append("tool_outputs")
        elif 0 < index <= history_count:
            kinds.append("history")
        elif isinstance(message, AIMessage) and message.tool_calls:
            kinds.append("tool_calls")
        elif isinstance(message, HumanMessage) and message.content.startswith("[Result of tool"):
            kinds.append("tool_outputs")   # resultats aplatis pour la reponse finale
        else:
            kinds.append("question")
    return kinds


def _is_extra_search(message: BaseMessage) -> bool:
    """Recherche search_code demandee par le LLM avec sa propre requete
    (souvent un seul mot) : coupee avant la recherche automatique, faite
    avec la question complete, et avant les fichiers lus."""
    if isinstance(message, ToolMessage):
        return message.name == "search_code" and message.tool_call_id != INITIAL_RETRIEVAL_ID
    # Resultat aplati pour la reponse finale (id = identifiant de l'appel)
    return (
        _content_text(message).startswith("[Result of tool search_code]")
        and message.id != INITIAL_RETRIEVAL_ID
    )


def fit_messages(
    messages: list[BaseMessage],
    history_count: int,
    tools_schema_tokens: int = 0,
    budget: int | None = None,
) -> tuple[list[BaseMessage], BudgetReport]:
    """Renvoie une copie des messages qui tient dans le budget du prompt.

    messages = [system, *historique (history_count), question, ...outils]
    L'etat de l'agent n'est pas modifie : seule la requete envoyee est reduite.
    """
    budget = budget or prompt_token_budget()
    messages = list(messages)
    kinds = _classify(messages, history_count)
    report = BudgetReport(budget=budget, tools_schema=tools_schema_tokens)
    report.before = _breakdown(messages, kinds, tools_schema_tokens)

    def total():
        return tools_schema_tokens + sum(message_tokens(m) for m in messages)

    # 1. Historique : raccourcir les longs messages, puis retirer les plus anciens
    if total() > budget:
        for i, kind in enumerate(kinds):
            if kind == "history" and len(_content_text(messages[i])) > HISTORY_MESSAGE_MAX_CHARS:
                messages[i] = messages[i].__class__(content=truncate_lines(
                    _content_text(messages[i]), HISTORY_MESSAGE_MAX_CHARS,
                    note="... (earlier message shortened)"
                ))
    # On garde le dernier echange (utile pour les questions de suivi)
    while total() > budget and kinds.count("history") > HISTORY_KEEP_LAST:
        i = kinds.index("history")
        del messages[i], kinds[i]
        report.history_dropped += 1

    # 2. Resultats d'outils : les recherches ajoutees par le LLM sont coupees
    # en premier ; la recherche automatique (question complete) et les fichiers
    # lus se partagent d'abord la place restante.
    # (Evaluation du 17/12, Q067 : avec un partage egal entre 4 resultats, le
    # code de la recherche automatique etait coupe et la reponse le disait absent.)
    if total() > budget:
        tool_indexes = [i for i, k in enumerate(kinds) if k == "tool_outputs"]
        fixed = total() - sum(message_tokens(messages[i]) for i in tool_indexes)
        available = budget - fixed - MESSAGE_OVERHEAD_TOKENS * len(tool_indexes)
        sizes = [estimate_tokens(_content_text(messages[i])) for i in tool_indexes]
        cut_first = [_is_extra_search(messages[i]) for i in tool_indexes]
        caps = priority_share(sizes, cut_first, available, floor=MIN_TOOL_OUTPUT_TOKENS)
        for i, size, cap in zip(tool_indexes, sizes, caps):
            if size > cap:
                old = messages[i]
                text = shrink_tool_output(_content_text(old), cap)
                if isinstance(old, ToolMessage):
                    messages[i] = ToolMessage(
                        content=text, name=old.name, tool_call_id=old.tool_call_id
                    )
                else:
                    messages[i] = HumanMessage(content=text, id=old.id)
                report.tool_outputs_shrunk += 1

    # 3. Dernier recours : retirer aussi le dernier echange
    while total() > budget and "history" in kinds:
        i = kinds.index("history")
        del messages[i], kinds[i]
        report.history_dropped += 1

    report.after = _breakdown(messages, kinds, tools_schema_tokens)
    if report.after["total"] > budget:
        raise ContextBudgetError(
            f"The question and system prompt need ~{report.after['total']} tokens, "
            f"over the prompt budget of {budget} tokens. Ask a shorter question."
        )
    return messages, report


def format_report(call: int, report: dict) -> str:
    """Une ligne de diagnostic pour les logs du backend."""
    after = report["estimated_after"]
    parts = ", ".join(
        f"{k}={after[k]}" for k in
        ("system", "tools_schema", "history", "question", "tool_calls", "tool_outputs")
        if after.get(k)
    )
    line = (
        f"[tokens] call {call}: prompt~{after['total']}/{report['prompt_budget']} "
        f"(+{report['max_output_tokens']} output, limit {report['request_limit']}) [{parts}]"
    )
    if report["estimated_before"]["total"] != after["total"]:
        line += (
            f" | trimmed from ~{report['estimated_before']['total']}: "
            f"history -{report['history_messages_dropped']} msg, "
            f"{report['tool_outputs_shrunk']} tool output(s) shortened"
        )
    if report.get("actual_input_tokens") is not None:
        line += (
            f" | Groq actual: input={report['actual_input_tokens']} "
            f"output={report.get('actual_output_tokens')}"
        )
    return line

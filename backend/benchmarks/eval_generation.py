"""
Evaluation de la GENERATION de CodeMind AI (agent LangGraph + Groq + outils).

Pour chaque question du benchmark :
  1. chat_with_code(...) produit la reponse (comme l'API /chat, sans historique).
  2. Notation de 1 a 5 faite HORS du script par un juge externe (verification dans le
     code source) ; les scores sont lus dans <fichier>.judgments.json :
       - correctness  : meme sens que la reponse de reference ?
       - completeness : couvre tous les points de la reference ?
       - faithfulness : chaque affirmation est soutenue par le contexte recupere par les outils ?
       - relevance    : repond a la question posee ?
     Le juge recoit la reference ET le vrai code (evidence) du benchmark.
  3. Metriques deterministes (sans LLM) :
       - evidence_file_recall : fichiers de preuve presents dans les sources de l'agent
       - answer_cites_evidence: fichiers de preuve cites dans le texte de la reponse
       - line_citation_accuracy : citations "fichier ... lignes X-Y" vers un fichier de preuve
                                  qui chevauchent vraiment la preuve
       - latence, nombre d'appels d'outils, erreurs

Les resultats sont ecrits question par question (reprise possible avec --resume).

Lancer depuis la racine :
    python -m backend.benchmarks.eval_generation --limit 30
    python -m backend.benchmarks.eval_generation            (100 questions, ~2-3 h sur CPU)
    python -m backend.benchmarks.eval_generation --resume results_generation/<fichier>.jsonl
    python -m backend.benchmarks.eval_generation --resume <fichier>.jsonl --summarize-only

Format de <fichier>.judgments.json (une entree par question notee) :
    {"Q001": {"faithfulness": 4, "completeness": 5, "correctness": 5, "relevance": 5,
              "unsupported_claims": [...], "missing_points": [...], "justification": "...",
              "judge": "claude"}}
"""
import argparse
import json
import random
import re
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path


from backend.local_project_service import load_local_project
from backend.services.chat_service import AGENT_VERSION, LLM_MODEL, LLM_PROVIDER, chat_with_code

# Lignes produites avant l'ajout de agent_version (fichiers du 16/12)
LEGACY_AGENT_VERSION = "2026-12-16: initial prompt, automatic search_code"

FOLDER = Path(__file__).resolve().parent
RESULTS_FOLDER = FOLDER / "results_generation"
PROJECT_PATH = "C:/Users/ASUS/Desktop/projects/AlloService/AlloService-main"
MAX_CONTEXT_CHARS = 14_000
SCORES = ["correctness", "completeness", "faithfulness", "relevance"]


CITATION = re.compile(
    r"([\w./-]+\.[a-zA-Z]{2,5})[`'\")\]]*[^\n.;]{0,40}?\blines?\s+(\d+)(?:\s*(?:-|–|—|to)\s*(\d+))?",
    re.IGNORECASE,
)


def stratified_sample(questions: list[dict], n: int, seed: int = 42) -> list[dict]:
    """Echantillon proportionnel par categorie (reproductible)."""
    if n >= len(questions):
        return questions
    by_cat = defaultdict(list)
    for q in questions:
        by_cat[q["category"]].append(q)
    rng = random.Random(seed)
    picked = []
    for cat, items in sorted(by_cat.items()):
        k = max(1, round(n * len(items) / len(questions)))
        picked += rng.sample(items, min(k, len(items)))
    rng.shuffle(picked)
    picked = picked[:n]
    return sorted(picked, key=lambda q: q["query_id"])


def deterministic_metrics(q: dict, result: dict) -> dict:
    evidence = q.get("evidence") or [{"source": q["source"], "start_line": q["start_line"], "end_line": q["end_line"]}]
    ev_files = {e["source"] for e in evidence}
    src_files = {s["file"] for s in result.get("sources", [])}
    answer = result.get("answer", "")

    cited_ok, cited_total = 0, 0
    for match in CITATION.finditer(answer):
        name, start = match.group(1), int(match.group(2))
        end = int(match.group(3) or start)
        targets = [e for e in evidence if Path(e["source"]).name == Path(name).name]
        if not targets:
            continue  # citation vers un fichier hors preuve : non jugee ici
        cited_total += 1
        if any(start <= e["end_line"] and end >= e["start_line"] for e in targets):
            cited_ok += 1

    return {
        "evidence_file_recall": len(ev_files & src_files) / len(ev_files),
        "answer_cites_evidence": sum(Path(f).name in answer for f in ev_files) / len(ev_files),
        "line_citations_checked": cited_total,
        "line_citations_correct": cited_ok,
    }


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if not r.get("error")]
    if not ok:
        return {"generated": len(rows), "errors": len(rows)}
    mean = lambda key: sum(r[key] for r in ok) / len(ok)
    cited = sum(r["line_citations_checked"] for r in ok)
    summary = {
        "generated": len(rows),
        "errors": len(rows) - len(ok),
        "evidence_file_recall": mean("evidence_file_recall"),
        "answer_cites_evidence": mean("answer_cites_evidence"),
        "line_citation_accuracy": (sum(r["line_citations_correct"] for r in ok) / cited) if cited else None,
        "line_citations_checked": cited,
        "latency_avg_s": mean("latency"),
        "tool_calls_avg": sum(len(r["tools_used"]) for r in ok) / len(ok),
    }
    usage = [u for r in ok for u in r.get("token_usage", []) if u.get("input") is not None]
    if usage:
        with_usage = [r for r in ok if r.get("token_usage")]
        summary |= {
            "llm_calls_avg": len(usage) / len(with_usage),
            "llm_input_tokens_avg_per_question": sum(u["input"] for u in usage) / len(with_usage),
            "llm_max_request_input_tokens": max(u["input"] for u in usage),
            "llm_calls_trimmed": sum(u["trimmed"] for u in usage),
        }
    judged = [r for r in ok if r.get("judge")]
    summary["judged"] = len(judged)
    if judged:
        summary |= {f"{s}_avg": sum(r["judge"][s] for r in judged) / len(judged) for s in SCORES}
        summary |= {f"{s}_pct_4_or_5": sum(r["judge"][s] >= 4 for r in judged) / len(judged) for s in SCORES}
        summary["answers_with_unsupported_claims"] = (
            sum(bool(r["judge"].get("unsupported_claims")) for r in judged) / len(judged))
        by_cat = defaultdict(list)
        for r in judged:
            by_cat[r["category"]].append(r["judge"]["correctness"])
        summary["correctness_by_category"] = {c: sum(v) / len(v) for c, v in sorted(by_cat.items())}
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="Echantillon stratifie de N questions (0 = toutes)")
    parser.add_argument("--resume", type=str, default="", help="Fichier .jsonl a completer")
    parser.add_argument("--top-k", type=int, default=7)
    parser.add_argument("--summarize-only", action="store_true",
                        help="Ne rien generer : recalculer le resume depuis le .jsonl et les notes")
    args = parser.parse_args()

    with open(FOLDER / "CodeMind_100_questions_benchmark.jsonl", encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        questions = stratified_sample(questions, args.limit)

    RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
    if args.resume:
        out_file = Path(args.resume)
        if not out_file.is_absolute():
            out_file = RESULTS_FOLDER / out_file.name
    else:
        out_file = RESULTS_FOLDER / f"generation_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
    done = {}
    if out_file.exists():
        for line in out_file.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            # Les questions en erreur (quota, reseau) seront refaites
            if not row.get("error"):
                done[row["query_id"]] = row
        # Reecrire le fichier sans les lignes en erreur
        out_file.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done.values()),
            encoding="utf-8",
        )

    project = load_local_project(PROJECT_PATH)["project_path"]
    if args.summarize_only:
        questions = [q for q in questions if q["query_id"] in done]

    print(f"{len(questions)} questions ({len(done)} deja faites) -> {out_file}", flush=True)
    for i, q in enumerate(questions, 1):
        if q["query_id"] in done or args.summarize_only:
            continue
        row = {"query_id": q["query_id"], "generator": f"{LLM_PROVIDER}:{LLM_MODEL}",
               "agent_version": AGENT_VERSION,
               "category": q["category"], "difficulty": q["difficulty"],
               "question": q["question"], "reference": q["answer"]}
        t0 = time.perf_counter()
        try:
            result = chat_with_code(project, q["question"], top_k=args.top_k, include_context=True)
            row["latency"] = time.perf_counter() - t0
            row["answer"] = result["answer"]
            row["tools_used"] = result["tools_used"]
            row["sources"] = [s["file"] for s in result["sources"]]
            # Tokens reels de chaque appel Groq (diagnostic du budget de contexte)
            row["token_usage"] = [
                {"call": u["call"], "input": u.get("actual_input_tokens"),
                 "output": u.get("actual_output_tokens"),
                 "estimated_prompt": u["estimated_after"]["total"],
                 "trimmed": u["estimated_before"]["total"] != u["estimated_after"]["total"]}
                for u in result.get("token_usage", [])
            ]
            row |= deterministic_metrics(q, result)
            # Contexte brut des outils : necessaire au juge pour la fidelite
            row["contexts"] = "\n\n".join(result.get("contexts", []))[:MAX_CONTEXT_CHARS]
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
            row["latency"] = time.perf_counter() - t0
        # Quota journalier du LLM atteint : inutile de continuer, reprendre plus tard avec --resume
        quota_hit = "error" in row and (
            "rate_limit_exceeded" in row["error"]
        ) and ("per day" in row["error"] or "(TPD)" in row["error"] or "(RPD)" in row["error"])
        if quota_hit:
            print(f"Quota journalier du LLM atteint sur {q['query_id']}. Arret. "
                  f"Reprendre plus tard : --resume {out_file.name if out_file.parent == RESULTS_FOLDER else out_file}",
                  flush=True)
            break
        with open(out_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        done[q["query_id"]] = row
        print(f"[{i}/{len(questions)}] {q['query_id']} {row['latency']:.0f}s "
              + (f"ERROR {row['error'][:80]}" if "error" in row else
                 f"files={row['evidence_file_recall']:.2f} cites={row['answer_cites_evidence']:.2f}"),
              flush=True)

    # Notes du juge externe (fichier .judgments.json a cote du .jsonl)
    judgments_file = out_file.with_suffix(".judgments.json")
    judgments = json.loads(judgments_file.read_text(encoding="utf-8")) if judgments_file.exists() else {}
    rows = []
    for q in questions:
        if q["query_id"] not in done:
            continue
        row = dict(done[q["query_id"]])
        if q["query_id"] in judgments:
            row["judge"] = judgments[q["query_id"]]
        rows.append(row)
    summary = summarize(rows)
    # Fichier complete avec plusieurs versions de l'agent : resume par version
    by_version = defaultdict(list)
    for row in rows:
        by_version[row.get("agent_version", LEGACY_AGENT_VERSION)].append(row)
    if len(by_version) > 1:
        summary["by_agent_version"] = {v: summarize(rs) for v, rs in sorted(by_version.items())}
    summary_file = out_file.with_suffix(".summary.json")
    summary_file.write_text(json.dumps({
        "date": datetime.now().isoformat(timespec="seconds"),
        "judge": f"external ({judgments_file.name})",
        "top_k": args.top_k,
        "generator": f"{LLM_PROVIDER}:{LLM_MODEL}",
        "questions": [q["query_id"] for q in questions],
        "summary": summary,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n===== GENERATION SUMMARY =====")
    for key, value in summary.items():
        print(f"{key:32s} {value if not isinstance(value, float) else round(value, 3)}")
    print("\nSaved:", out_file, "\n      ", summary_file)


if __name__ == "__main__":
    main()

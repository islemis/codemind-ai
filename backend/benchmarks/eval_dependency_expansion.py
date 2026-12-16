"""
Evaluation de l'expansion par dependances du retriever (backend/services/qdrant_service.py).

Compare, sur les memes questions :
  - fusion top 7        : fusion RRF Jina + Cross-Encoder, top 7 (reference actuelle)
  - fusion top 12       : meme fusion, top 12 (meme budget max que l'expansion)
  - fusion meme taille  : fusion top N, N = taille de la liste avec expansion pour CETTE question
  - expansion           : top 7 + chunks des classes utilisees par ce top 7 (max 12)

Pour isoler l'effet des dependances, comparer l'expansion a "fusion meme taille"
(meme nombre de chunks envoyes au LLM), pas a "fusion top 7".

Utilise directement search_components (le vrai retriever du backend).

Lancer depuis la racine du projet :
    python -m backend.benchmarks.eval_dependency_expansion

Sortie : backend/benchmarks/results_expansion/codemind_expansion_<date>.json (+ .txt)
"""
import json
import math
import time
from datetime import datetime
from pathlib import Path

from backend.local_project_service import load_local_project
from backend.services.qdrant_service import (
    CANDIDATE_K,
    COLLECTION_NAME,
    FUSION_ALPHA,
    MAX_RESULTS,
    RERANK_MODEL,
    RRF_K,
    search_components,
)

FOLDER = Path(__file__).resolve().parent
RESULTS_FOLDER = FOLDER / "results_expansion"
PROJECT_PATH = "C:/Users/ASUS/Desktop/projects/AlloService/AlloService-main"
TOP_K = 7


def metrics(retrieved: list[str], relevant: set[str]) -> dict:
    correct = [cid for cid in retrieved if cid in relevant]
    mrr = next((1 / r for r, cid in enumerate(retrieved, 1) if cid in relevant), 0.0)
    dcg = sum(1 / math.log2(r + 1) for r, cid in enumerate(retrieved, 1) if cid in relevant)
    idcg = sum(1 / math.log2(r + 1) for r in range(1, min(len(relevant), len(retrieved)) + 1))
    return {
        "recall": len(correct) / len(relevant),
        "precision": len(correct) / len(retrieved) if retrieved else 0.0,
        "mrr": mrr,
        "ndcg": dcg / idcg if idcg else 0.0,
        "hit_rate": 1.0 if correct else 0.0,
        "full_recall": 1.0 if len(correct) == len(relevant) else 0.0,
        "size": len(retrieved),
    }


def average(rows: list[dict]) -> dict:
    return {key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}


def main():
    with open(FOLDER / "CodeMind_100_questions_benchmark.jsonl", encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    with open(FOLDER / "qrels_100.json", encoding="utf-8") as f:
        qrels = json.load(f)

    project = load_local_project(PROJECT_PATH)["project_path"]
    search_components(project, "warmup")  # charger les modeles hors chronometrage

    rows_before, rows_after, rows_top12, rows_same, details = [], [], [], [], []

    for q in questions:
        relevant = {str(cid) for cid in qrels.get(q["query_id"], [])}
        if not relevant:
            continue

        t0 = time.perf_counter()
        before = search_components(project, q["question"], top_k=TOP_K, expand_dependencies=False)
        latency_before = time.perf_counter() - t0

        t0 = time.perf_counter()
        after = search_components(project, q["question"], top_k=TOP_K, expand_dependencies=True)
        latency_after = time.perf_counter() - t0

        top12 = search_components(project, q["question"], top_k=MAX_RESULTS, expand_dependencies=False)

        ids_before = [r["chunk_id"] for r in before]
        ids_after = [r["chunk_id"] for r in after]
        ids_top12 = [r["chunk_id"] for r in top12]
        ids_same = ids_top12[:len(ids_after)]  # fusion avec le meme nombre de chunks
        m_before = metrics(ids_before, relevant) | {"latency": latency_before}
        m_after = metrics(ids_after, relevant) | {"latency": latency_after}
        m_top12 = metrics(ids_top12, relevant) | {"latency": latency_before}
        m_same = metrics(ids_same, relevant) | {"latency": latency_before}
        rows_before.append(m_before)
        rows_after.append(m_after)
        rows_top12.append(m_top12)
        rows_same.append(m_same)

        added = [r for r in after if r["retrieval"] == "dependency"]
        details.append({
            "query_id": q["query_id"],
            "question": q["question"],
            "before": m_before,
            "after": m_after,
            "fusion_top12": m_top12,
            "fusion_same_size": m_same,
            "dependencies_added": [
                {
                    "file": r["file"],
                    "name": r.get("name"),
                    "used_by": r.get("dependency_of"),
                    "relevant": r["chunk_id"] in relevant,
                }
                for r in added
            ],
            "recovered_by_expansion": sorted(
                r["file"] for r in added if r["chunk_id"] in relevant
            ),
            "still_missing": sorted(relevant - set(ids_after)),
        })
        print(
            f"{q['query_id']}: R@7 {m_before['recall']:.2f} | fusion meme taille {m_same['recall']:.2f} "
            f"| expansion {m_after['recall']:.2f} "
            f"(+{len(added)} deps, {sum(d['relevant'] for d in details[-1]['dependencies_added'])} pertinents)",
            flush=True,
        )

    summary_before, summary_after = average(rows_before), average(rows_after)
    summary_top12, summary_same = average(rows_top12), average(rows_same)
    added_total = sum(len(d["dependencies_added"]) for d in details)
    added_relevant = sum(len(d["recovered_by_expansion"]) for d in details)
    improved = [d["query_id"] for d in details if d["after"]["recall"] > d["before"]["recall"]]
    better_than_same = [d["query_id"] for d in details
                        if d["after"]["recall"] > d["fusion_same_size"]["recall"]]
    worse_than_same = [d["query_id"] for d in details
                       if d["after"]["recall"] < d["fusion_same_size"]["recall"]]

    output = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "collection": COLLECTION_NAME,
        "config": {
            "top_k": TOP_K,
            "max_results": MAX_RESULTS,
            "candidate_k": CANDIDATE_K,
            "reranker": RERANK_MODEL,
            "fusion_alpha": FUSION_ALPHA,
            "rrf_k": RRF_K,
        },
        "evaluated": len(details),
        "fusion_top7": summary_before,
        "fusion_top12": summary_top12,
        "fusion_same_size": summary_same,
        "expansion_top7_plus_deps": summary_after,
        "gain_vs_fusion_top7": {k: summary_after[k] - summary_before[k] for k in summary_before},
        "gain_vs_fusion_same_size": {k: summary_after[k] - summary_same[k] for k in summary_same},
        "gain_vs_fusion_top12": {k: summary_after[k] - summary_top12[k] for k in summary_top12},
        "expansion_stats": {
            "dependencies_added_total": added_total,
            "dependencies_relevant": added_relevant,
            "dependency_precision": added_relevant / added_total if added_total else 0.0,
            "questions_improved": len(improved),
            "questions_improved_ids": improved,
            "better_than_same_size": better_than_same,
            "worse_than_same_size": worse_than_same,
        },
        "details": details,
    }

    RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_file = RESULTS_FOLDER / f"codemind_expansion_{stamp}.json"
    txt_file = RESULTS_FOLDER / f"codemind_expansion_{stamp}.txt"
    json_file.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")

    labels = [("recall", "Recall"), ("full_recall", "Recall complet (100%)"), ("precision", "Precision"),
              ("mrr", "MRR"), ("ndcg", "nDCG"), ("hit_rate", "Hit rate"), ("size", "Taille liste"),
              ("latency", "Latence (s)")]
    lines = [
        "CODEMIND AI - EVALUATION EXPANSION PAR DEPENDANCES",
        f"Date : {output['date']} | Questions : {len(details)}",
        f"Config : Jina top {CANDIDATE_K} -> fusion RRF (alpha={FUSION_ALPHA}) -> top {TOP_K} -> + deps (max {MAX_RESULTS})",
        "",
        "Comparaison juste = Expansion vs Fusion meme taille (meme nombre de chunks).",
        "",
        f"{'Metrique':24s} {'Fus@7':>8s} {'Fus@12':>8s} {'Fus=N':>8s} {'Expans.':>8s} {'Gain=N':>8s}",
    ]
    for key, label in labels:
        lines.append(
            f"{label:24s} {summary_before[key]:8.3f} {summary_top12[key]:8.3f} {summary_same[key]:8.3f} "
            f"{summary_after[key]:8.3f} {summary_after[key] - summary_same[key]:+8.3f}"
        )
    lines += [
        "",
        f"Dependances ajoutees : {added_total} ; pertinentes : {added_relevant} "
        f"({output['expansion_stats']['dependency_precision']:.1%})",
        f"Questions ameliorees vs fusion@7 : {len(improved)} / {len(details)}",
        f"Expansion vs fusion meme taille : mieux sur {len(better_than_same)}, "
        f"moins bien sur {len(worse_than_same)}, egal sur {len(details) - len(better_than_same) - len(worse_than_same)}",
        "",
        "CHUNKS RECUPERES PAR L'EXPANSION :",
    ]
    for d in details:
        if d["recovered_by_expansion"]:
            lines.append(f"  [{d['query_id']}] recall {d['before']['recall']:.2f} -> {d['after']['recall']:.2f} : "
                         + ", ".join(Path(f).name for f in d["recovered_by_expansion"]))
    txt_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n" + "\n".join(lines[:20]))
    print(f"\nSaved : {json_file}\n        {txt_file}")


if __name__ == "__main__":
    main()

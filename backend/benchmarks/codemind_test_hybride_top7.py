"""CodeMind AI - test Top-7 hybride, sans modifier les anciens benchmarks.

Usage (depuis le dossier du projet, avec les JSON de benchmark a cote) :
    python codemind_test_hybride_top7.py

Compare Jina, Cross-Encoder, Fusion RRF (alpha=0.5) et une selection
hybride : Top 3 Jina + Top 3 Cross-Encoder + completer par RRF, sans doublons.
Toutes les methodes utilisent les MEMES 20 candidats pour chaque question.
"""

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from sentence_transformers import CrossEncoder, SentenceTransformer
from backend.local_project_service import load_local_project


# ====================== CONFIGURATION ======================
COLLECTION = "codemind_code_jina"
K = 7
CANDIDATE_K = 20
RRF_K = 60
JINA_KEEP = 3
RERANK_KEEP = 3

JINA_MODEL = "jinaai/jina-embeddings-v2-base-code"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
FOLDER = Path(__file__).resolve().parent
RESULTS_FOLDER = FOLDER / "results_hybride"  # Nouveau dossier, aucun ecrasement
PROJECT_PATH = "C:/Users/ASUS/Desktop/projects/AlloService/AlloService-main"

parser = argparse.ArgumentParser(description="Comparer Fusion et Top-7 hybride")
parser.add_argument("--alpha", type=float, default=0.5, help="Poids Jina dans RRF (defaut 0.5)")
args = parser.parse_args()
ALPHA = args.alpha
if not 0 <= ALPHA <= 1:
    parser.error("--alpha doit etre compris entre 0 et 1")

# ====================== DONNEES ======================
with open(FOLDER / "CodeMind_100_questions_benchmark.jsonl", encoding="utf-8") as f:
    questions = [json.loads(line) for line in f if line.strip()]
with open(FOLDER / "qrels_100.json", encoding="utf-8") as f:
    qrels = json.load(f)

# ====================== QDRANT ======================
client = QdrantClient(url="http://localhost:6333")
project = load_local_project(PROJECT_PATH)
project_filter = Filter(
    must=[FieldCondition(
        key="project_path",
        match=MatchValue(value=project["project_path"]),
    )]
)
if not client.collection_exists(COLLECTION):
    raise RuntimeError(f"Collection {COLLECTION} does not exist")

# ====================== MODELES ======================
print("Chargement Jina...")
jina_model = SentenceTransformer(JINA_MODEL, trust_remote_code=True)
print("Chargement Cross-Encoder...")
reranker = CrossEncoder(RERANK_MODEL)

jina_model.encode(["warmup"], normalize_embeddings=True)
reranker.predict([["test question", "test document"]], show_progress_bar=False)


def retrieve_all(question):
    """Classement de 20 candidats, sans utiliser les reponses (Qrels)."""
    vector = jina_model.encode([question], normalize_embeddings=True)[0].tolist()
    candidates = client.query_points(
        collection_name=COLLECTION,
        query=vector,
        query_filter=project_filter,
        limit=CANDIDATE_K,
        with_payload=True,
    ).points

    if not candidates:
        return {key: [] for key in ("jina", "reranker", "fusion", "hybride")}, []

    pairs = []
    for hit in candidates:
        payload = hit.payload or {}
        code = payload.get("code", "")
        if not code:
            raise RuntimeError(f"Missing code in chunk {hit.id}")
        doc = (
            f"File: {payload.get('file', '')}\n"
            f"Symbol: {payload.get('name', '')}\n"
            f"Code:\n{code[:3000]}"
        )
        pairs.append([question, doc])

    scores = reranker.predict(pairs, batch_size=16, show_progress_bar=False)
    order = sorted(range(len(candidates)), key=lambda i: float(scores[i]), reverse=True)
    ranked_rerank = [candidates[i] for i in order]

    jina_rank = {str(h.id): i for i, h in enumerate(candidates, start=1)}
    rerank_rank = {str(candidates[idx].id): i for i, idx in enumerate(order, start=1)}

    def rrf(hit):
        key = str(hit.id)
        return ALPHA / (RRF_K + jina_rank[key]) + (1 - ALPHA) / (RRF_K + rerank_rank[key])

    ranked_fusion = sorted(candidates, key=rrf, reverse=True)

    # Methode experimentale : garder 3 premiers Jina et 3 premiers reranker,
    # puis completer jusqu'a 7 avec les meilleurs restants selon RRF.
    chosen = {}
    for hit in candidates[:JINA_KEEP]:
        chosen[str(hit.id)] = hit
    for hit in ranked_rerank[:RERANK_KEEP]:
        chosen[str(hit.id)] = hit
    for hit in ranked_fusion:
        if len(chosen) >= K:
            break
        chosen.setdefault(str(hit.id), hit)

    # Les memes scores RRF ordonnent les chunks retenus par l'hybride.
    ranked_hybride = sorted(chosen.values(), key=rrf, reverse=True)[:K]

    return {
        "jina": candidates[:K],
        "reranker": ranked_rerank[:K],
        "fusion": ranked_fusion[:K],
        "hybride": ranked_hybride,
    }, candidates


def evaluate(hits, relevant):
    """Metriques identiques au script historique (Precision@7 = pertinents / 7)."""
    ids = [str(hit.id) for hit in hits]
    correct = len(set(ids) & relevant)
    mrr = next((1.0 / i for i, key in enumerate(ids, 1) if key in relevant), 0.0)
    dcg = sum(1.0 / math.log2(i + 1) for i, key in enumerate(ids, 1) if key in relevant)
    ideal_count = min(len(relevant), K)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_count + 1))
    return {
        "precision": correct / K,
        "recall": correct / len(relevant),
        "mrr": mrr,
        "ndcg": dcg / idcg if idcg else 0.0,
        "hit_rate": 1 if correct else 0,
    }


# ====================== BENCHMARK ======================
rows = []
print(f"\nTest de {len(questions)} questions | alpha={ALPHA} | Top 7 / candidats Top 20")
for idx, q in enumerate(questions, start=1):
    qid = q["query_id"]
    relevant = {str(x) for x in qrels.get(qid, [])}
    if not relevant:
        print(f"{qid}: ignore, aucun Qrel")
        continue

    t0 = time.perf_counter()
    rankings, candidates = retrieve_all(q["question"])
    latency = time.perf_counter() - t0
    metrics = {method: evaluate(hits, relevant) for method, hits in rankings.items()}

    candidate_ids = {str(x.id) for x in candidates}
    fusion_ids = {str(x.id) for x in rankings["fusion"]}
    hybrid_ids = {str(x.id) for x in rankings["hybride"]}
    rows.append({
        "query_id": qid,
        "benchmark_position": idx,
        "latency": latency,
        "candidate_recall": len(candidate_ids & relevant) / len(relevant),
        "metrics": metrics,
        "retrieved_ids": {method: [str(h.id) for h in hits] for method, hits in rankings.items()},
        "fusion_missing_but_in_top20": sorted((candidate_ids & relevant) - fusion_ids),
        "hybride_missing_but_in_top20": sorted((candidate_ids & relevant) - hybrid_ids),
    })
    if idx % 10 == 0 or idx == len(questions):
        print(f"{idx}/{len(questions)} questions traitees")

if not rows:
    raise ValueError("Aucune question evaluee")

methods = ("jina", "reranker", "fusion", "hybride")
metric_names = ("precision", "recall", "mrr", "ndcg", "hit_rate")
summary = {
    method: {
        name: sum(r["metrics"][method][name] for r in rows) / len(rows)
        for name in metric_names
    }
    for method in methods
}
candidate_recall = sum(r["candidate_recall"] for r in rows) / len(rows)
mean_latency = sum(r["latency"] for r in rows) / len(rows)

improved = [r["query_id"] for r in rows if r["metrics"]["hybride"]["recall"] > r["metrics"]["fusion"]["recall"]]
degraded = [r["query_id"] for r in rows if r["metrics"]["hybride"]["recall"] < r["metrics"]["fusion"]["recall"]]

print("\n========== COMPARAISON TOP 7 ==========")
print(f"{'Methode':<14} {'Precision@7':>13} {'Recall@7':>12} {'MRR':>8} {'nDCG@7':>9}")
for method in methods:
    m = summary[method]
    print(f"{method:<14} {m['precision']:>13.4f} {m['recall']:>12.4f} {m['mrr']:>8.4f} {m['ndcg']:>9.4f}")
print(f"\nCandidate Recall@20 : {candidate_recall:.4f}")
print(f"Recall hybride - fusion : {summary['hybride']['recall'] - summary['fusion']['recall']:+.4f}")
print(f"Questions ameliorees : {len(improved)} | degradees : {len(degraded)}")
print(f"Exemples ameliorees : {', '.join(improved[:12]) or 'aucune'}")
print(f"Exemples degradees  : {', '.join(degraded[:12]) or 'aucune'}")
print(f"Latence par question (calcul des 4 classements) : {mean_latency:.3f} s")

# ====================== SAUVEGARDE SANS ECRASEMENT ======================
RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
output = {
    "experiment": "top3_jina_top3_crossencoder_fill_rrf_to7",
    "collection": COLLECTION,
    "k": K,
    "candidate_k": CANDIDATE_K,
    "jina_keep": JINA_KEEP,
    "reranker_keep": RERANK_KEEP,
    "alpha": ALPHA,
    "rrf_k": RRF_K,
    "evaluated": len(rows),
    "skipped": len(questions) - len(rows),
    "candidate_recall": candidate_recall,
    "mean_latency": mean_latency,
    "summary": summary,
    "hybride_vs_fusion": {
        "delta_recall": summary["hybride"]["recall"] - summary["fusion"]["recall"],
        "improved_questions": improved,
        "degraded_questions": degraded,
    },
    "details": rows,
}

base = f"codemind_hybride_a{ALPHA}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
number = 0
while True:
    extra = f"_{number}" if number else ""
    output_file = RESULTS_FOLDER / f"{base}{extra}.json"
    try:
        with open(output_file, "x", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)
        break
    except FileExistsError:
        number += 1
print("\nResultat sauvegarde (sans ecrasement) :", output_file)

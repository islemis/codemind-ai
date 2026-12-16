import argparse
import json
import math
import time
from pathlib import Path
from datetime import datetime

from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from sentence_transformers import SentenceTransformer, CrossEncoder

from backend.local_project_service import load_local_project


# ======================================
# CONFIGURATION
# ======================================

COLLECTION = "codemind_code_jina"
K = 7
CANDIDATE_K = 20
RRF_K = 60

JINA_MODEL = "jinaai/jina-embeddings-v2-base-code"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

FOLDER = Path(__file__).resolve().parent
RESULTS_FOLDER = FOLDER / "results_diagnostic"

PROJECT_PATH = (
    "C:/Users/ASUS/Desktop/projects/"
    "AlloService/AlloService-main"
)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--mode",
    choices=["jina", "jina_rerank", "jina_rerank_fusion"],
    required=True,
)
parser.add_argument(
    "--alpha",
    type=float,
    default=0.7,
    help="Poids du classement Jina (0.7 = 70 %% Jina, 30 %% Reranker)",
)
args = parser.parse_args()
MODE = args.mode
ALPHA = args.alpha
USE_RERANK = MODE in ("jina_rerank", "jina_rerank_fusion")

if not 0 <= ALPHA <= 1:
    parser.error("--alpha doit etre compris entre 0 et 1")


# ======================================
# CHARGER QUESTIONS ET QRELS
# ======================================

with open(FOLDER / "CodeMind_100_questions_benchmark.jsonl", encoding="utf-8") as f:
    questions = [json.loads(line) for line in f if line.strip()]

with open(FOLDER / "qrels_100.json", encoding="utf-8") as f:
    qrels = json.load(f)


# ======================================
# QDRANT
# ======================================

client = QdrantClient(url="http://localhost:6333")
project = load_local_project(PROJECT_PATH)
project_filter = Filter(
    must=[
        FieldCondition(
            key="project_path",
            match=MatchValue(value=project["project_path"]),
        )
    ]
)

if not client.collection_exists(COLLECTION):
    raise RuntimeError(f"Collection {COLLECTION} does not exist.")


# ======================================
# INITIALISER LES MODELES
# ======================================

print("Loading Jina Dense model...")
jina_model = SentenceTransformer(JINA_MODEL, trust_remote_code=True)

reranker = None
if USE_RERANK:
    print("Loading Cross-Encoder reranker...")
    reranker = CrossEncoder(RERANK_MODEL)

# Warmup hors chronometrage
jina_model.encode(["warmup"], normalize_embeddings=True)
if reranker is not None:
    reranker.predict(
        [["test question", "test document"]],
        show_progress_bar=False,
    )


# ======================================
# RECHERCHE JINA + RERANKING
# ======================================

def retrieve(question):
    vector = jina_model.encode(
        [question], normalize_embeddings=True
    )[0].tolist()

    limit = CANDIDATE_K if USE_RERANK else K
    candidates = client.query_points(
        collection_name=COLLECTION,
        query=vector,
        query_filter=project_filter,
        limit=limit,
        with_payload=USE_RERANK,
    ).points

    jina_top7 = candidates[:K]

    # Sans reranking, une seule methode est disponible.
    if MODE == "jina":
        return jina_top7, candidates, {"jina": jina_top7}

    if not candidates:
        empty = {"jina": [], "reranker": [], "fusion": []}
        return [], candidates, empty

    pairs = []
    for hit in candidates:
        payload = hit.payload or {}
        code = payload.get("code", "")

        if not code:
            raise RuntimeError(f"Missing code in chunk {hit.id}")

        document = (
            f"File: {payload.get('file', '')}\n"
            f"Symbol: {payload.get('name', '')}\n"
            f"Code:\n{code[:3000]}"
        )
        pairs.append([question, document])

    scores = reranker.predict(
        pairs,
        batch_size=16,
        show_progress_bar=False,
    )

    # Meme liste de 20 candidats : comparer les Top 7 de chaque methode.
    order = sorted(
        range(len(candidates)),
        key=lambda i: float(scores[i]),
        reverse=True,
    )
    rerank_top7 = [candidates[i] for i in order[:K]]

    jina_rank = {
        str(hit.id): rank
        for rank, hit in enumerate(candidates, start=1)
    }
    rerank_rank = {
        str(candidates[i].id): rank
        for rank, i in enumerate(order, start=1)
    }

    def fused_score(hit):
        hid = str(hit.id)
        return (
            ALPHA / (RRF_K + jina_rank[hid])
            + (1 - ALPHA) / (RRF_K + rerank_rank[hid])
        )

    fusion_top7 = sorted(
        candidates, key=fused_score, reverse=True
    )[:K]

    diagnostic_rankings = {
        "jina": jina_top7,
        "reranker": rerank_top7,
        "fusion": fusion_top7,
    }

    selected = (
        rerank_top7 if MODE == "jina_rerank" else fusion_top7
    )
    return selected, candidates, diagnostic_rankings


# ======================================
# FONCTIONS D'EVALUATION
# ======================================

def evaluate_top7(selected_hits, relevant):
    """Precision@7 et Recall@7 pour une methode, sur une question."""
    ids = {str(hit.id) for hit in selected_hits}
    correct = len(ids & relevant)
    return {
        "precision": correct / K,
        "recall": correct / len(relevant) if relevant else 0.0,
    }


# ======================================
# EVALUATION
# ======================================

results = []

for q in questions:
    query_id = q["query_id"]
    relevant = {str(chunk_id) for chunk_id in qrels.get(query_id, [])}

    if not relevant:
        print(f"{query_id}: skipped (no Qrels)")
        continue

    start_time = time.perf_counter()
    hits, candidates, diagnostic_rankings = retrieve(q["question"])
    latency = time.perf_counter() - start_time

    retrieved = [str(hit.id) for hit in hits]
    correct = set(retrieved) & relevant

    precision = len(correct) / K
    recall = len(correct) / len(relevant)

    mrr = 0.0
    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in relevant:
            mrr = 1 / rank
            break

    dcg = sum(
        1 / math.log2(rank + 1)
        for rank, chunk_id in enumerate(retrieved, start=1)
        if chunk_id in relevant
    )
    ideal_count = min(len(relevant), K)
    idcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )
    ndcg = dcg / idcg if idcg else 0.0

    hit_rate = 1 if correct else 0
    candidate_ids = {str(hit.id) for hit in candidates}
    candidate_recall = len(candidate_ids & relevant) / len(relevant)

    # Diagnostic par question, calcule APRES avoir defini les Qrels.
    diagnostic = {
        method: evaluate_top7(method_hits, relevant)
        for method, method_hits in diagnostic_rankings.items()
    }

    results.append({
        "query_id": query_id,
        "retrieved_ids": retrieved,
        "precision": precision,
        "recall": recall,
        "mrr": mrr,
        "ndcg": ndcg,
        "hit_rate": hit_rate,
        "candidate_recall": candidate_recall,
        "latency": latency,
        "diagnostic": diagnostic,
        "relevant_found_in_top20_but_not_top7": sorted(
            (candidate_ids & relevant) - correct
        ),
        "relevant_missing_from_candidates": sorted(
            relevant - candidate_ids
        ),
    })

    comparison = " | ".join(
        f"{method}: P@7={values['precision']:.3f} "
        f"R@7={values['recall']:.3f}"
        for method, values in diagnostic.items()
    )
    print(
        f"{query_id}: {comparison} | "
        f"Candidates R@{CANDIDATE_K if USE_RERANK else K}="
        f"{candidate_recall:.3f}"
    )


# ======================================
# MOYENNES
# ======================================

if not results:
    raise ValueError("No questions evaluated.")

metric_names = [
    "precision", "recall", "mrr", "ndcg", "hit_rate",
    "candidate_recall", "latency",
]
metrics = {
    name: sum(row[name] for row in results) / len(results)
    for name in metric_names
}

methods = list(results[0]["diagnostic"])
diagnostic_summary = {
    method: {
        name: sum(row["diagnostic"][method][name] for row in results)
        / len(results)
        for name in ("precision", "recall")
    }
    for method in methods
}

print(f"\n===== {MODE.upper()} BENCHMARK =====")
print("Collection:", COLLECTION)
print("Evaluated questions:", len(results))
print("Skipped questions:", len(questions) - len(results))

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")

print("\n===== DIAGNOSTIC TOP 7 (MEMES QUESTIONS) =====")
for method, values in diagnostic_summary.items():
    print(
        f"{method}: "
        f"Precision@7={values['precision']:.4f} | "
        f"Recall@7={values['recall']:.4f}"
    )

if USE_RERANK:
    print(f"Candidate Recall@{CANDIDATE_K}: {metrics['candidate_recall']:.4f}")
    print(
        f"Ecart candidats -> Top {K}: "
        f"{metrics['candidate_recall'] - metrics['recall']:.4f}"
    )


# ======================================
# SAUVEGARDER LES RESULTATS
# ======================================

RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
output = {
    "method": MODE,
    "collection": COLLECTION,
    "k": K,
    "candidate_k": CANDIDATE_K if USE_RERANK else K,
    "reranker": RERANK_MODEL if USE_RERANK else None,
    "alpha": ALPHA if MODE == "jina_rerank_fusion" else None,
    "rrf_k": RRF_K if MODE == "jina_rerank_fusion" else None,
    "evaluated": len(results),
    "skipped": len(questions) - len(results),
    "metrics": metrics,
    "diagnostic_summary": diagnostic_summary,
    "details": results,
}

# Sauvegarde dans un DOSSIER SEPARE, avec nom UNIQUE a chaque execution.
# Aucun resultat existant n'est remplace, meme si le nom est deja utilise.
suffix = f"_a{ALPHA}" if MODE == "jina_rerank_fusion" else ""
horodatage = datetime.now().strftime("%Y%m%d_%H%M%S")
base_name = f"codemind_diagnostic_{MODE}{suffix}_{horodatage}"
numero = 0

while True:
    extra = f"_{numero}" if numero else ""
    output_file = RESULTS_FOLDER / f"{base_name}{extra}.json"
    try:
        with open(output_file, "x", encoding="utf-8") as f:
            json.dump(output, f, indent=2)
        break
    except FileExistsError:
        numero += 1

print("\nSaved (sans ecrasement):", output_file)

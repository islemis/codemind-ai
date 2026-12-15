import argparse
import json
import math
import time
from pathlib import Path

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

# Fusion : poids du classement Jina vs Reranker
RRF_K = 60

JINA_MODEL = "jinaai/jina-embeddings-v2-base-code"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

FOLDER = Path(__file__).resolve().parent
RESULTS_FOLDER = FOLDER / "results"

PROJECT_PATH = (
    "C:/Users/ASUS/Desktop/projects/"
    "AlloService/AlloService-main"
)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--mode",
    choices=["jina", "jina_rerank", "jina_rerank_fusion"],
    required=True
)
parser.add_argument(
    "--alpha",
    type=float,
    default=0.7,
    help="Poids du classement Jina (0.7 = 70 %% Jina, 30 %% Reranker)"
)

args = parser.parse_args()
MODE = args.mode
ALPHA = args.alpha
USE_RERANK = MODE in ("jina_rerank", "jina_rerank_fusion")


# ======================================
# CHARGER QUESTIONS ET QRELS
# ======================================

with open(FOLDER / "CodeMind_100_questions_benchmark.jsonl", encoding="utf-8") as f:
    questions = [
        json.loads(line)
        for line in f
        if line.strip()
    ]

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
            match=MatchValue(value=project["project_path"])
        )
    ]
)

if not client.collection_exists(COLLECTION):
    raise RuntimeError(
        f"Collection {COLLECTION} does not exist."
    )


# ======================================
# INITIALISER LES MODELES
# ======================================

print("Loading Jina Dense model...")

jina_model = SentenceTransformer(
    JINA_MODEL,
    trust_remote_code=True
)

reranker = None

if USE_RERANK:
    print("Loading Cross-Encoder reranker...")
    reranker = CrossEncoder(RERANK_MODEL)


# Warmup hors chronometrage
jina_model.encode(
    ["warmup"],
    normalize_embeddings=True
)

if reranker is not None:
    reranker.predict(
        [["test question", "test document"]],
        show_progress_bar=False
    )


# ======================================
# RECHERCHE JINA + RERANKING
# ======================================

def retrieve(question):

    # 1. Embedding Jina de la question
    vector = jina_model.encode(
        [question],
        normalize_embeddings=True
    )[0].tolist()

    # 2. Recuperation des candidats
    limit = CANDIDATE_K if USE_RERANK else K

    hits = client.query_points(
        collection_name=COLLECTION,
        query=vector,
        query_filter=project_filter,
        limit=limit,
        with_payload=USE_RERANK
    ).points

    # Jina seul : Top K directement
    if MODE == "jina":
        return hits, hits

    # 3. Preparer les paires question / code
    pairs = []

    for hit in hits:
        payload = hit.payload or {}

        code = payload.get("code", "")

        if not code:
            raise RuntimeError(
                f"Missing code in chunk {hit.id}"
            )

        document = (
            f"File: {payload.get('file', '')}\n"
            f"Symbol: {payload.get('name', '')}\n"
            f"Code:\n{code[:3000]}"
        )

        pairs.append([question, document])

    if not pairs:
        return [], hits

    # 4. Scores du Cross-Encoder
    scores = reranker.predict(
        pairs,
        batch_size=16,
        show_progress_bar=False
    )

    # 5a. Reranker seul : trier les 20 candidats selon le Cross-Encoder
    if MODE == "jina_rerank":
        ranked = sorted(
            zip(hits, scores),
            key=lambda item: float(item[1]),
            reverse=True
        )
        return [hit for hit, score in ranked[:K]], hits

    # 5b. Fusion ponderee des CLASSEMENTS (Weighted RRF)
    #   score = ALPHA       / (RRF_K + rang_jina)
    #         + (1 - ALPHA) / (RRF_K + rang_reranker)
    # On fusionne les rangs et pas les scores bruts,
    # car cosine Jina et logits du Cross-Encoder n'ont pas la meme echelle.

    # Rang Jina = ordre renvoye par Qdrant (1, 2, 3, ...)
    jina_rank = {
        str(hit.id): rank
        for rank, hit in enumerate(hits, start=1)
    }

    # Rang Reranker = ordre selon le score du Cross-Encoder
    order = sorted(
        range(len(hits)),
        key=lambda i: float(scores[i]),
        reverse=True
    )
    rerank_rank = {
        str(hits[i].id): rank
        for rank, i in enumerate(order, start=1)
    }

    def fused_score(hit):
        hid = str(hit.id)
        return (
            ALPHA / (RRF_K + jina_rank[hid])
            + (1 - ALPHA) / (RRF_K + rerank_rank[hid])
        )

    fused = sorted(hits, key=fused_score, reverse=True)

    return fused[:K], hits


# ======================================
# EVALUATION
# ======================================

results = []

for q in questions:

    query_id = q["query_id"]
    relevant = {
        str(chunk_id)
        for chunk_id in qrels.get(query_id, [])
    }

    if not relevant:
        print(f"{query_id}: skipped (no Qrels)")
        continue

    start_time = time.perf_counter()

    hits, candidates = retrieve(q["question"])

    latency = time.perf_counter() - start_time

    retrieved = [str(hit.id) for hit in hits]
    correct = set(retrieved) & relevant

    # Precision et Recall
    precision = len(correct) / K
    recall = len(correct) / len(relevant)

    # MRR
    mrr = 0.0

    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in relevant:
            mrr = 1 / rank
            break

    # nDCG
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

    # Hit Rate
    hit_rate = 1 if correct else 0

    # Recall des candidats : plafond atteignable par le reranking
    candidate_ids = {str(hit.id) for hit in candidates}
    candidate_recall = len(candidate_ids & relevant) / len(relevant)

    results.append({
        "query_id": query_id,
        "retrieved_ids": retrieved,
        "precision": precision,
        "recall": recall,
        "mrr": mrr,
        "ndcg": ndcg,
        "hit_rate": hit_rate,
        "candidate_recall": candidate_recall,
        "latency": latency
    })

    print(
        f"{query_id}: "
        f"Precision={precision:.2f} | "
        f"Recall={recall:.2f} | "
        f"MRR={mrr:.2f}"
    )


# ======================================
# MOYENNES
# ======================================

if not results:
    raise ValueError("No questions evaluated.")

metrics = {}

for metric in [
    "precision",
    "recall",
    "mrr",
    "ndcg",
    "hit_rate",
    "candidate_recall",
    "latency"
]:
    metrics[metric] = sum(
        r[metric] for r in results
    ) / len(results)


print(f"\n===== {MODE.upper()} BENCHMARK =====")
print("Collection:", COLLECTION)
print("Evaluated questions:", len(results))
print("Skipped questions:", len(questions) - len(results))

for name, value in metrics.items():
    print(f"{name}: {value:.4f}")


# ======================================
# SAUVEGARDER LES RESULTATS
# ======================================

RESULTS_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)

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
    "details": results
}

suffix = f"_a{ALPHA}" if MODE == "jina_rerank_fusion" else ""
output_file = RESULTS_FOLDER / f"results_{MODE}{suffix}_v2.json"

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(output, f, indent=2)

print("\nSaved:", output_file)
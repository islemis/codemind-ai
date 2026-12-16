
import re
import uuid
from functools import lru_cache
from pathlib import Path

from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder, SentenceTransformer

from backend.services.embedding_service import prepare_document


# Configuration
QDRANT_URL = "http://localhost:6333"
COLLECTION_NAME = "codemind_code_jina"
JINA_MODEL = "jinaai/jina-embeddings-v2-base-code"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CANDIDATE_K = 20
RRF_K = 60
FUSION_ALPHA = 0.5
MAX_RESULTS = 12  # top_k + dependances

client = QdrantClient(url=QDRANT_URL)


# Charger Jina une seule fois
@lru_cache(maxsize=1)
def get_jina_model():
    model = SentenceTransformer(
        JINA_MODEL,
        trust_remote_code=True
    )
    model.max_seq_length = 1024
    return model


def index_components(project_path: str, components: list[dict]):
    if not components:
        raise ValueError("No components found.")

    model = get_jina_model()
    dimension = model.get_embedding_dimension()

    # Créer la collection Jina si nécessaire
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=dimension,  # 768 pour Jina
                distance=models.Distance.COSINE
            )
        )
    else:
        # Vérifier la compatibilité des vecteurs
        config = client.get_collection(
            COLLECTION_NAME
        ).config.params.vectors

        if not isinstance(config, models.VectorParams) or config.size != dimension:
            raise ValueError(
                f"Collection incompatible avec Jina ({dimension} dimensions)."
            )

    project = str(Path(project_path).resolve())

    # Préparer les documents comme dans jina_test
    documents = [
        prepare_document(component)
        for component in components
    ]

    # Générer les embeddings Jina
    vectors = model.encode(
        documents,
        normalize_embeddings=True,
        batch_size=8
    )

    points = []

    for component, vector in zip(components, vectors):
        symbol = (
            f"{project}:{component['file']}:"
            f"{component['name']}:{component['start_line']}"
        )

        points.append(
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_URL, symbol)),
                vector=vector.tolist(),
                payload={
                    **component,
                    "project_path": project
                }
            )
        )

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
        wait=True
    )

    # Le projet a change : reconstruire son graphe de dependances
    _dependency_cache.pop(project, None)

    return {
        "collection": COLLECTION_NAME,
        "indexed_components": len(points)
    }


def _project_filter(project: str):
    return models.Filter(
        must=[
            models.FieldCondition(
                key="project_path",
                match=models.MatchValue(value=project)
            )
        ]
    )


# ======================================
# GRAPHE DE DEPENDANCES (par projet)
# ======================================
# Un chunk depend d'une classe du projet si le nom de cette classe
# (nom du fichier sans extension) apparait dans son code.
# Ex : AuthService utilise UserRepository -> on ajoute UserRepository.

DEPENDENCY_LANGUAGES = {"java", "kotlin", "typescript", "javascript", "csharp", "python"}
GENERIC_NAMES = {"index", "main", "app", "utils", "util", "config", "types", "constants", "test", "tests"}

_dependency_cache: dict[str, dict] = {}


def _load_dependency_graph(project: str):
    if project in _dependency_cache:
        return _dependency_cache[project]

    chunks = {}
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=_project_filter(project),
            limit=1000,
            offset=offset,
            with_payload=True,
        )
        for point in points:
            chunks[str(point.id)] = point.payload
        if offset is None:
            break

    class_chunks: dict[str, list[str]] = {}
    for chunk_id, payload in chunks.items():
        if payload.get("language") not in DEPENDENCY_LANGUAGES:
            continue
        name = Path(payload.get("file", "")).stem
        if len(name) < 4 or name.lower() in GENERIC_NAMES:
            continue
        class_chunks.setdefault(name, []).append(chunk_id)

    for ids in class_chunks.values():
        ids.sort(key=lambda i: chunks[i].get("start_line", 0))

    pattern = None
    if class_chunks:
        names = sorted(class_chunks, key=len, reverse=True)
        pattern = re.compile(r"\b(" + "|".join(map(re.escape, names)) + r")\b")

    graph = {"chunks": chunks, "class_chunks": class_chunks, "pattern": pattern}
    _dependency_cache[project] = graph
    return graph


def _dependencies_of(graph: dict, chunk_id: str) -> set[str]:
    payload = graph["chunks"].get(chunk_id)
    if not payload or graph["pattern"] is None:
        return set()
    own = Path(payload.get("file", "")).stem
    return {
        name for name in graph["pattern"].findall(payload.get("code", ""))
        if name != own
    }


@lru_cache(maxsize=1)
def get_reranker():
    return CrossEncoder(RERANK_MODEL)


def search_components(
    project_path: str,
    query: str,
    top_k: int = 7,
    use_rerank: bool = True,
    expand_dependencies: bool = True,
    max_results: int = MAX_RESULTS,
):
    """Jina top-20 -> fusion RRF avec le reranker -> top_k -> ajout des dependances.

    Benchmark (100 questions) : Recall 0.815 (fusion top 7) -> 0.930 (top 7 + deps, max 12).
    """
    if not client.collection_exists(COLLECTION_NAME):
        raise ValueError("Project has not been indexed.")

    if not query.strip():
        raise ValueError("Search query cannot be empty.")

    project = str(Path(project_path).resolve())

    # Même modèle et paramètres que le benchmark
    model = get_jina_model()

    vector = model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    candidates = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        query_filter=_project_filter(project),
        limit=max(CANDIDATE_K, top_k) if use_rerank else top_k,
        with_payload=True
    ).points

    # 1. Fusion RRF Jina + Cross-Encoder (comme benchmarks/eval.py)
    if use_rerank and candidates:
        pairs = [
            [
                query,
                f"File: {hit.payload.get('file', '')}\n"
                f"Symbol: {hit.payload.get('name', '')}\n"
                f"Code:\n{hit.payload.get('code', '')[:3000]}"
            ]
            for hit in candidates
        ]
        scores = get_reranker().predict(pairs, batch_size=16, show_progress_bar=False)
        order = sorted(range(len(candidates)), key=lambda i: float(scores[i]), reverse=True)
        rerank_rank = {str(candidates[i].id): rank for rank, i in enumerate(order, 1)}
        jina_rank = {str(hit.id): rank for rank, hit in enumerate(candidates, 1)}
        candidates = sorted(
            candidates,
            key=lambda hit: (
                FUSION_ALPHA / (RRF_K + jina_rank[str(hit.id)])
                + (1 - FUSION_ALPHA) / (RRF_K + rerank_rank[str(hit.id)])
            ),
            reverse=True,
        )

    selected = candidates[:top_k]
    results = [
        {"score": round(hit.score, 4), "chunk_id": str(hit.id), "retrieval": "search", **hit.payload}
        for hit in selected
    ]

    # 2. Expansion par dependances : les classes utilisees par le top_k
    if not expand_dependencies or len(results) >= max_results:
        return results

    graph = _load_dependency_graph(project)
    seen = {str(hit.id) for hit in selected}
    candidate_rank = {str(hit.id): rank for rank, hit in enumerate(candidates, 1)}
    candidate_score = {str(hit.id): hit.score for hit in candidates}

    dependency_score: dict[str, float] = {}
    used_by: dict[str, str] = {}
    for rank, hit in enumerate(selected, 1):
        for name in _dependencies_of(graph, str(hit.id)):
            dependency_score[name] = dependency_score.get(name, 0.0) + 1 / rank
            used_by.setdefault(name, hit.payload.get("file", ""))

    for name in sorted(dependency_score, key=dependency_score.get, reverse=True):
        if len(results) >= max_results:
            break
        # Le chunk de cette classe le mieux classe par la recherche, sinon le premier
        chunk_id = min(
            graph["class_chunks"][name],
            key=lambda i: candidate_rank.get(i, len(candidates) + 1),
        )
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        results.append({
            "score": round(candidate_score.get(chunk_id, 0.0), 4),
            "chunk_id": chunk_id,
            "retrieval": "dependency",
            "dependency_of": used_by[name],
            **graph["chunks"][chunk_id],
        })

    return results

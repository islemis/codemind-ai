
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


def _ensure_collection(dimension: int):
    """Creer la collection Jina si besoin, sinon verifier sa dimension."""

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

    # Index de payload : filtres par projet rapides meme avec beaucoup de projets
    schema = client.get_collection(COLLECTION_NAME).payload_schema or {}
    for key in ("project_path", "index_version"):
        if key not in schema:
            client.create_payload_index(
                collection_name=COLLECTION_NAME,
                field_name=key,
                field_schema=models.PayloadSchemaType.KEYWORD,
                wait=True,
            )


def point_id(project: str, component: dict) -> str:
    """Identifiant deterministe d'un chunk (utilise par qrels_100.json :
    ne pas changer ce schema)."""
    symbol = (
        f"{project}:{component['file']}:"
        f"{component['name']}:{component['start_line']}"
    )
    return str(uuid.uuid5(uuid.NAMESPACE_URL, symbol))


def _build_points(project: str, components: list[dict], extra_payload: dict | None = None):
    """Embeddings Jina + points Qdrant (meme preparation qu'avant)."""
    model = get_jina_model()
    _ensure_collection(model.get_embedding_dimension())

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
        points.append(
            models.PointStruct(
                id=point_id(project, component),
                vector=vector.tolist(),
                payload={
                    **component,
                    "project_path": project,
                    **(extra_payload or {}),
                }
            )
        )
    return points


UPSERT_BATCH = 64


def _upsert(points):
    for start in range(0, len(points), UPSERT_BATCH):
        client.upsert(
            collection_name=COLLECTION_NAME,
            points=points[start:start + UPSERT_BATCH],
            wait=True
        )


def index_components(project_path: str, components: list[dict]):
    """Upsert simple (ancien comportement, garde pour compatibilite).
    Pour reindexer un projet, utiliser replace_project_index()."""
    if not components:
        raise ValueError("No components found.")

    project = str(Path(project_path).resolve())
    points = _build_points(project, components)
    _upsert(points)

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
# REINDEXATION SURE (par projet)
# ======================================

def replace_project_index(project_path: str, components: list[dict], on_stage=None):
    """Remplacer l'index d'UN projet sans toucher aux autres.

    1. Embeddings calcules d'abord : si ca echoue, l'ancien index reste intact.
    2. Upsert avec une nouvelle "index_version" (memes IDs deterministes :
       les chunks inchanges sont simplement mis a jour).
    3. Suppression des chunks de CE projet qui n'ont pas cette version
       (fichiers supprimes, symboles renommes, lignes deplacees).
    4. Invalidation du graphe de dependances du projet.
    """
    if not components:
        raise ValueError("No text chunks found in this project.")

    stage = on_stage or (lambda *_: None)
    project = str(Path(project_path).resolve())
    version = uuid.uuid4().hex

    stage("embedding", len(components))
    points = _build_points(project, components, {"index_version": version})

    stage("saving", len(points))
    _upsert(points)

    stage("cleaning", None)
    stale_filter = models.Filter(
        must=[models.FieldCondition(key="project_path", match=models.MatchValue(value=project))],
        must_not=[models.FieldCondition(key="index_version", match=models.MatchValue(value=version))],
    )
    stale = count_points(stale_filter)
    client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=models.FilterSelector(filter=stale_filter),
        wait=True,
    )

    _dependency_cache.pop(project, None)
    return {
        "collection": COLLECTION_NAME,
        "index_version": version,
        "indexed_components": len(points),
        "stale_removed": stale,
    }


def count_points(query_filter) -> int:
    if not client.collection_exists(COLLECTION_NAME):
        return 0
    return client.count(
        collection_name=COLLECTION_NAME, count_filter=query_filter, exact=True
    ).count


def project_index_stats(project_path: str) -> dict:
    """Nombre de chunks et de fichiers indexes pour un projet."""
    project = str(Path(project_path).resolve())
    if not client.collection_exists(COLLECTION_NAME):
        return {"chunks": 0, "files": 0}
    files, chunks, offset = set(), 0, None
    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=_project_filter(project),
            limit=1000,
            offset=offset,
            with_payload=["file"],
            with_vectors=False,
        )
        chunks += len(points)
        files.update(p.payload.get("file") for p in points)
        if offset is None:
            break
    return {"chunks": chunks, "files": len(files)}


def indexed_project_paths() -> set[str]:
    """Tous les project_path presents dans la collection."""
    if not client.collection_exists(COLLECTION_NAME):
        return set()
    paths, offset = set(), None
    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=1000,
            offset=offset,
            with_payload=["project_path"],
            with_vectors=False,
        )
        paths.update(p.payload.get("project_path") for p in points)
        if offset is None:
            break
    paths.discard(None)
    return paths


def delete_project_index(project_path: str) -> int:
    """Supprimer les chunks d'UN projet (jamais la collection entiere)."""
    project = str(Path(project_path).resolve())
    removed = count_points(_project_filter(project))
    if removed:
        client.delete(
            collection_name=COLLECTION_NAME,
            points_selector=models.FilterSelector(filter=_project_filter(project)),
            wait=True,
        )
    _dependency_cache.pop(project, None)
    return removed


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

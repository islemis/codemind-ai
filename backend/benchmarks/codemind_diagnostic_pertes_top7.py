"""CodeMind AI - audit des pertes de Recall entre Top 20 et Fusion Top 7.

Lancer depuis backend/benchmarks :
    python codemind_diagnostic_pertes_top7.py

Lit le dernier resultat hybride alpha=0.5, analyse seulement les questions
avec des chunks pertinents absents du Top 7, et reconstitue les rangs Jina,
Cross-Encoder et Fusion RRF. Ne modifie ni Qdrant, ni les Qrels, ni les
anciens resultats. Ecrit de NOUVEAUX rapports JSON et TXT.
"""

import argparse
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

# Permet `python nom_du_script.py` depuis le dossier backend/benchmarks.
FOLDER = Path(__file__).resolve().parent
PROJECT_ROOT = FOLDER.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue
from sentence_transformers import CrossEncoder, SentenceTransformer
from backend.local_project_service import load_local_project

COLLECTION = "codemind_code_jina"
PROJECT_PATH = "C:/Users/ASUS/Desktop/projects/AlloService/AlloService-main"
JINA_MODEL = "jinaai/jina-embeddings-v2-base-code"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
SOURCE_FOLDER = FOLDER / "results_hybride"
OUTPUT_FOLDER = FOLDER / "results_diagnostic_pertes"


def load_json(path):
    with path.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def get_source(path_arg):
    if path_arg:
        source = Path(path_arg).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Fichier resultat introuvable : {source}")
        return source
    files = list(SOURCE_FOLDER.glob("codemind_hybride_a0.5_*.json"))
    if not files:
        raise FileNotFoundError(
            "Aucun fichier codemind_hybride_a0.5_*.json dans results_hybride/. "
            "Utilise --input avec le chemin vers ton fichier JSON."
        )
    return max(files, key=lambda path: path.stat().st_mtime)


def build_document(payload):
    code = payload.get("code", "") or ""
    if not code:
        raise ValueError("Chunk sans contenu 'code' dans Qdrant")
    doc = (
        f"File: {payload.get('file', '')}\n"
        f"Symbol: {payload.get('name', '')}\n"
        f"Code:\n{code[:3000]}"
    )
    return doc, code


def main():
    parser = argparse.ArgumentParser(description="Analyser les chunks perdus du Top 20 au Top 7")
    parser.add_argument("--input", default=None, help="Resultat hybride JSON a examiner (facultatif)")
    parser.add_argument("--max-questions", type=int, default=0, help="0 = toutes les questions en echec")
    args = parser.parse_args()
    if args.max_questions < 0:
        parser.error("--max-questions doit etre positif ou 0")

    source_path = get_source(args.input)
    old = load_json(source_path)
    if "details" not in old or "summary" not in old:
        raise ValueError("Fichier inattendu : il faut le resultat du script hybride")
    alpha = float(old.get("alpha", 0.5))
    k = int(old.get("k", 7))
    candidate_k = int(old.get("candidate_k", 20))
    rrf_k = int(old.get("rrf_k", 60))
    source_collection = old.get("collection", COLLECTION)
    if not (0 <= alpha <= 1):
        raise ValueError("Alpha invalide dans le fichier source")

    question_rows = {
        q["query_id"]: q
        for q in (
            json.loads(line)
            for line in (FOLDER / "CodeMind_100_questions_benchmark.jsonl").read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        )
    }
    qrels = load_json(FOLDER / "qrels_100.json")

    # Compte precis a partir du resultat deja sauvegarde, sans recalculer de score.
    problems = []
    n_lost_top20 = 0
    n_missing_top20 = 0
    for row in old["details"]:
        qid = row["query_id"]
        relevant = {str(chunk_id) for chunk_id in qrels.get(qid, [])}
        top7 = set(row["retrieved_ids"]["fusion"])
        known_lost = set(row.get("fusion_missing_but_in_top20", []))
        # Le script source enregistre TOUS les chunks pertinents du Top 20 hors Top 7.
        missing_pool = relevant - top7 - known_lost
        n_lost_top20 += len(known_lost)
        n_missing_top20 += len(missing_pool)
        if known_lost or missing_pool:
            if qid not in question_rows:
                raise ValueError(f"Question {qid} introuvable dans le benchmark")
            problems.append({
                "query_id": qid,
                "question": question_rows[qid]["question"],
                "relevant": relevant,
                "saved_top7": list(row["retrieved_ids"]["fusion"]),
                "lost_ids": sorted(known_lost),
                "missing_pool": sorted(missing_pool),
                "old_recall": float(row["metrics"]["fusion"]["recall"]),
            })

    print("=== DIAGNOSTIC CIBLE DES PERTES TOP 7 ===")
    print("Source (lecture seule) :", source_path)
    print(f"Fusion : alpha={alpha}, K={k}, candidats={candidate_k}")
    print(f"Chunks pertinents dans Top 20, exclus du Top 7 : {n_lost_top20}")
    print(f"Chunks pertinents absents du Top 20 : {n_missing_top20}")
    print(f"Questions presentant une perte : {len(problems)}")

    if not problems:
        print("Aucune perte trouvee dans le resultat source.")
        return

    if args.max_questions:
        problems = problems[:args.max_questions]
        print(f"Mode test : analyse des {len(problems)} premieres questions en echec")

    print("\nChargement Jina et Cross-Encoder...")
    jina = SentenceTransformer(JINA_MODEL, trust_remote_code=True)
    reranker = CrossEncoder(RERANK_MODEL)
    jina.encode(["warmup"], normalize_embeddings=True)
    reranker.predict([["test question", "test document"]], show_progress_bar=False)

    client = QdrantClient(url="http://localhost:6333")
    if not client.collection_exists(source_collection):
        raise RuntimeError(f"Collection introuvable : {source_collection}")
    project = load_local_project(PROJECT_PATH)
    project_filter = Filter(
        must=[FieldCondition(key="project_path", match=MatchValue(value=project["project_path"]))]
    )

    max_tokens = getattr(reranker, "max_length", None)
    if not isinstance(max_tokens, int) or not 1 <= max_tokens <= 100000:
        max_tokens = getattr(reranker.tokenizer, "model_max_length", None)
    if not isinstance(max_tokens, int) or not 1 <= max_tokens <= 100000:
        max_tokens = None

    audited = []
    counter = Counter()
    drift_count = 0
    for index, item in enumerate(problems, 1):
        qid = item["query_id"]
        question = item["question"]
        vec = jina.encode([question], normalize_embeddings=True)[0].tolist()
        hits = client.query_points(
            collection_name=source_collection,
            query=vec,
            query_filter=project_filter,
            limit=candidate_k,
            with_payload=True,
        ).points
        ids = [str(h.id) for h in hits]
        pairs = []
        raw_codes = {}
        for h in hits:
            payload = h.payload or {}
            doc, code = build_document(payload)
            pairs.append([question, doc])
            raw_codes[str(h.id)] = code

        scores = (
            reranker.predict(pairs, batch_size=16, show_progress_bar=False)
            if pairs else []
        )
        order = sorted(range(len(hits)), key=lambda i: float(scores[i]), reverse=True)
        jina_rank = {str(h.id): rank for rank, h in enumerate(hits, 1)}
        rerank_rank = {ids[i]: rank for rank, i in enumerate(order, 1)}

        def fused_score(hid):
            return alpha / (rrf_k + jina_rank[hid]) + (1 - alpha) / (rrf_k + rerank_rank[hid])

        fused_ids = sorted(ids, key=fused_score, reverse=True)
        fusion_rank = {hid: rank for rank, hid in enumerate(fused_ids, 1)}
        top7_now = fused_ids[:k]
        match_saved = (top7_now == item["saved_top7"])
        if not match_saved:
            drift_count += 1
            print(f"  ATTENTION {qid} : classement different du fichier historique (index ou modele change ?)")

        relevant = item["relevant"]
        candidate_details = []
        by_id = {}
        for hit in hits:
            hid = str(hit.id)
            payload = hit.payload or {}
            code = raw_codes[hid]
            d = {
                "chunk_id": hid,
                "pertinent_qrels": hid in relevant,
                "file": payload.get("file", ""),
                "symbol": payload.get("name", ""),
                "jina_rank": jina_rank[hid],
                "reranker_rank": rerank_rank[hid],
                "fusion_rank": fusion_rank[hid],
                "jina_vector_score": float(hit.score) if hit.score is not None else None,
                "reranker_score": float(scores[jina_rank[hid]-1]),
                "rrf_score": fused_score(hid),
                "code_caracteres": len(code),
                "code_coupe_a_3000_caracteres": len(code) > 3000,
            }
            candidate_details.append(d)
            by_id[hid] = d

        lost_details = []
        for hid in sorted(relevant - set(top7_now)):
            if hid not in by_id:
                counter["absent_top20"] += 1
                lost_details.append({"chunk_id": hid, "reason": "absent_top20"})
                continue
            d = dict(by_id[hid])
            in_jina = d["jina_rank"] <= k
            in_rerank = d["reranker_rank"] <= k
            if in_jina and in_rerank:
                reason = "dans_top7_des_deux_mais_exclu_fusion"
            elif in_jina:
                reason = "jina_top7_mais_exclu_fusion"
            elif in_rerank:
                reason = "reranker_top7_mais_exclu_fusion"
            else:
                reason = "aucun_des_deux_top7"
            counter[reason] += 1
            d["reason"] = reason

            # Troncature token : verification diagnostic, pas preuve d'erreur.
            hit = hits[jina_rank[hid] - 1]
            doc, _ = build_document(hit.payload or {})
            try:
                tokens = reranker.tokenizer(
                    question, doc,
                    add_special_tokens=True,
                    truncation=False,
                    return_attention_mask=False,
                    return_token_type_ids=False,
                )["input_ids"]
                if tokens and isinstance(tokens[0], list):
                    tokens = tokens[0]
                d["tokens_avant_troncature"] = len(tokens)
                d["troncature_tokens_possible"] = max_tokens is not None and len(tokens) > max_tokens
            except Exception as ex:
                d["controle_tokens_indisponible"] = str(ex)
            lost_details.append(d)

        audited.append({
            "query_id": qid,
            "question": question,
            "saved_fusion_recall": item["old_recall"],
            "saved_top7_identique": match_saved,
            "new_top7_fusion": top7_now,
            "qrels_count": len(relevant),
            "relevant_lost": lost_details,
            "all_20_rankings": sorted(candidate_details, key=lambda d: d["fusion_rank"]),
        })
        print(f"[{index}/{len(problems)}] {qid}: {len(lost_details)} chunks pertinents hors Top {k}")

    report = {
        "source_read_only": str(source_path),
        "collection": source_collection,
        "alpha": alpha,
        "k": k,
        "candidate_k": candidate_k,
        "evaluated_total": len(old["details"]),
        "audited_questions": len(audited),
        "summary_from_saved_result": {
            "fusion_recall_at_7": old["summary"]["fusion"]["recall"],
            "candidate_recall_at_20": old.get("candidate_recall"),
            "relevant_lost_from_20_to_7": n_lost_top20,
            "relevant_missing_from_top20": n_missing_top20,
            "ranking_drift_questions": drift_count,
        },
        "reasons_in_recomputed_rankings": dict(counter),
        "max_reranker_tokens": max_tokens,
        "questions": audited,
    }

    lines = [
        "CODEMIND AI - DIAGNOSTIC DES PERTES TOP 7",
        f"Source (lecture seule) : {source_path}",
        f"Fusion alpha={alpha} ; K={k} ; candidats={candidate_k}",
        f"Recall@{k} historique : {old['summary']['fusion']['recall']:.4f}",
        f"Recall@{candidate_k} historique : {old.get('candidate_recall', 0):.4f}",
        f"Chunks pertinents dans Top 20 mais hors Top 7 : {n_lost_top20}",
        f"Chunks pertinents absents du Top 20 : {n_missing_top20}",
        f"Questions auditees : {len(audited)}",
        f"Classements modifies depuis l'historique : {drift_count}",
        "",
        "CAUSES DES CHUNKS PERDUS (classements recalcules) :",
    ]
    lines.extend(f"  {reason}: {count}" for reason, count in counter.most_common())
    lines.append("")
    for case in sorted(audited, key=lambda x: (x["saved_fusion_recall"], -len(x["relevant_lost"]))):
        lines.append(f"[{case['query_id']}] Recall@{k}={case['saved_fusion_recall']:.3f} | Q: {case['question']}")
        if not case["saved_top7_identique"]:
            lines.append("  ATTENTION: les Top 7 recalcules ne correspondent pas aux resultats sauvegardes !")
        for chunk in case["relevant_lost"]:
            if chunk["reason"] == "absent_top20":
                lines.append(f"  PERDU chunk={chunk['chunk_id']}: ABSENT DES 20 CANDIDATS")
            else:
                lines.append(
                    f"  PERDU {chunk['file']} :: {chunk['symbol']} | "
                    f"Jina={chunk['jina_rank']} CE={chunk['reranker_rank']} "
                    f"Fusion={chunk['fusion_rank']} | {chunk['reason']} | "
                    f"code>3000={chunk['code_coupe_a_3000_caracteres']} "
                    f"tokens>{max_tokens}={chunk.get('troncature_tokens_possible', '?')}"
                )
        lines.append("")

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for serial in range(1000):
        suffix = f"_{serial}" if serial else ""
        stem = f"codemind_audit_top7_a{alpha}_{stamp}{suffix}"
        json_path = OUTPUT_FOLDER / f"{stem}.json"
        txt_path = OUTPUT_FOLDER / f"{stem}.txt"
        if not json_path.exists() and not txt_path.exists():
            with json_path.open("x", encoding="utf-8") as jf:
                json.dump(report, jf, ensure_ascii=False, indent=2)
            with txt_path.open("x", encoding="utf-8") as tf:
                tf.write("\n".join(lines))
            break
    else:
        raise RuntimeError("Impossible de trouver un nom de fichier libre pour le rapport")

    print("\n=== CAUSES DES PERTES RECLASSEES ===")
    for reason, count in counter.most_common():
        print(f"{reason}: {count}")
    if drift_count:
        print(f"ATTENTION: {drift_count} questions avec changements de classement; comparer les index/modeles.")
    print("\nRapport lisible :", txt_path)
    print("Rapport detaille :", json_path)
    print("Aucun ancien fichier n'a ete ecrase.")


if __name__ == "__main__":
    main()

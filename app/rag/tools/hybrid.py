from __future__ import annotations

import logging
import re
from collections import defaultdict
from typing import TYPE_CHECKING

from sqlalchemy import text

from app.rag.debug import record
from app.rag.tools.embeddings import Embeddings, Reranker
from app.services.errors import ServiceError
from app.services.welfares import DB_SIDO_ALIAS, GWANGJU_DISTRICTS, SEARCH_STOPWORDS

if TYPE_CHECKING:
    from app.core.settings import Settings
    from app.db.connection import Database
    from app.schemas.intent import WelfareSlots

logger = logging.getLogger("uvicorn.error")

TABLE = "public.welfare_search_documents"
SCOPE = """
    (source = 'central' OR (
        :regional AND source = 'regional'
        AND sido = :sido AND sigungu IN (:sigungu, '')
    ))
"""
VECTOR_SEARCH = text(f"""
    SELECT id, payload, body, (embedding <=> CAST(:query_vector AS vector)) AS distance
    FROM {TABLE}
    WHERE embedding_model = :model AND embedding IS NOT NULL AND {SCOPE}
    ORDER BY embedding <=> CAST(:query_vector AS vector)
    LIMIT :candidates
""")
BM25_SEARCH = text(f"""
    SELECT id, payload, body, pdb.score(id) AS score
    FROM {TABLE}
    WHERE (title ||| :terms OR body ||| :terms) AND {SCOPE}
    ORDER BY (CASE WHEN cardinality(CAST(:title_patterns AS text[])) > 0
                   THEN regexp_replace(lower(title), '[^0-9a-z가-힣]+', '', 'g')
                        LIKE ANY(CAST(:title_patterns AS text[]))
                   ELSE FALSE END) DESC,
             pdb.score(id) DESC, id
    LIMIT :candidates
""")
BM25_AVAILABLE = text("SELECT to_regclass('public.welfare_search_bm25') IS NOT NULL")
CORPUS_DIMENSIONS = text(f"""
    SELECT vector_dims(embedding) FROM {TABLE}
    WHERE embedding_model = :model AND embedding IS NOT NULL LIMIT 1
""")
PROVINCES_FOR_DISTRICT = text(f"""
    SELECT DISTINCT sido FROM {TABLE}
    WHERE source = 'regional' AND sigungu = :district AND sido <> ''
    LIMIT 2
""")
MIN_COSINE_SIMILARITY = 0.45
TABLE_AVAILABLE = text("SELECT to_regclass(:table) IS NOT NULL")


class HybridWelfareSearch:
    def __init__(self, db: Database, settings: Settings, device: str) -> None:
        self.db = db
        self.use_bm25 = settings.rag_search_mode in ('hybrid', 'bm25')
        self.embeddings = Embeddings(settings.embedding_model, device) if settings.uses_embeddings else None
        self.reranker = (
            Reranker(settings.reranker_model, device, settings.rerank_batch_size, settings.rerank_max_length)
            if settings.reranker_model else None
        )

    def search(
        self, slots: WelfareSlots, *, query: str, limit: int, expansions: tuple[str, ...] = (),
    ) -> list[dict] | None:
        model = self.embeddings.model if self.embeddings else None
        with self.db.read() as conn:
            if not conn.scalar(TABLE_AVAILABLE, {"table": TABLE}):
                record("search_fallback", reason="corpus_unavailable")
                return None
            bm25_available = self.use_bm25 and conn.scalar(BM25_AVAILABLE)
            dimensions = conn.scalar(CORPUS_DIMENSIONS, {"model": model}) if self.embeddings else None
            if not bm25_available and not dimensions:
                record("search_fallback", reason="index_unavailable")
                return None
            province = DB_SIDO_ALIAS.get(slots.region_sido or "", slots.region_sido or "")
            district = slots.region_sigungu or ""
            if district and not province:
                matches = conn.execute(PROVINCES_FOR_DISTRICT, {"district": district}).scalars().all()
                if len(matches) == 1:
                    province = matches[0]
            regional = bool(province and district)
            if slots.region_sido == "전라남도" and district in GWANGJU_DISTRICTS:
                regional = False
            if slots.region_sido == "광주광역시" and district not in GWANGJU_DISTRICTS:
                regional = False

        program = slots.service_name or ""
        candidate_limit = max(24, limit * 8)
        params = {
            "regional": regional, "sido": province, "sigungu": district,
            "model": model, "candidates": candidate_limit,
        }
        record("search_scope", province=province, district=district, regional=regional, bm25_available=bm25_available)

        best_ranks: dict[str, dict[int, int]] = {"bm25": {}, "vector": {}}
        documents: dict[int, dict] = {}
        bodies: dict[int, str] = {}
        canonical_ids: set[int] = set()
        executed: set[str] = set()
        errors: list[ServiceError] = []
        canonical_query = query.strip()
        if not canonical_query:
            canonical_query = " ".join(part for part in (program, *slots.query_keywords) if part)
        compact_query = re.sub(r"[^0-9a-z가-힣]+", "", canonical_query.lower())
        title_terms = set()
        if not program:
            title_terms = {
                term for keyword in slots.query_keywords
                if keyword not in SEARCH_STOPWORDS
                and len(term := re.sub(r"[^0-9a-z가-힣]+", "", keyword.lower())) >= 2
                and term in compact_query
            }
        params["title_patterns"] = [f"%{term}%" for term in sorted(title_terms)]
        embedding_failed = False
        for query_index, search_query in enumerate(dict.fromkeys((canonical_query, *expansions[:2]))):
            terms = re.findall(r"[0-9A-Za-z가-힣]{2,}", " ".join([program, search_query, *slots.query_keywords]))
            terms = " ".join(list(dict.fromkeys(term for term in terms if term not in SEARCH_STOPWORDS))[:12])
            vector_query = search_query
            query_params = {**params, "terms": terms}
            if dimensions and vector_query and self.embeddings is not None:
                record("embedding_request", model=model, query=vector_query)
                try:
                    vector, = self.embeddings.embed([vector_query], query=True)
                    if len(vector) != dimensions:
                        raise ValueError("Welfare embedding dimensions changed. Rebuild the search index.")
                    query_params["query_vector"] = vector
                    record("embedding_response", model=model, dimensions=len(vector))
                except (OSError, RuntimeError, ValueError) as exc:
                    embedding_failed = True
                    logger.warning("복지 질의 임베딩 실패 error=%s", type(exc).__name__)
                    record("embedding_error", error=type(exc).__name__)

            channels = (
                ("bm25", BM25_SEARCH, bm25_available and bool(terms)),
                ("vector", VECTOR_SEARCH, "query_vector" in query_params),
            )
            for channel, statement, enabled in channels:
                if not enabled:
                    continue
                try:
                    with self.db.read() as conn:
                        if channel == "vector":
                            conn.execute(text("SET LOCAL hnsw.iterative_scan = 'strict_order'"))
                            # Use the ordered HNSW path instead of sorting the entire scope.
                            conn.execute(text("SET LOCAL enable_sort = off"))
                        rows = conn.execute(statement, query_params).all()
                except ServiceError as exc:
                    errors.append(exc)
                    record("search_channel_error", channel=channel, query_index=query_index)
                    continue
                executed.add(channel)
                candidates = []
                for row in rows:
                    candidate = {"id": row.id, "serv_id": row.payload["serv_id"], "title": row.payload["serv_nm"]}
                    if channel == "vector":
                        similarity = 1 - row.distance
                        candidate.update(similarity=similarity, accepted=similarity >= MIN_COSINE_SIMILARITY)
                    else:
                        candidate["score"] = row.score
                    candidates.append(candidate)
                record(
                    f"{channel}_search", executed=True, sql=str(statement), query_index=query_index,
                    query=terms if channel == "bm25" else vector_query, limit=candidate_limit, candidates=candidates,
                    **({"min_similarity": MIN_COSINE_SIMILARITY} if channel == "vector" else {}),
                )
                accepted = (
                    (row for row in rows if 1 - row.distance >= MIN_COSINE_SIMILARITY)
                    if channel == "vector" else rows
                )
                ranks = best_ranks[channel]
                for rank, row in enumerate(accepted, 1):
                    ranks[row.id] = min(rank, ranks.get(row.id, rank))
                    documents[row.id] = row.payload
                    bodies[row.id] = row.body
                    if query_index == 0:
                        canonical_ids.add(row.id)

        if not executed:
            if errors:
                raise errors[0]
            if embedding_failed:
                record("search_fallback", reason="query_embedding_failed")
                return None
        scores: defaultdict[int, float] = defaultdict(float)
        for ranks in best_ranks.values():
            for doc_id, rank in ranks.items():
                scores[doc_id] += 1 / (60 + rank)

        program_terms = [
            re.sub(r"[^0-9a-z가-힣]+", "", part.lower())
            for part in re.split(r"[·/]", program)
        ]
        program_terms = [term for term in program_terms if len(term) >= 2]
        matched = {}
        keyword_matches = {}
        for doc_id, document in documents.items():
            title = re.sub(r"[^0-9a-z가-힣]+", "", document["serv_nm"].lower())
            matched[doc_id] = max(
                (2 if title == term else int(term in title) for term in program_terms),
                default=0,
            )
            keyword_matches[doc_id] = sum(term in title for term in title_terms)

        matching_ids = [doc_id for doc_id in documents if matched[doc_id]]
        eligible = matching_ids or list(documents)
        ranked = sorted(eligible, key=lambda doc_id: (
            -matched[doc_id], -keyword_matches[doc_id], -scores[doc_id], doc_id not in canonical_ids, doc_id,
        ))
        if self.reranker and canonical_query and ranked:
            candidates = ranked[:candidate_limit]
            try:
                relevance = dict(zip(
                    candidates, self.reranker.score(canonical_query, [bodies[doc_id] for doc_id in candidates]),
                    strict=True,
                ))
                ranked = sorted(candidates, key=lambda doc_id: (
                    -matched[doc_id], -keyword_matches[doc_id], -relevance[doc_id],
                ))
                record("rerank", model=self.reranker.model, candidates=len(candidates))
            except (OSError, RuntimeError, ValueError) as exc:
                logger.warning("복지 재정렬 실패 error=%s", type(exc).__name__)
                record("rerank_error", error=type(exc).__name__)

        selected = ranked[:limit]
        if matching_ids:
            # 한 제도군에서 중앙 기준과 지역 추가 지원이 함께 검색된 경우 중앙이 먼저다.
            selected.sort(key=lambda doc_id: documents[doc_id]["source"] != "중앙부처")
        method = "hybrid" if len(executed) == 2 else next(iter(executed), "vector")
        record("rank_fusion", method="rrf", k=60, ranked=[
            {"id": doc_id, "serv_id": documents[doc_id]["serv_id"], "score": scores[doc_id],
             "program_match": matched[doc_id], "title_keyword_matches": keyword_matches[doc_id]}
            for doc_id in ranked
        ], selected=selected)
        return [{**documents[doc_id], "retrieval": method} for doc_id in selected]

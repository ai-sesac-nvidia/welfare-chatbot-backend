from __future__ import annotations

import logging
import re
from collections import defaultdict
from typing import TYPE_CHECKING

import httpx
from sqlalchemy import text

from app.rag.debug import record
from app.rag.tools.embeddings import MODEL, embed
from app.services.welfares import DB_SIDO_ALIAS, GWANGJU_DISTRICTS, SEARCH_STOPWORDS

if TYPE_CHECKING:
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
    SELECT id, payload, (embedding <=> CAST(:query_vector AS vector)) AS distance
    FROM {TABLE}
    WHERE embedding_model = :model AND {SCOPE}
    ORDER BY embedding <=> CAST(:query_vector AS vector)
    LIMIT :candidates
""")
BM25_SEARCH = text(f"""
    SELECT id, payload, pdb.score(id) AS score
    FROM {TABLE}
    WHERE (title ||| :terms OR body ||| :terms) AND {SCOPE}
    ORDER BY pdb.score(id) DESC, id
    LIMIT :candidates
""")
BM25_AVAILABLE = text("SELECT to_regclass('public.welfare_search_bm25') IS NOT NULL")
CORPUS_AVAILABLE = text(f"""
    SELECT EXISTS (SELECT 1 FROM {TABLE} WHERE embedding_model = :model LIMIT 1)
""")
PROVINCES_FOR_DISTRICT = text(f"""
    SELECT DISTINCT sido FROM {TABLE}
    WHERE source = 'regional' AND sigungu = :district AND sido <> ''
    LIMIT 2
""")
MIN_COSINE_SIMILARITY = 0.45


class HybridWelfareSearch:
    def __init__(self, db: Database, ollama_url: str, timeout: float = 10.0) -> None:
        self.db = db
        self.ollama_url = ollama_url
        self.timeout = min(timeout, 10.0)

    def search(self, slots: WelfareSlots, *, query: str, limit: int) -> list[dict] | None:
        with self.db.read() as conn:
            exists = conn.scalar(text("SELECT to_regclass(:table) IS NOT NULL"), {"table": TABLE})
            if not exists or not conn.scalar(CORPUS_AVAILABLE, {"model": MODEL}):
                record("search_fallback", reason="corpus_unavailable")
                return None
            bm25_available = conn.scalar(BM25_AVAILABLE)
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
        terms = re.findall(r"[0-9A-Za-z가-힣]{2,}", " ".join([program, *slots.query_keywords, query]))
        terms = list(dict.fromkeys(term for term in terms if term not in SEARCH_STOPWORDS))
        if not terms:
            return []
        params = {
            "regional": regional, "sido": province, "sigungu": district,
            "terms": " ".join(terms[:12]), "model": MODEL, "candidates": max(24, limit * 8),
        }

        record("search_scope", province=province, district=district, regional=regional, bm25_available=bm25_available)
        vector_query = " ".join(part for part in (program, query) if part)
        record("embedding_request", model=MODEL, query=vector_query)
        vector_rows = []
        with httpx.Client(timeout=self.timeout) as client:
            try:
                vector, = embed(client, self.ollama_url, [vector_query])
                params["query_vector"] = vector
                record("embedding_response", model=MODEL, dimensions=len(vector))
            except (httpx.HTTPError, RuntimeError, KeyError, ValueError) as exc:
                logger.warning("복지 질의 임베딩 실패 error=%s", type(exc).__name__)
                record("embedding_error", error=type(exc).__name__)
                if not bm25_available:
                    return None

        with self.db.read() as conn:
            lexical_rows = conn.execute(BM25_SEARCH, params).all() if bm25_available else []
            if "query_vector" in params:
                conn.execute(text("SET LOCAL hnsw.iterative_scan = 'strict_order'"))
                # Use the ordered HNSW path instead of fetching and sorting the entire scope.
                conn.execute(text("SET LOCAL enable_sort = off"))
                vector_rows = conn.execute(VECTOR_SEARCH, params).all()

        record("bm25_search", executed=bool(bm25_available), sql=str(BM25_SEARCH),
               query=params["terms"], limit=params["candidates"], candidates=[
            {"id": row.id, "serv_id": row.payload["serv_id"], "title": row.payload["serv_nm"], "score": row.score}
            for row in lexical_rows
        ])
        record("vector_search", executed="query_vector" in params, sql=str(VECTOR_SEARCH),
               limit=params["candidates"], min_similarity=MIN_COSINE_SIMILARITY, candidates=[
            {"id": row.id, "serv_id": row.payload["serv_id"], "title": row.payload["serv_nm"],
             "similarity": 1 - row.distance, "accepted": 1 - row.distance >= MIN_COSINE_SIMILARITY}
            for row in vector_rows
        ])

        scores: defaultdict[int, float] = defaultdict(float)
        documents: dict[int, dict] = {}
        filtered_vectors = [row for row in vector_rows if 1 - row.distance >= MIN_COSINE_SIMILARITY]
        for rows in (lexical_rows, filtered_vectors):
            for rank, row in enumerate(rows, 1):
                scores[row.id] += 1 / (60 + rank)
                documents[row.id] = row.payload

        program_terms = [
            re.sub(r"[^0-9a-z가-힣]+", "", part.lower())
            for part in re.split(r"[·/]", program)
        ]
        program_terms = [term for term in program_terms if len(term) >= 2]
        matched = {}
        for doc_id, document in documents.items():
            title = re.sub(r"[^0-9a-z가-힣]+", "", document["serv_nm"].lower())
            matched[doc_id] = max(
                (2 if title == term else int(term in title) for term in program_terms),
                default=0,
            )

        matching_ids = [doc_id for doc_id in documents if matched[doc_id]]
        eligible = matching_ids or list(documents)
        ranked = sorted(eligible, key=lambda doc_id: (-matched[doc_id], -scores[doc_id], doc_id))
        selected = ranked[:limit]
        if matching_ids:
            # 한 제도군에서 중앙 기준과 지역 추가 지원이 함께 검색된 경우 중앙이 먼저다.
            selected.sort(key=lambda doc_id: documents[doc_id]["source"] != "중앙부처")
        method = "vector"
        if bm25_available:
            method = "hybrid" if "query_vector" in params else "bm25"
        record("rank_fusion", method="rrf", k=60, ranked=[
            {"id": doc_id, "serv_id": documents[doc_id]["serv_id"], "score": scores[doc_id],
             "program_match": matched[doc_id]}
            for doc_id in ranked
        ], selected=selected)
        return [{**documents[doc_id], "retrieval": method} for doc_id in selected]

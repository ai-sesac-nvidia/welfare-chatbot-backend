CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS public.welfare_search_documents (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source text NOT NULL CHECK (source IN ('central', 'regional')),
    serv_id text NOT NULL,
    title text NOT NULL,
    sido text NOT NULL,
    sigungu text NOT NULL,
    body text NOT NULL,
    payload jsonb NOT NULL,
    embedding_model text NOT NULL,
    embedding vector(1024) NOT NULL,
    UNIQUE (source, serv_id, sido, sigungu)
);

CREATE INDEX IF NOT EXISTS welfare_search_hnsw
ON public.welfare_search_documents USING hnsw (embedding vector_cosine_ops);

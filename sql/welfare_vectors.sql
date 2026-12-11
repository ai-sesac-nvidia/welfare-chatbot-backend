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
    embedding_model text,
    embedding vector,
    UNIQUE (source, serv_id, sido, sigungu)
);

CREATE EXTENSION IF NOT EXISTS pg_search;

CREATE INDEX IF NOT EXISTS welfare_search_bm25
ON public.welfare_search_documents
USING bm25 (id, (title::pdb.ngram(2, 2)), (body::pdb.ngram(2, 2)), source, sido, sigungu)
WITH (key_field = 'id');

CREATE TABLE IF NOT EXISTS public.welfare_bm25_state (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    generation uuid NOT NULL,
    fingerprint text NOT NULL
);

-- sql/002_embedding_model.sql: the model that made each stored revision vector.
-- Run as the migration role (the table owner), after 001. Running it twice raises no error.
--
-- A vector is only comparable with vectors of its own model. Keeping the model next to each vector lets search
-- compare like with like and lets the startup check refuse a server whose configured model differs from the stored
-- ones. It is also where a later model change can find the rows to embed again.
--
-- It assumes no revision has a vector yet, as after 001 alone: with one, ADD CONSTRAINT fails, and the vectors must
-- be cleared or given their model first. apply_migrations runs every file in one transaction, so the failure rolls
-- back ADD COLUMN too; run by hand with psql, ADD COLUMN stays applied.
ALTER TABLE knowledge_revisions ADD COLUMN IF NOT EXISTS emb_model text CHECK (emb_model <> '');

DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_constraint
    WHERE conrelid = 'knowledge_revisions'::regclass AND conname = 'knowledge_revisions_emb_model_chk'
  ) THEN
    ALTER TABLE knowledge_revisions ADD CONSTRAINT knowledge_revisions_emb_model_chk
      CHECK ((emb IS NULL) = (emb_model IS NULL));
  END IF;
END $$;

-- sql/003_change_set_reasons.sql: every reason a change set waits for, and the index a record's change sets are
-- found by.
-- Run as the migration role (the table owner), after 001. Running it twice raises no error.
--
-- pending_reason is the one reason a change set is listed under. reasons holds every reason it waits for, that one
-- first, so that an answer built from the row lists them all, and a later change set of the same record leaves the
-- reasons of an earlier one as they were.
--
-- Every writer of change_sets keeps the two together, or the check below refuses the row: an insert that gives a
-- pending_reason gives reasons that start with it, and an update that clears pending_reason empties reasons.
ALTER TABLE change_sets ADD COLUMN IF NOT EXISTS reasons text[] NOT NULL DEFAULT '{}';

-- A change set stored before the column existed waits for the one reason it is listed under.
UPDATE change_sets SET reasons = ARRAY[pending_reason] WHERE pending_reason IS NOT NULL AND reasons = '{}';

-- reasons holds the words pending_reason may hold, and starts with pending_reason; a change set listed under no
-- reason has none.
DO $$
BEGIN
  IF NOT EXISTS (
    SELECT 1 FROM pg_constraint
    WHERE conrelid = 'change_sets'::regclass AND conname = 'change_sets_reasons_chk'
  ) THEN
    ALTER TABLE change_sets ADD CONSTRAINT change_sets_reasons_chk CHECK (
      reasons <@ ARRAY[
        'gate_failed', 'reconfirm_superseded', 'core_requires_human', 'contradict', 'deleted_verdict',
        'value_change_gate', 'auto_mode_off', 'shared_scope', 'below_threshold', 'judge_inconsistent'
      ]::text[]
      AND array_position(reasons, NULL) IS NULL
      AND (
        (pending_reason IS NULL AND reasons = '{}')
        OR (pending_reason IS NOT NULL AND reasons[1] IS NOT DISTINCT FROM pending_reason)
      )
    );
  END IF;
END $$;

-- The change sets of one record, newest first: the closed one that a new proposal follows, and whether a record
-- ended with a proposal. change_sets_one_open_judged_per_record holds only the one that waits.
CREATE INDEX IF NOT EXISTS change_sets_record_idx ON change_sets (record_id, change_set_id DESC);

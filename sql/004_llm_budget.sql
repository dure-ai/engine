-- sql/004_llm_budget.sql: what the LLM cost cap counts, shared by every process that calls the provider with one key.
-- Run as the migration role (the table owner), after 001, which creates dure_app. Running it twice raises no error.
--
-- The cap covers one UTC day of one API key. A row names the key by its SHA-256, never by the key itself. No row belongs
-- to an org: the cap is the deployment's, over all orgs together. llm_usage_ledger stays the record of each call; these
-- tables only decide whether the next call may be sent.

-- What the calls of one key have cost on one UTC day. A row is written when the day's first call ends, and is kept.
CREATE TABLE IF NOT EXISTS llm_budget_spent (
  key_digest bytea   NOT NULL CHECK (octet_length(key_digest) = 32),
  utc_day    date    NOT NULL,
  -- Unrounded: one embedding call can cost less than a millionth of a dollar. NaN sorts above Infinity, so the upper
  -- bound refuses both.
  spent_usd  numeric NOT NULL CHECK (spent_usd >= 0 AND spent_usd < 'Infinity'),
  PRIMARY KEY (key_digest, utc_day)
);

-- What each call in flight may still cost. Its row goes when the call ends. One left by a process that died stops
-- counting at expires_at, and the key's next call removes it.
CREATE TABLE IF NOT EXISTS llm_budget_holds (
  hold_id      uuid        PRIMARY KEY,
  key_digest   bytea       NOT NULL CHECK (octet_length(key_digest) = 32),
  utc_day      date        NOT NULL,  -- the day the call is counted on, also when it ends after midnight
  estimate_usd numeric     NOT NULL CHECK (estimate_usd >= 0 AND estimate_usd < 'Infinity'),
  expires_at   timestamptz NOT NULL
);

-- Said here as well as by the default privileges of 001, which cover only the tables of the role that ran it: without
-- access to these tables, every model call is refused.
GRANT SELECT, INSERT, UPDATE, DELETE ON llm_budget_spent, llm_budget_holds TO dure_app;

-- sql/001_init_v0_1.sql 1부: 12.2 스키마
-- 마이그레이션 롤(테이블 소유자)로 실행한다. 두 번 실행해도 오류가 없다.
CREATE EXTENSION IF NOT EXISTS vector;

-- 1. 앱 전용 롤. 비밀번호는 이 파일에 두지 않는다.
--    배포 스크립트가 비밀 저장소 값으로 ALTER ROLE dure_app PASSWORD ... 를 따로 실행한다.
DO $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'dure_app') THEN
    CREATE ROLE dure_app LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOBYPASSRLS;
  END IF;
END $$;

-- 2. 주체 등록부 (6.2, 8.3). 첫 admin 행은 마이그레이션 롤이 시드로 넣는다.
CREATE TABLE IF NOT EXISTS principals (
  org_id             text NOT NULL CHECK (org_id <> ''),
  principal_id       text NOT NULL CHECK (principal_id <> ''),
  team_id            text NOT NULL CHECK (team_id <> ''),
  role               text NOT NULL CHECK (role IN ('member', 'reviewer', 'admin')),
  is_external_author boolean NOT NULL DEFAULT false,
  canon_accounts     jsonb NOT NULL DEFAULT '[]'::jsonb,
  created_at         timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (org_id, principal_id)
);

-- 2a. 정적 토큰. 평문은 저장하지 않고 SHA-256 해시만 둔다.
CREATE TABLE IF NOT EXISTS api_tokens (
  token_id           text PRIMARY KEY,
  token_hash         bytea NOT NULL UNIQUE,
  org_id             text NOT NULL CHECK (org_id <> ''),
  principal_id       text NOT NULL CHECK (principal_id <> ''),
  kind               text NOT NULL CHECK (kind IN ('agent', 'human', 'ci')),
  scopes             text[] NOT NULL CHECK (cardinality(scopes) > 0),
  expires_at         timestamptz,
  revoked_at         timestamptz,
  last_used_at       timestamptz,
  created_by         text NOT NULL,
  created_at         timestamptz NOT NULL DEFAULT now(),
  FOREIGN KEY (org_id, principal_id) REFERENCES principals(org_id, principal_id)
);
CREATE INDEX IF NOT EXISTS api_tokens_principal_idx ON api_tokens(org_id, principal_id);

-- 3. 범위 정책 (6.2). 조직 기본값 + 팀 덮어쓰기. personal은 조직 기본값을 따르므로 행을 두지 않는다.
--    코어 칸(is_core_default, core_doc_globs)은 0.1에서 마이그레이션 시드로만 바꾼다.
CREATE TABLE IF NOT EXISTS scope_policies (
  org_id                       text NOT NULL CHECK (org_id <> ''),
  scope_type                   text NOT NULL CHECK (scope_type IN ('team', 'org')),
  owner_id                     text NOT NULL CHECK (owner_id <> ''),
  auto_approve_enabled         boolean NOT NULL DEFAULT false,
  -- [선택] (12-10 진수님) 임계값은 admin이 고른다. 기본값이 없다(NULL = 정하지 않음).
  confidence_threshold         numeric(4,3)
                               CHECK (confidence_threshold >= 0.000 AND confidence_threshold <= 1.000),
  require_human_on_contradict  boolean NOT NULL DEFAULT true,
  require_human_on_shared_scope boolean NOT NULL DEFAULT true,  -- team·org 제안은 사람 결정(6.2)
  require_human_on_value_change boolean NOT NULL DEFAULT true,  -- 숫자·날짜·부정·예외가 바뀐 갱신은 사람 결정(6.2)
  allow_self_approve           boolean NOT NULL DEFAULT false,
  is_core_default              boolean NOT NULL DEFAULT false,
  core_doc_globs               text[] NOT NULL DEFAULT '{}',
  policy_version               bigint NOT NULL DEFAULT 1 CHECK (policy_version >= 1),
  updated_by                   text NOT NULL,
  updated_at                   timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (org_id, scope_type, owner_id),
  CHECK ((scope_type = 'org' AND owner_id = '*') OR (scope_type = 'team' AND owner_id <> '*')),
  -- 임계값 없이 자동 모드를 켤 수 없다(13.2 POLICY_THRESHOLD_REQUIRED).
  CHECK (NOT auto_approve_enabled OR confidence_threshold IS NOT NULL)
);

-- 바뀔 때마다 정책 버전을 올린다(6.2). 앱이 값을 넣지 않아도 DB가 올린다.
CREATE OR REPLACE FUNCTION bump_policy_version() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  NEW.policy_version := OLD.policy_version + 1;
  NEW.updated_at := now();
  RETURN NEW;
END $$;
CREATE OR REPLACE TRIGGER scope_policies_bump_version
  BEFORE UPDATE ON scope_policies
  FOR EACH ROW EXECUTE FUNCTION bump_policy_version();

-- 4. 정본 포트 주기 대조용 불투명 커서 (5.6 P2). E14 [후순위]가 쓴다.
CREATE TABLE IF NOT EXISTS canon_cursors (
  org_id        text NOT NULL CHECK (org_id <> ''),
  source_id     text NOT NULL CHECK (source_id <> ''),
  scope_type    text NOT NULL CHECK (scope_type IN ('personal', 'team', 'org')),
  owner_id      text NOT NULL CHECK (owner_id <> ''),
  opaque_cursor text NOT NULL,
  updated_at    timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (org_id, source_id)
);

-- 5. 원본 로그 (5.1: 추가 전용 메타데이터, 본문 없음)
CREATE TABLE IF NOT EXISTS raw_records (
  record_id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  org_id              text NOT NULL CHECK (org_id <> ''),
  scope_type          text NOT NULL CHECK (scope_type IN ('personal', 'team', 'org')),
  owner_id            text NOT NULL CHECK (owner_id <> ''),
  source_kind         text NOT NULL CHECK (source_kind IN ('mcp_record', 'canon_doc', 'pr_body', 'feedback')),
  external_doc_id     text,
  canon_doc_path      text,
  canon_rev_id        text,
  author_principal_id text,
  raw_author_account  text,
  content_hmac        bytea NOT NULL,
  hmac_key_id         text NOT NULL,
  ingest_status       text NOT NULL DEFAULT 'collected'
                      CHECK (ingest_status IN ('collected', 'judging_pending', 'judged', 'discarded', 'tombstoned')),
  retry_count         integer NOT NULL DEFAULT 0 CHECK (retry_count >= 0),
  next_retry_at       timestamptz,
  last_error_code     text,
  tombstoned_at       timestamptz,
  tombstoned_by       text,
  tombstone_reason    text CHECK (tombstone_reason IS NULL OR tombstone_reason IN (
                        'pii_request', 'secret_leak', 'legal_hold_purge', 'admin_purge'
                      )),
  provenance          jsonb NOT NULL DEFAULT '{}'::jsonb,
  created_at          timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS raw_records_scope_hmac_idx
  ON raw_records (org_id, scope_type, owner_id, content_hmac);
-- 같은 범위·원문 중복 기록은 앱 advisory lock(keyed org/scope/owner/HMAC) 안에서 확인·생성한다.
CREATE INDEX IF NOT EXISTS raw_records_retry_idx
  ON raw_records (org_id, next_retry_at)
  WHERE ingest_status = 'judging_pending';
CREATE INDEX IF NOT EXISTS raw_records_canon_doc_idx
  ON raw_records (org_id, canon_doc_path, created_at DESC)
  WHERE canon_doc_path IS NOT NULL;

-- 6. 원본 본문 (5.1: 삭제 때 물리 DELETE 대상)
CREATE TABLE IF NOT EXISTS record_blobs (
  record_id  bigint PRIMARY KEY REFERENCES raw_records(record_id) ON DELETE CASCADE,
  org_id     text NOT NULL CHECK (org_id <> ''),
  scope_type text NOT NULL CHECK (scope_type IN ('personal', 'team', 'org')),
  owner_id   text NOT NULL CHECK (owner_id <> ''),
  raw_text   text NOT NULL
);

-- 7. 후보 (6.1: 인용 글자 대조를 통과한 후보만 저장). 위치는 엔진이 원문에서 찾은 값이다.
CREATE TABLE IF NOT EXISTS candidate_claims (
  claim_id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  record_id         bigint NOT NULL REFERENCES raw_records(record_id) ON DELETE CASCADE,
  org_id            text NOT NULL CHECK (org_id <> ''),
  scope_type        text NOT NULL CHECK (scope_type IN ('personal', 'team', 'org')),
  owner_id          text NOT NULL CHECK (owner_id <> ''),
  claim_text        text NOT NULL,
  quote_text        text NOT NULL,
  quote_norm_hmac   bytea NOT NULL,
  hmac_key_id       text NOT NULL,
  quote_start       integer NOT NULL CHECK (quote_start >= 0),
  quote_end         integer NOT NULL CHECK (quote_end > quote_start),
  conditions        jsonb NOT NULL DEFAULT '[]'::jsonb CHECK (jsonb_typeof(conditions) = 'array'),
  is_core           boolean NOT NULL DEFAULT false,
  extractor_version text NOT NULL,
  created_at        timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS candidate_claims_record_idx ON candidate_claims (record_id);

-- 8. 버전 로그 (5.2). 순번은 조직마다 하나다. dure_app에 UPDATE·DELETE 권한이 없어 추가만 된다(12.2 15절).
--    change_set_id는 FK 없이 id만 둔다. 삭제로 제안 행이 지워져도 버전 로그는 남는다.
CREATE TABLE IF NOT EXISTS releases (
  release_id        bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  org_id            text NOT NULL CHECK (org_id <> ''),
  release_seq       bigint NOT NULL CHECK (release_seq >= 0),
  parent_release_id bigint REFERENCES releases(release_id),
  change_set_id     bigint,
  release_action    text NOT NULL CHECK (release_action IN (
                      'init', 'confirm', 'retract', 'unhold', 'hold', 'delete'
                    )),
  decided_by        text NOT NULL,          -- 사람 주체 id, 또는 엔진이면 'engine'
  created_at        timestamptz NOT NULL DEFAULT now(),
  UNIQUE (org_id, release_seq),
  CHECK ((release_action = 'init') = (parent_release_id IS NULL)),
  CHECK (release_action <> 'confirm' OR change_set_id IS NOT NULL)
);

CREATE TABLE IF NOT EXISTS release_pointers (
  org_id             text PRIMARY KEY CHECK (org_id <> ''),
  current_release_id bigint NOT NULL REFERENCES releases(release_id),
  updated_at         timestamptz NOT NULL DEFAULT now()
);

-- 9. 변경 제안 (6.0). items에는 다른 리비전의 본문을 복사하지 않는다. target_revision_id만 둔다.
--    대조표의 기존 인용은 응답을 만들 때 knowledge_revisions에서 읽는다(14.1 잔존 0을 지키기 위해).
--    items 원소(claim_id 오름차순): {claim_id, claim_text, quote_text, conditions, verdict, confidence,
--    inconsistency, target_revision_id}. conditions는 [{key, value, quote_text}]. target_quote_text는 저장하지 않는다(E03·E04 공통).
CREATE TABLE IF NOT EXISTS change_sets (
  change_set_id              bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  record_id                  bigint NOT NULL REFERENCES raw_records(record_id) ON DELETE CASCADE,
  org_id                     text NOT NULL CHECK (org_id <> ''),
  scope_type                 text NOT NULL CHECK (scope_type IN ('personal', 'team', 'org')),
  owner_id                   text NOT NULL CHECK (owner_id <> ''),
  base_release_id            bigint NOT NULL REFERENCES releases(release_id),
  read_revision_ids          bigint[] NOT NULL DEFAULT '{}',
  touched_revision_ids       bigint[] NOT NULL DEFAULT '{}',
  items                      jsonb NOT NULL CHECK (jsonb_typeof(items) = 'array'),
  unclaimed_sentences        jsonb NOT NULL DEFAULT '[]'::jsonb,
  primary_verdict            text NOT NULL CHECK (primary_verdict IN ('same', 'update', 'contradict', 'new', 'deleted')),
  verbalized_confidence      numeric(4,3) NOT NULL CHECK (verbalized_confidence BETWEEN 0 AND 1),
  effective_confidence       numeric(4,3) NOT NULL CHECK (effective_confidence BETWEEN 0 AND 1),
  confidence_formula_version text NOT NULL CHECK (confidence_formula_version <> ''),
  judge_version              text NOT NULL CHECK (judge_version <> ''),
  diff_hmac                  bytea NOT NULL,
  author_unverified          boolean NOT NULL DEFAULT false,
  pending_reason             text CHECK (pending_reason IS NULL OR pending_reason IN (
                               'author_unverified', 'gate_failed', 'reconfirm_superseded', 'core_requires_human',
                               'contradict', 'deleted_verdict', 'value_change_gate', 'auto_mode_off', 'shared_scope',
                               'below_threshold', 'judge_inconsistent'
                             )),
  status                     text NOT NULL DEFAULT 'pending'
                             CHECK (status IN ('pending', 'approved', 'rejected', 'edit_requested', 'stale', 'conflict')),
  previous_change_set_id     bigint REFERENCES change_sets(change_set_id) ON DELETE SET NULL,
  decided_by                 text,
  decision_reason_code       text,
  decision_note              text CHECK (decision_note IS NULL OR char_length(decision_note) <= 200),
  decided_at                 timestamptz,
  created_at                 timestamptz NOT NULL DEFAULT now(),
  CHECK (status <> 'pending' OR pending_reason IS NOT NULL)
);

CREATE INDEX IF NOT EXISTS change_sets_pending_queue_idx
  ON change_sets (org_id, scope_type, owner_id, created_at ASC)
  WHERE status = 'pending';
-- 한 원본의 열린 pending 판정 제안(재확정 제안 제외)은 하나다. 종결 뒤 재판정은 previous_change_set_id로 잇는다.
CREATE UNIQUE INDEX IF NOT EXISTS change_sets_one_open_judged_per_record
  ON change_sets (record_id) WHERE status = 'pending' AND judge_version <> 'reconfirm-v0';
-- 같은 원본의 종결 제안은 보존한다. 재확정 제안(judge_version = 'reconfirm-v0')은 원본당 여럿 열릴 수 있다.
-- change_sets에 대상 리비전 칸이 없으므로 재확정 제안끼리의 중복은 앱이 items의 target_revision_id로 막는다(13.3).
CREATE INDEX IF NOT EXISTS change_sets_touched_gin_idx
  ON change_sets USING gin (touched_revision_ids)
  WHERE status IN ('pending', 'stale', 'conflict');

-- 10. 확정 기록 (8.2). 감사 칸은 모두 NOT NULL이다. 비면 확정하지 않는다(AC-19).
--     decision_mode 값은 Part 1 8.2 그대로 auto / human. method는 auto / decide / import(6.7).
CREATE TABLE IF NOT EXISTS decision_records (
  release_id                 bigint PRIMARY KEY REFERENCES releases(release_id),
  org_id                     text NOT NULL CHECK (org_id <> ''),
  scope_type                 text NOT NULL CHECK (scope_type IN ('personal', 'team', 'org')),
  owner_id                   text NOT NULL CHECK (owner_id <> ''),
  change_set_id              bigint NOT NULL,           -- FK 없음: 제안 행이 삭제돼도 감사 id는 남는다
  decision_mode              text NOT NULL CHECK (decision_mode IN ('auto', 'human')),
  method                     text NOT NULL CHECK (method IN ('auto', 'decide', 'import')),
  decided_by                 text NOT NULL,             -- human: 검증된 CallerPrincipal, auto: 'engine'
  policy_version             bigint NOT NULL CHECK (policy_version >= 1),
  policy_updated_by          text NOT NULL,             -- 그 정책을 마지막으로 바꾼 admin
  policy_snapshot            jsonb NOT NULL,
  judgment                   jsonb NOT NULL,
  gates                      jsonb NOT NULL,
  confidence_snapshot        numeric(4,3) NOT NULL CHECK (confidence_snapshot BETWEEN 0 AND 1),
  threshold_snapshot         numeric(4,3) CHECK (threshold_snapshot BETWEEN 0 AND 1),  -- 임계값을 정하지 않은 정책이면 NULL
  auto_mode_snapshot         boolean NOT NULL,
  confidence_formula_version text NOT NULL CHECK (confidence_formula_version <> ''),
  judge_version              text NOT NULL CHECK (judge_version <> ''),
  diff_hmac                  bytea NOT NULL,
  evidence                   jsonb NOT NULL DEFAULT '{}'::jsonb,
  provenance                 jsonb NOT NULL DEFAULT '{}'::jsonb,
  quote_refs                 jsonb NOT NULL DEFAULT '[]'::jsonb,   -- 위치만. 인용 본문은 넣지 않는다
  created_at                 timestamptz NOT NULL DEFAULT now(),
  CHECK ((decision_mode = 'auto') = (method = 'auto')),
  CHECK (decision_mode <> 'auto' OR decided_by = 'engine'),
  CHECK (decision_mode <> 'auto' OR (auto_mode_snapshot AND threshold_snapshot IS NOT NULL
                                     AND confidence_snapshot >= threshold_snapshot)),
  CHECK (policy_snapshot ?& ARRAY['auto_approve_enabled', 'confidence_threshold',
                                  'require_human_on_contradict', 'require_human_on_shared_scope',
                                  'require_human_on_value_change', 'allow_self_approve', 'policy_version']),
  CHECK (judgment ?& ARRAY['verdicts', 'effective_confidence', 'confidence_formula_version',
                           'model_id', 'prompt_id']),
  CHECK (gates ?& ARRAY['quote_match', 'conditions_preserved', 'scope_write_allowed', 'author_verified',
                        'values_unchanged']),
  -- 인용 불일치와 작성자 미확인은 사람도 확정하지 못한다(6.1, 6.2 닫힌 실패).
  CHECK (gates->>'quote_match' = 'true' AND gates->>'author_verified' = 'true'),
  -- 자동 확정은 기본 관문 넷과, 켜져 있으면 값 보존 관문을 통과해야 한다(6.2 조건 2).
  CHECK (decision_mode <> 'auto' OR gates @> '{"conditions_preserved": true, "scope_write_allowed": true}'::jsonb),
  -- 공유 범위·값 변경 토글이 켜져 있으면 자동 확정하지 않는다(6.2 조건 1·2).
  CHECK (decision_mode <> 'auto' OR scope_type = 'personal'
         OR (policy_snapshot->>'require_human_on_shared_scope') = 'false'),
  CHECK (decision_mode <> 'auto' OR (policy_snapshot->>'require_human_on_value_change') = 'false'
         OR gates->>'values_unchanged' = 'true')
);

-- confirm release는 같은 트랜잭션 안에 확정 기록이 있어야 커밋된다.
CREATE OR REPLACE FUNCTION require_decision_record() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  IF NOT EXISTS (SELECT 1 FROM decision_records d WHERE d.release_id = NEW.release_id) THEN
    RAISE EXCEPTION 'confirm release % has no decision record (AC-19)', NEW.release_id
      USING ERRCODE = '23514';
  END IF;
  RETURN NULL;
END $$;
DROP TRIGGER IF EXISTS releases_confirm_needs_record ON releases;
CREATE CONSTRAINT TRIGGER releases_confirm_needs_record
  AFTER INSERT ON releases DEFERRABLE INITIALLY DEFERRED
  FOR EACH ROW WHEN (NEW.release_action = 'confirm')
  EXECUTE FUNCTION require_decision_record();

-- 11. 거부된 결정 시도와 admin 검토 사용의 감사 로그 (8.2, 9장, AC-07). 거부된 트랜잭션은 롤백되므로
--     엔진이 롤백 직후 별도의 짧은 트랜잭션으로 쓴다(낡음은 stale 전환을 먼저 커밋한다, 13.3). 대상 본문은 넣지 않는다.
--     admin_review_used: admin 검토로 범위 밖을 연 호출(memory_pending 범위 밖 조회처럼 성공한 읽기 포함).
--     범위 밖으로 연 대상마다 한 행, error_code는 'NONE'이다.
--     actor_role 'unregistered'는 api_tokens→principals FK가 막으므로 방어용이다.
--     대상 id가 없는 호출(memory_recall·memory_pending, 입구에서 거부된 memory_record 등)은
--     target_kind = 'query', target_id = '-'로 적는다.
CREATE TABLE IF NOT EXISTS decision_audit_log (
  audit_id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  org_id             text NOT NULL CHECK (org_id <> ''),
  actor_principal_id text NOT NULL CHECK (actor_principal_id <> ''),
             actor_role         text NOT NULL CHECK (actor_role IN ('member', 'reviewer', 'admin', 'unregistered')),
  tool               text NOT NULL CHECK (tool IN ('memory_record', 'memory_pending', 'memory_decide', 'memory_recall', 'memory_check_current', 'memory_retract', 'memory_delete', 'memory_policy', 'propose', 'report_feedback')),
  target_kind        text NOT NULL CHECK (target_kind IN ('change_set', 'revision', 'record', 'policy', 'query')),
  target_id          text NOT NULL,
  result             text NOT NULL CHECK (result IN (
                       'rejected_role', 'rejected_self', 'rejected_author_unverified', 'rejected_judge_inconsistent', 'rejected_diff_hash',
                       'rejected_stale', 'rejected_not_pending', 'rejected_hidden', 'rejected_confirmation',
                       'rejected_policy_invalid', 'rejected_scope', 'admin_review_used'
                     )),
  error_code         text NOT NULL,
  created_at         timestamptz NOT NULL DEFAULT now(),
  CHECK ((target_kind = 'query') = (target_id = '-'))
);

-- 12. 지식 리비전 (5.2, 6.0). 버전 구간(from/to release)과 벡터·키워드 색인 입력.
-- knowledge_id는 new 판정 때 이 시퀀스에서 받고, 갱신·모순·같음·재확정은 대상의 값을 잇는다(13.3 ⑨).
CREATE SEQUENCE IF NOT EXISTS knowledge_id_seq;
CREATE TABLE IF NOT EXISTS knowledge_revisions (
  revision_id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  knowledge_id           bigint NOT NULL,
  rev_no                 integer NOT NULL CHECK (rev_no >= 1),
  org_id                 text NOT NULL CHECK (org_id <> ''),
  scope_type             text NOT NULL CHECK (scope_type IN ('personal', 'team', 'org')),
  owner_id               text NOT NULL CHECK (owner_id <> ''),
  claim_text             text,
  quote_text             text,
  quote_norm_hmac        bytea NOT NULL,
  conditions             jsonb NOT NULL DEFAULT '[]'::jsonb CHECK (jsonb_typeof(conditions) = 'array'),
  is_core                boolean NOT NULL DEFAULT false,
  source_record_ids      bigint[] NOT NULL DEFAULT '{}',
  external_source_ids    text[] NOT NULL DEFAULT '{}',
  canon_doc_paths        text[] NOT NULL DEFAULT '{}',
  supersedes_revision_id bigint REFERENCES knowledge_revisions(revision_id),
  status                 text NOT NULL DEFAULT 'active'
                         CHECK (status IN ('active', 'held', 'retracted', 'deleted')),
  hold_reason            text CHECK (hold_reason IS NULL OR hold_reason IN ('source_deleted', 'quote_lost')),
  valid_from             timestamptz NOT NULL DEFAULT now(),
  valid_to               timestamptz,
  from_release_id        bigint NOT NULL REFERENCES releases(release_id),
  to_release_id          bigint REFERENCES releases(release_id),
  doc_len                integer NOT NULL DEFAULT 0 CHECK (doc_len >= 0),
  emb                    vector(1024),
  created_at             timestamptz NOT NULL DEFAULT now(),
  UNIQUE (org_id, knowledge_id, rev_no),
  CHECK ((status = 'held') = (hold_reason IS NOT NULL)),
  -- 본문이 없는 상태는 둘뿐이다: 삭제됨, 근거 소실 보류(6.0, 6.5)
  CHECK (status <> 'deleted' OR (claim_text IS NULL AND quote_text IS NULL AND emb IS NULL)),
  CHECK (hold_reason IS DISTINCT FROM 'source_deleted'
         OR (claim_text IS NULL AND quote_text IS NULL AND emb IS NULL)),
  CHECK (status = 'deleted' OR hold_reason = 'source_deleted'
         OR (claim_text IS NOT NULL AND quote_text IS NOT NULL))
);

CREATE INDEX IF NOT EXISTS knowledge_revisions_active_current_idx
  ON knowledge_revisions (org_id, scope_type, owner_id, from_release_id)
  WHERE status = 'active' AND to_release_id IS NULL;
CREATE INDEX IF NOT EXISTS knowledge_revisions_release_range_idx
  ON knowledge_revisions (org_id, from_release_id, to_release_id);
CREATE INDEX IF NOT EXISTS knowledge_revisions_canon_paths_gin_idx
  ON knowledge_revisions USING gin (canon_doc_paths)
  WHERE status = 'active';
-- 선택(시험 S1 재현율 통과 뒤 DURE_VECTOR_INDEX=hnsw일 때, E13):
-- CREATE INDEX IF NOT EXISTS knowledge_revisions_emb_hnsw_idx
--   ON knowledge_revisions USING hnsw ((emb::halfvec(1024)) halfvec_cosine_ops);

CREATE TABLE IF NOT EXISTS revision_terms (
  org_id      text NOT NULL CHECK (org_id <> ''),
  scope_type  text NOT NULL CHECK (scope_type IN ('personal', 'team', 'org')),
  owner_id    text NOT NULL CHECK (owner_id <> ''),
  term        text NOT NULL,
  revision_id bigint NOT NULL REFERENCES knowledge_revisions(revision_id) ON DELETE CASCADE,
  tf          integer NOT NULL CHECK (tf > 0),
  PRIMARY KEY (org_id, term, revision_id)
);

CREATE INDEX IF NOT EXISTS revision_terms_rev_idx ON revision_terms (revision_id);

-- 13. 파생 계보, 억제 기록, 삭제 요청·영수증, 임베딩 캐시, LLM 비용 원장 (5.1, 5.5, 6.5)
CREATE TABLE IF NOT EXISTS lineage_edges (
  org_id        text NOT NULL CHECK (org_id <> ''),
  scope_type    text NOT NULL CHECK (scope_type IN ('personal', 'team', 'org')),
  owner_id      text NOT NULL CHECK (owner_id <> ''),
  artifact_type text NOT NULL CHECK (artifact_type IN ('claim', 'change_set', 'revision', 'embed_cache', 'llm_call')),
  artifact_id   text NOT NULL,
  input_type    text NOT NULL CHECK (input_type IN ('record', 'claim', 'change_set', 'revision')),
  input_id      text NOT NULL,
  created_at    timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (org_id, artifact_type, artifact_id, input_type, input_id)
);

CREATE INDEX IF NOT EXISTS lineage_edges_input_idx
  ON lineage_edges (org_id, input_type, input_id);

CREATE TABLE IF NOT EXISTS suppressed_hmacs (
  org_id          text NOT NULL CHECK (org_id <> ''),
  scope_type      text NOT NULL CHECK (scope_type IN ('personal', 'team', 'org')),
  owner_id        text NOT NULL CHECK (owner_id <> ''),
  quote_norm_hmac bytea NOT NULL,
  hmac_key_id     text NOT NULL,
  reason          text NOT NULL CHECK (reason IN ('retracted', 'deleted')),
  created_at      timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (org_id, scope_type, owner_id, quote_norm_hmac)
);

-- 삭제 요청은 행위자·사유 코드만 남긴다. 요청 본문은 저장하지 않는다.
CREATE TABLE IF NOT EXISTS delete_requests (
  request_id   bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  org_id       text NOT NULL CHECK (org_id <> ''),
  scope_type   text NOT NULL CHECK (scope_type IN ('personal', 'team', 'org')),
  owner_id     text NOT NULL CHECK (owner_id <> ''),
  record_id    bigint REFERENCES raw_records(record_id) ON DELETE SET NULL,
  requested_by text NOT NULL,
  reason_code  text NOT NULL CHECK (reason_code IN ('pii_request', 'secret_leak', 'legal_hold_purge', 'admin_purge')),
  status       text NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'completed', 'rejected')),
  created_at   timestamptz NOT NULL DEFAULT now(),
  decided_at   timestamptz,
  decided_by   text
);

CREATE INDEX IF NOT EXISTS delete_requests_pending_idx
  ON delete_requests (org_id, created_at) WHERE status = 'pending';

CREATE TABLE IF NOT EXISTS deletion_receipts (
  receipt_id         bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  org_id             text NOT NULL CHECK (org_id <> ''),
  request_id         bigint REFERENCES delete_requests(request_id) ON DELETE SET NULL,
  release_id         bigint NOT NULL REFERENCES releases(release_id),
  target_record_hmac bytea NOT NULL,
  hmac_key_id        text NOT NULL,
  deleted_by         text NOT NULL,
  reason_code        text NOT NULL,
  deleted_counts     jsonb NOT NULL,
  stage_times        jsonb NOT NULL DEFAULT '{}'::jsonb,
  residual_scan_zero boolean NOT NULL CHECK (residual_scan_zero = true),
  vacuum_due_at      timestamptz NOT NULL,
  backup_expiry_at   timestamptz NOT NULL,
  created_at         timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS embed_cache (
  org_id     text NOT NULL CHECK (org_id <> ''),
  scope_type text NOT NULL CHECK (scope_type IN ('personal', 'team', 'org')),
  owner_id   text NOT NULL CHECK (owner_id <> ''),
  model      text NOT NULL,
  text_hmac  bytea NOT NULL,
  emb        vector(1024) NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (org_id, scope_type, owner_id, model, text_hmac)
);

CREATE TABLE IF NOT EXISTS llm_usage_ledger (
  call_id        bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  org_id         text NOT NULL CHECK (org_id <> ''),
  scope_type     text NOT NULL CHECK (scope_type IN ('personal', 'team', 'org')),
  owner_id       text NOT NULL CHECK (owner_id <> ''),
  record_id      bigint REFERENCES raw_records(record_id) ON DELETE SET NULL,
  model          text NOT NULL,
  purpose        text NOT NULL CHECK (purpose IN ('extract', 'judge', 'embed')),
  input_tokens   integer NOT NULL CHECK (input_tokens >= 0),
  output_tokens  integer NOT NULL CHECK (output_tokens >= 0),
  cached_tokens  integer NOT NULL DEFAULT 0 CHECK (cached_tokens >= 0),
  estimated_usd  numeric(12,6) NOT NULL CHECK (estimated_usd >= 0),
  usd_is_estimate boolean NOT NULL DEFAULT false,
  price_table_id text NOT NULL,
  prompt_hmac    bytea NOT NULL,
  created_at     timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS llm_usage_org_created_idx
  ON llm_usage_ledger (org_id, created_at DESC);

-- 14. 새 release 발행. 확정·철회·보류·삭제가 모두 이 함수 하나를 쓴다.
--     release_pointers 행을 FOR UPDATE로 잠그고, 현재 release의 순번 + 1로 넣고, 포인터를 옮긴다.
--     SECURITY INVOKER다. 0.1은 RLS 대신 앱 범위 검사를 쓴다. RLS 후보는 0.2 검토용이다.
CREATE OR REPLACE FUNCTION publish_release(
  p_org_id text, p_action text, p_change_set_id bigint, p_decided_by text
) RETURNS bigint
LANGUAGE plpgsql AS $$
DECLARE
  v_current bigint;
  v_seq     bigint;
  v_new     bigint;
BEGIN
  SELECT rp.current_release_id, r.release_seq
    INTO v_current, v_seq
    FROM release_pointers rp
    JOIN releases r ON r.release_id = rp.current_release_id
   WHERE rp.org_id = p_org_id
     FOR UPDATE OF rp;
  IF NOT FOUND THEN
    RAISE EXCEPTION 'release pointer not visible for org %', p_org_id USING ERRCODE = '42501';
  END IF;
  INSERT INTO releases (org_id, release_seq, parent_release_id, change_set_id, release_action, decided_by)
  VALUES (p_org_id, v_seq + 1, v_current, p_change_set_id, p_action, p_decided_by)
  RETURNING release_id INTO v_new;
  UPDATE release_pointers SET current_release_id = v_new, updated_at = now()
   WHERE org_id = p_org_id;
  RETURN v_new;
END $$;

-- 15. 권한. 테이블 소유자는 마이그레이션 롤, 런타임 접속은 dure_app이다.
--     DEFAULT PRIVILEGES는 이 파일을 실행한 롤이 이후에 만드는 테이블에 걸린다.
GRANT USAGE ON SCHEMA public TO dure_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO dure_app;
-- append-only 원장과 토큰의 해시 값은 수정하지 않는다. 토큰 행은 삭제하지 않고 revoked_at으로 폐기한다.
-- 폐기(revoked_at)는 운영자 명령 dure token revoke가 마이그레이션 롤로 한다. 앱 롤은 last_used_at만 UPDATE한다.
REVOKE UPDATE, DELETE ON releases, decision_records, decision_audit_log, deletion_receipts FROM dure_app;
REVOKE UPDATE, DELETE ON api_tokens FROM dure_app;
REVOKE INSERT, DELETE ON api_tokens FROM dure_app;
GRANT SELECT, UPDATE (last_used_at) ON api_tokens TO dure_app;
REVOKE INSERT, UPDATE, DELETE ON principals FROM dure_app;
GRANT SELECT ON principals TO dure_app;
-- api_tokens/principals 권한, pending UNIQUE, admin_review_used는 12-11 재실행에서 확인했다(14.1 머리의 검증 기록).
GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO dure_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO dure_app;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT USAGE, SELECT ON SEQUENCES TO dure_app;

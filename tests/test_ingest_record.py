"""memory_record up to judging, against the database: storing a text once, refusals, the quote gate and LLM failure."""

import logging
import threading
import time
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import override

import psycopg
import pytest
from psycopg import sql

from dure_mem.app.ingest_service import Admitted, IngestService, RecordOutcome
from dure_mem.config import PoolSettings
from dure_mem.domain.models import CallerPrincipal, HmacKey, ScopeRef
from dure_mem.domain.text_norm import content_hmac, quote_norm_hmac
from dure_mem.domain.tokens import Scope
from dure_mem.errors import DureError, LlmFailureReason, StoreAccessError, StoreError
from dure_mem.infra.postgres.uow import PgStore
from dure_mem.infra.upstage.fake import FakeLlm
from dure_mem.ports.llm import (
    Condition,
    ExtractedClaimDraft,
    LlmCallMeta,
)
from dure_mem.ports.store import Lease, LiveRecord, NewRecord, RecordWriter
from tests.auth_world import MemoryAudit
from tests.db import DbUnderTest
from tests.store_db import Seeded, caller, open_store

KEY = HmacKey("test-key-1", b"k" * 32)
TEXT = "Deploys stop on Thursdays. Hotfixes are the exception."
QUOTE = "Deploys stop on Thursdays."
OTHER_TEXT = "Deploys stop on Thursdays. Rollbacks may run on any day."
ALL_WRITES: frozenset[Scope] = frozenset(
    {"memory:read", "memory:write:personal", "memory:write:team", "memory:write:org"}
)


def writer(principal: str = "bob", scopes: frozenset[Scope] = ALL_WRITES) -> CallerPrincipal:
    return replace(caller(principal=principal), scopes=scopes)


def claim(quote: str = QUOTE, conditions: Sequence[Condition] = ()) -> ExtractedClaimDraft:
    return ExtractedClaimDraft(claim_text="No deploys on Thursday", quote_text=quote, conditions=tuple(conditions))


def service(store: PgStore, llm: object | None = None, audit: MemoryAudit | None = None) -> IngestService:
    return IngestService(store, llm or FakeLlm(claims=[claim()]), audit or MemoryAudit(), KEY)  # pyright: ignore[reportArgumentType]


def rows(seeded: Seeded, query: str, params: Sequence[object] = ()) -> list[tuple[object, ...]]:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        return conn.execute(query, params).fetchall()  # pyright: ignore[reportArgumentType]


def record_count(seeded: Seeded) -> int:
    return len(rows(seeded, "SELECT record_id FROM raw_records"))


def admitted(result: RecordOutcome | Admitted) -> Admitted:
    assert isinstance(result, Admitted)
    return result


def outcome(result: RecordOutcome | Admitted) -> RecordOutcome:
    assert isinstance(result, RecordOutcome)
    return result


# Storing the text


def test_the_text_is_stored_in_record_blobs(seeded: Seeded, store: PgStore) -> None:
    record_id = admitted(service(store).record(writer(), TEXT)).record_id

    assert rows(seeded, "SELECT raw_text FROM record_blobs WHERE record_id = %s", [record_id]) == [(TEXT,)]


def test_raw_records_holds_the_content_hmac_and_no_text(seeded: Seeded, store: PgStore) -> None:
    record_id = admitted(service(store).record(writer(), TEXT)).record_id

    stored = rows(seeded, "SELECT to_jsonb(r)::text, content_hmac FROM raw_records r WHERE record_id = %s", [record_id])
    assert len(stored) == 1
    row_json, digest = stored[0]
    assert bytes(digest) == content_hmac(KEY.secret, TEXT)  # pyright: ignore[reportArgumentType]
    assert "Thursdays" not in str(row_json)


def test_the_record_names_the_caller_as_author_in_the_callers_team_scope(seeded: Seeded, store: PgStore) -> None:
    record_id = admitted(service(store).record(writer("bob"), TEXT)).record_id

    found = rows(
        seeded,
        "SELECT org_id, scope_type, owner_id, author_principal_id, source_kind, hmac_key_id, ingest_status"
        " FROM raw_records WHERE record_id = %s",
        [record_id],
    )
    assert found == [("acme-org", "team", "team-a", "bob", "mcp_record", "test-key-1", "collected")]


def test_a_personal_record_goes_to_the_callers_own_personal_scope(store: PgStore) -> None:
    result = admitted(service(store).record(writer("bob"), TEXT, scope_type="personal"))

    assert result.scope == ScopeRef("acme-org", "personal", "bob")


def test_the_external_doc_id_is_kept_with_the_record(seeded: Seeded, store: PgStore) -> None:
    record_id = admitted(service(store).record(writer(), TEXT, external_doc_id="doc-7")).record_id

    assert rows(seeded, "SELECT external_doc_id FROM raw_records WHERE record_id = %s", [record_id]) == [("doc-7",)]


def test_decomposed_hangul_is_stored_in_nfc(seeded: Seeded, store: PgStore) -> None:
    text = "배포는 목요일에 멈춘다."
    llm = FakeLlm(claims=[claim(quote=text)])

    record_id = admitted(service(store, llm).record(writer(), unicodedata.normalize("NFD", text))).record_id

    assert rows(seeded, "SELECT raw_text FROM record_blobs WHERE record_id = %s", [record_id]) == [(text,)]


def test_a_composed_quote_is_found_in_decomposed_hangul_input(store: PgStore) -> None:
    text = "배포는 목요일에 멈춘다."
    llm = FakeLlm(claims=[claim(quote=text)])

    result = admitted(service(store, llm).record(writer(), unicodedata.normalize("NFD", text)))

    assert [(c.quote_start, c.quote_end) for c in result.candidates] == [(0, len(text))]


# One record per text


def test_the_same_text_again_returns_the_same_record(store: PgStore) -> None:
    ingest = service(store)
    first = admitted(ingest.record(writer(), TEXT)).record_id

    again = outcome(ingest.record(writer(), TEXT))

    assert again.record_id == first


def test_the_same_text_again_stores_no_second_record(seeded: Seeded, store: PgStore) -> None:
    ingest = service(store)
    _ = ingest.record(writer(), TEXT)

    _ = ingest.record(writer(), TEXT)

    assert record_count(seeded) == 1


def test_the_same_text_in_another_scope_is_another_record(seeded: Seeded, store: PgStore) -> None:
    ingest = service(store)
    _ = ingest.record(writer(), TEXT, scope_type="team")

    _ = ingest.record(writer(), TEXT, scope_type="personal")

    assert record_count(seeded) == 2


def test_another_text_in_the_same_scope_is_another_record(store: PgStore) -> None:
    ingest = service(store)
    first = ingest.record(writer(), TEXT).record_id

    other = admitted(ingest.record(writer(), OTHER_TEXT))

    assert (other.record_id != first, other.text) == (True, OTHER_TEXT)


def test_the_same_text_while_it_is_being_judged_is_queued_without_a_reason(store: PgStore) -> None:
    ingest = service(store)
    first = admitted(ingest.record(writer(), TEXT)).record_id  # stays collected: judging is not run here

    again = outcome(ingest.record(writer(), TEXT))

    assert (again.outcome, again.record_id, again.reason) == ("queued_for_judging", first, None)


def test_a_submission_that_waited_for_another_of_the_same_text_returns_its_record(fresh_db: DbUnderTest) -> None:
    scope = ScopeRef("acme-org", "team", "team-a")
    digest = content_hmac(KEY.secret, TEXT)
    second: list[int] = []

    with open_store(fresh_db.app_url, LONG_LOCKS) as (pg, _):
        waiter = threading.Thread(target=lambda: second.append(service(pg).record(writer(), TEXT).record_id))
        with pg.write_tx(writer()) as uow:
            uow.records.lock_content(scope, digest)
            first = uow.records.add(NewRecord(scope, "bob", digest, KEY.key_id, TEXT, None)).record_id
            # The second submission looks for the text while the first has stored it but not committed.
            waiter.start()
            wait_until_blocked_or_done(fresh_db, waiter)
        waiter.join(10)

    with psycopg.connect(fresh_db.migrator_url) as conn:
        stored = conn.execute("SELECT record_id FROM raw_records").fetchall()
    assert (second, stored) == ([first], [(first,)])


def test_a_discarded_text_sent_again_is_a_new_record(seeded: Seeded, store: PgStore) -> None:
    ingest = service(store)
    first = admitted(ingest.record(writer(), TEXT)).record_id
    with psycopg.connect(seeded.db.migrator_url) as conn:
        _ = conn.execute("UPDATE raw_records SET ingest_status = 'discarded' WHERE record_id = %s", [first])

    again = admitted(ingest.record(writer(), TEXT))

    assert again.record_id != first


# Refusals


def tombstone(seeded: Seeded, scope: ScopeRef, text: str) -> None:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        _ = conn.execute(
            "INSERT INTO raw_records (org_id, scope_type, owner_id, source_kind, content_hmac, hmac_key_id,"
            " ingest_status, tombstoned_at, tombstoned_by, tombstone_reason)"
            " VALUES (%s, %s, %s, 'mcp_record', %s, %s, 'tombstoned', now(), 'alice', 'pii_request')",
            [scope.org_id, scope.scope_type, scope.owner_id, content_hmac(KEY.secret, text), KEY.key_id],
        )


def test_a_deleted_text_is_refused_as_suppressed_content(seeded: Seeded, store: PgStore) -> None:
    tombstone(seeded, ScopeRef("acme-org", "team", "team-a"), TEXT)

    with pytest.raises(DureError) as refused:
        _ = service(store).record(writer(), TEXT)

    assert refused.value.error_code == "SUPPRESSED_CONTENT"


def test_a_refused_deleted_text_stores_nothing(seeded: Seeded, store: PgStore) -> None:
    tombstone(seeded, ScopeRef("acme-org", "team", "team-a"), TEXT)

    with pytest.raises(DureError):
        _ = service(store).record(writer(), TEXT)

    assert rows(seeded, "SELECT count(*) FROM record_blobs") == [(0,)]


def test_a_deleted_text_does_not_block_another_text_in_the_same_scope(seeded: Seeded, store: PgStore) -> None:
    tombstone(seeded, ScopeRef("acme-org", "team", "team-a"), TEXT)

    result = service(store).record(writer(), OTHER_TEXT)

    assert isinstance(result, Admitted)


def test_a_deleted_text_does_not_block_the_same_text_in_another_scope(seeded: Seeded, store: PgStore) -> None:
    tombstone(seeded, ScopeRef("acme-org", "team", "team-b"), TEXT)

    result = service(store).record(writer(), TEXT)

    assert isinstance(result, Admitted)


def test_a_member_writing_to_org_is_refused_with_permission_denied(store: PgStore) -> None:
    with pytest.raises(DureError) as refused:
        _ = service(store).record(writer("bob"), TEXT, scope_type="org")

    assert refused.value.error_code == "PERMISSION_DENIED"


def test_a_refused_org_write_is_audited_as_rejected_role(store: PgStore) -> None:
    audit = MemoryAudit()

    with pytest.raises(DureError):
        _ = service(store, audit=audit).record(writer("bob"), TEXT, scope_type="org")

    assert [(r.tool, r.result, r.error_code) for r in audit.rows] == [
        ("memory_record", "rejected_role", "PERMISSION_DENIED")
    ]


def test_an_admin_may_write_to_org(store: PgStore) -> None:
    result = admitted(service(store).record(writer("alice"), TEXT, scope_type="org"))

    assert result.scope == ScopeRef("acme-org", "org", "*")


def test_a_token_without_the_scopes_write_scope_is_refused(store: PgStore) -> None:
    team_only: frozenset[Scope] = frozenset({"memory:write:team"})

    with pytest.raises(DureError) as refused:
        _ = service(store).record(writer(scopes=team_only), TEXT, scope_type="personal")

    assert refused.value.error_code == "INSUFFICIENT_SCOPE"


def test_a_missing_write_scope_is_audited_as_rejected_scope(store: PgStore) -> None:
    audit = MemoryAudit()
    team_only: frozenset[Scope] = frozenset({"memory:write:team"})

    with pytest.raises(DureError):
        _ = service(store, audit=audit).record(writer(scopes=team_only), TEXT, scope_type="personal")

    assert [(r.result, r.error_code) for r in audit.rows] == [("rejected_scope", "INSUFFICIENT_SCOPE")]


def test_a_refused_write_stores_nothing(seeded: Seeded, store: PgStore) -> None:
    with pytest.raises(DureError):
        _ = service(store).record(writer("bob"), TEXT, scope_type="org")

    assert record_count(seeded) == 0


def test_an_unknown_scope_type_is_an_invalid_argument(store: PgStore) -> None:
    with pytest.raises(DureError) as refused:
        _ = service(store).record(writer(), TEXT, scope_type="global")

    assert (refused.value.error_code, refused.value.field) == ("INVALID_ARGUMENT", "scope")


def test_a_blank_text_is_an_invalid_argument(store: PgStore) -> None:
    with pytest.raises(DureError) as refused:
        _ = service(store).record(writer(), " \n\u3000")

    assert (refused.value.error_code, refused.value.field) == ("INVALID_ARGUMENT", "text")


def test_a_text_over_the_limit_is_an_invalid_argument(store: PgStore) -> None:
    with pytest.raises(DureError) as refused:
        _ = service(store).record(writer(), "a" * 65537)

    assert (refused.value.error_code, refused.value.field) == ("INVALID_ARGUMENT", "text")


# The quote gate


def test_a_candidate_whose_quote_is_not_in_the_text_is_dropped(store: PgStore) -> None:
    llm = FakeLlm(claims=[claim(quote="Deploys stop on Fridays.")])

    result = outcome(service(store, llm).record(writer(), TEXT))

    assert (result.outcome, result.reasons) == ("no_change", ("quote_not_found",))


def test_a_drop_reason_two_candidates_share_is_listed_once(store: PgStore) -> None:
    llm = FakeLlm(claims=[claim(quote="Deploys stop on Fridays."), claim(quote="Deploys stop on Mondays.")])

    result = outcome(service(store, llm).record(writer(), TEXT))

    assert result.reasons == ("quote_not_found",)


def test_a_record_with_every_candidate_dropped_is_judged(seeded: Seeded, store: PgStore) -> None:
    llm = FakeLlm(claims=[claim(quote="Deploys stop on Fridays.")])

    record_id = service(store, llm).record(writer(), TEXT).record_id

    assert rows(seeded, "SELECT ingest_status FROM raw_records WHERE record_id = %s", [record_id]) == [("judged",)]


def test_a_dropped_candidate_is_never_judged(store: PgStore) -> None:
    llm = FakeLlm(claims=[claim(quote="Deploys stop on Fridays.")])

    _ = service(store, llm).record(writer(), TEXT)

    assert [kind for kind, _ in llm.calls] == ["extract"]


def test_a_quote_that_differs_only_in_spacing_is_not_found(store: PgStore) -> None:
    llm = FakeLlm(claims=[claim(quote="Deploys  stop on Thursdays.")])

    result = outcome(service(store, llm).record(writer(), TEXT))

    assert result.reasons == ("quote_not_found",)


def test_a_suppressed_quote_is_dropped(seeded: Seeded, store: PgStore) -> None:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        _ = conn.execute(
            "INSERT INTO suppressed_hmacs (org_id, scope_type, owner_id, quote_norm_hmac, hmac_key_id, reason)"
            " VALUES ('acme-org', 'team', 'team-a', %s, %s, 'retracted')",
            [quote_norm_hmac(KEY.secret, QUOTE), KEY.key_id],
        )

    result = outcome(service(store).record(writer(), TEXT))

    assert result.reasons == ("suppressed_quote",)


def test_a_quote_suppressed_in_another_scope_is_kept(seeded: Seeded, store: PgStore) -> None:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        _ = conn.execute(
            "INSERT INTO suppressed_hmacs (org_id, scope_type, owner_id, quote_norm_hmac, hmac_key_id, reason)"
            " VALUES ('acme-org', 'team', 'team-b', %s, %s, 'retracted')",
            [quote_norm_hmac(KEY.secret, QUOTE), KEY.key_id],
        )

    result = admitted(service(store).record(writer(), TEXT))

    assert len(result.candidates) == 1


def test_a_kept_candidate_carries_its_offsets_in_the_stored_text(store: PgStore) -> None:
    llm = FakeLlm(claims=[claim(quote="Hotfixes are the exception.")])

    result = admitted(service(store, llm).record(writer(), TEXT))

    kept = result.candidates[0]
    assert result.text[kept.quote_start : kept.quote_end] == "Hotfixes are the exception."


def test_a_quote_the_model_returns_decomposed_is_carried_as_the_stored_text_has_it(store: PgStore) -> None:
    decomposed = unicodedata.normalize("NFD", "목요일")
    llm = FakeLlm(claims=[claim(quote=decomposed)])

    result = admitted(service(store, llm).record(writer(), "배포는 목요일에 멈춘다."))

    kept = result.candidates[0]
    assert (len(decomposed), kept.draft.quote_text, kept.quote_end - kept.quote_start) == (8, "목요일", 3)


def test_a_claim_and_conditions_the_model_returns_decomposed_are_carried_in_nfc(store: PgStore) -> None:
    def nfd(text: str) -> str:
        return unicodedata.normalize("NFD", text)

    condition = Condition(nfd("예외"), nfd("긴급 수정"), nfd("긴급 수정은 예외다."))
    draft = ExtractedClaimDraft(nfd("목요일 배포 금지"), "배포는 목요일에 멈춘다.", (condition,))

    result = admitted(
        service(store, FakeLlm(claims=[draft])).record(writer(), "배포는 목요일에 멈춘다. 긴급 수정은 예외다.")
    )

    assert [(c.draft.claim_text, c.draft.conditions) for c in result.candidates] == [
        ("목요일 배포 금지", (Condition("예외", "긴급 수정", "긴급 수정은 예외다."),))
    ]


def test_the_sentences_no_claim_covers_are_handed_over(store: PgStore) -> None:
    llm = FakeLlm(claims=[claim()], unclaimed=["Hotfixes are the exception."])

    result = admitted(service(store, llm).record(writer(), TEXT))

    assert result.unclaimed_sentences == ("Hotfixes are the exception.",)


def test_a_kept_candidate_carries_its_quote_hmac(store: PgStore) -> None:
    result = admitted(service(store).record(writer(), TEXT))

    assert result.candidates[0].quote_norm_hmac == quote_norm_hmac(KEY.secret, QUOTE)


def test_a_candidate_with_an_unquoted_condition_is_kept_and_marked(store: PgStore) -> None:
    invented = Condition("unless", "the release manager agrees", "unless the release manager agrees")
    llm = FakeLlm(claims=[claim(conditions=[invented])])

    result = admitted(service(store, llm).record(writer(), TEXT))

    assert [c.conditions_quoted for c in result.candidates] == [False]


def test_a_candidate_whose_conditions_are_quoted_passes(store: PgStore) -> None:
    quoted = Condition("except", "hotfixes", "Hotfixes are the exception.")
    llm = FakeLlm(claims=[claim(conditions=[quoted])])

    result = admitted(service(store, llm).record(writer(), TEXT))

    assert [c.conditions_quoted for c in result.candidates] == [True]


def test_a_text_with_no_claims_is_no_change_with_no_reasons(store: PgStore) -> None:
    result = outcome(service(store, FakeLlm()).record(writer(), TEXT))

    assert (result.outcome, result.reasons) == ("no_change", ())


# LLM failure


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        ("llm_error", "llm_unavailable"),
        ("invalid_response", "llm_unavailable"),
        ("llm_rate_limited", "llm_rate_limited"),
        ("budget_exceeded", "budget_exceeded"),
    ],
)
def test_an_llm_failure_queues_the_record_with_its_reason(
    store: PgStore, failure: LlmFailureReason, reason: str
) -> None:
    result = outcome(service(store, FakeLlm(fail_with=failure)).record(writer(), TEXT))

    assert (result.outcome, result.reason) == ("queued_for_judging", reason)


def test_an_llm_failure_leaves_the_record_judging_pending(seeded: Seeded, store: PgStore) -> None:
    record_id = service(store, FakeLlm(fail_with="llm_rate_limited")).record(writer(), TEXT).record_id

    found = rows(
        seeded,
        "SELECT ingest_status, last_error_code, next_retry_at IS NOT NULL FROM raw_records WHERE record_id = %s",
        [record_id],
    )
    assert found == [("judging_pending", "llm_rate_limited", True)]


def test_an_invalid_response_is_not_scheduled_for_a_timed_retry(seeded: Seeded, store: PgStore) -> None:
    record_id = service(store, FakeLlm(fail_with="invalid_response")).record(writer(), TEXT).record_id

    assert rows(seeded, "SELECT next_retry_at FROM raw_records WHERE record_id = %s", [record_id]) == [(None,)]


def test_an_llm_failure_keeps_the_text(seeded: Seeded, store: PgStore) -> None:
    record_id = service(store, FakeLlm(fail_with="llm_error")).record(writer(), TEXT).record_id

    assert rows(seeded, "SELECT raw_text FROM record_blobs WHERE record_id = %s", [record_id]) == [(TEXT,)]


def test_an_llm_failure_never_proceeds_to_judging(store: PgStore) -> None:
    llm = FakeLlm(claims=[claim()], fail_with="llm_error")

    _ = service(store, llm).record(writer(), TEXT)

    assert [kind for kind, _ in llm.calls] == ["extract"]


def test_the_same_text_after_an_llm_failure_answers_with_the_same_reason(store: PgStore) -> None:
    ingest = service(store, FakeLlm(fail_with="budget_exceeded"))
    first = ingest.record(writer(), TEXT).record_id

    again = outcome(ingest.record(writer(), TEXT))

    assert (again.outcome, again.record_id, again.reason) == ("queued_for_judging", first, "budget_exceeded")


class CommittedCheckingLlm(FakeLlm):
    """Reads raw_records from another connection while extract runs, to see whether the record is committed."""

    def __init__(self, migrator_url: str) -> None:
        super().__init__(claims=[claim()])
        self._url: str = migrator_url
        self.seen: int | None = None

    @override
    def extract_claims(
        self, raw_text: str, *, previous_text: str | None, scope: ScopeRef, record_id: int | None = None
    ) -> tuple[list[ExtractedClaimDraft], list[str], LlmCallMeta]:
        with psycopg.connect(self._url) as conn:
            row = conn.execute("SELECT count(*) FROM raw_records WHERE record_id = %s", [record_id]).fetchone()
            self.seen = None if row is None else int(row[0])
        return super().extract_claims(raw_text, previous_text=previous_text, scope=scope, record_id=record_id)


def test_the_record_is_committed_before_the_llm_is_called(seeded: Seeded, store: PgStore) -> None:
    llm = CommittedCheckingLlm(seeded.db.migrator_url)

    _ = service(store, llm).record(writer(), TEXT)

    assert llm.seen == 1


# The repositories themselves refuse other scopes


OTHER_TEAM = ScopeRef("acme-org", "team", "team-b")
OTHER_ORG = ScopeRef("globex-org", "team", "team-a")


@pytest.mark.parametrize("scope", [OTHER_TEAM, OTHER_ORG])
def test_a_record_cannot_be_added_to_a_scope_the_caller_cannot_see(store: PgStore, scope: ScopeRef) -> None:
    record = NewRecord(scope, "bob", content_hmac(KEY.secret, TEXT), KEY.key_id, TEXT, None)

    with pytest.raises(StoreAccessError), store.write_tx(writer()) as uow:
        _ = uow.records.add(record)


def test_a_record_cannot_name_another_author(store: PgStore) -> None:
    record = NewRecord(
        ScopeRef("acme-org", "team", "team-a"), "alice", content_hmac(KEY.secret, TEXT), KEY.key_id, TEXT, None
    )

    with pytest.raises(StoreAccessError), store.write_tx(writer("bob")) as uow:
        _ = uow.records.add(record)


@pytest.mark.parametrize("scope", [OTHER_TEAM, OTHER_ORG])
def test_duplicates_in_a_scope_the_caller_cannot_see_are_not_looked_up(store: PgStore, scope: ScopeRef) -> None:
    with pytest.raises(StoreAccessError), store.read_tx(writer()) as uow:
        _ = uow.records.find_live(scope, content_hmac(KEY.secret, TEXT))


def test_suppressions_of_a_scope_the_caller_cannot_see_are_not_read(store: PgStore) -> None:
    with pytest.raises(StoreAccessError), store.read_tx(writer()) as uow:
        _ = uow.suppressions.suppressed_quotes(OTHER_TEAM, [quote_norm_hmac(KEY.secret, QUOTE)])


def test_another_teams_record_cannot_be_marked(seeded: Seeded, store: PgStore) -> None:
    lease = admitted(service(store).record(writer("carol"), TEXT)).lease  # team-b

    with store.write_tx(writer("bob")) as uow:
        held = uow.records.mark_judged(lease)

    assert (held, rows(seeded, "SELECT ingest_status FROM raw_records")) == (False, [("collected",)])


# Under a REPEATABLE READ server default


LONG_LOCKS = PoolSettings(min_size=2, max_size=2, checkout_timeout_s=5.0, lock_timeout_s=5.0)


def default_to_repeatable_read(db: DbUnderTest) -> None:
    with psycopg.connect(db.migrator_url, autocommit=True) as conn:
        _ = conn.execute(
            sql.SQL("ALTER DATABASE {} SET default_transaction_isolation TO 'repeatable read'").format(
                sql.Identifier(db.name)
            )
        )


def wait_for_advisory_lock_wait(db: DbUnderTest) -> None:
    with psycopg.connect(db.migrator_url, autocommit=True) as conn:
        for _ in range(250):
            row = conn.execute(
                "SELECT count(*) FROM pg_stat_activity WHERE datname = %s AND wait_event = 'advisory'", [db.name]
            ).fetchone()
            if row is not None and row[0] == 1:
                return
            time.sleep(0.02)
    raise AssertionError("the second transaction never waited for the content lock")


def test_a_write_that_waited_for_the_content_lock_sees_the_record_its_holder_committed(fresh_db: DbUnderTest) -> None:
    default_to_repeatable_read(fresh_db)
    scope = ScopeRef("acme-org", "team", "team-a")
    digest = content_hmac(KEY.secret, TEXT)
    found: list[LiveRecord | None] = []

    with open_store(fresh_db.app_url, LONG_LOCKS) as (pg, _):

        def second() -> None:
            with pg.write_tx(writer()) as uow:
                uow.records.lock_content(scope, digest)
                found.append(uow.records.find_live(scope, digest))

        waiter = threading.Thread(target=second)
        with pg.write_tx(writer()) as uow:
            uow.records.lock_content(scope, digest)
            _ = uow.records.add(NewRecord(scope, "bob", digest, KEY.key_id, TEXT, None))
            waiter.start()
            wait_for_advisory_lock_wait(fresh_db)
        waiter.join()

    assert [record is not None for record in found] == [True]


def test_concurrent_submissions_store_one_record_under_repeatable_read(fresh_db: DbUnderTest) -> None:
    default_to_repeatable_read(fresh_db)
    start = threading.Barrier(2)
    ids: list[int] = []

    with open_store(fresh_db.app_url, LONG_LOCKS) as (pg, _):
        ingest = service(pg)

        def submit() -> None:
            _ = start.wait()
            ids.append(ingest.record(writer(), TEXT).record_id)

        threads = [threading.Thread(target=submit) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    with psycopg.connect(fresh_db.migrator_url) as conn:
        stored = conn.execute("SELECT count(*) FROM raw_records").fetchone()
    assert (stored, len(set(ids))) == ((1,), 1)


# A request that stops after its record committed


class Crashing(FakeLlm):
    """Fails the first extraction with an error that is not an LLM failure, as a bug or a lost process would."""

    def __init__(self) -> None:
        super().__init__(claims=[claim(quote="Deploys stop on Fridays.")])
        self.crashed: bool = False

    @override
    def extract_claims(
        self, raw_text: str, *, previous_text: str | None, scope: ScopeRef, record_id: int | None = None
    ) -> tuple[list[ExtractedClaimDraft], list[str], LlmCallMeta]:
        if not self.crashed:
            self.crashed = True
            raise RuntimeError("crash")
        return super().extract_claims(raw_text, previous_text=previous_text, scope=scope, record_id=record_id)


def crash_once(ingest: IngestService) -> None:
    with pytest.raises(RuntimeError):
        _ = ingest.record(writer(), TEXT)


def expire_leases(seeded: Seeded) -> None:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        _ = conn.execute("UPDATE raw_records SET next_retry_at = now() - interval '1 second'")


def test_a_record_left_by_a_stopped_request_keeps_its_lease(seeded: Seeded, store: PgStore) -> None:
    crash_once(service(store, Crashing()))

    found = rows(seeded, "SELECT ingest_status, next_retry_at > now() FROM raw_records")
    assert found == [("collected", True)]


def test_the_same_text_within_the_lease_waits_for_the_first_request(store: PgStore) -> None:
    llm = Crashing()
    ingest = service(store, llm)
    crash_once(ingest)

    again = outcome(ingest.record(writer(), TEXT))

    assert (again.outcome, again.reason, [kind for kind, _ in llm.calls]) == ("queued_for_judging", None, [])


def test_the_same_text_after_the_lease_ran_out_takes_the_record_over(seeded: Seeded, store: PgStore) -> None:
    ingest = service(store, Crashing())
    crash_once(ingest)
    first = rows(seeded, "SELECT record_id FROM raw_records")
    expire_leases(seeded)

    again = outcome(ingest.record(writer(), TEXT))

    assert ([(again.record_id,)], again.outcome, record_count(seeded)) == (first, "no_change", 1)


def test_a_taken_over_record_finishes_judging(seeded: Seeded, store: PgStore) -> None:
    ingest = service(store, Crashing())
    crash_once(ingest)
    expire_leases(seeded)

    _ = ingest.record(writer(), TEXT)

    assert rows(seeded, "SELECT ingest_status, next_retry_at FROM raw_records") == [("judged", None)]


def test_a_record_whose_lease_is_held_cannot_be_taken_over(store: PgStore) -> None:
    record_id = admitted(service(store).record(writer(), TEXT)).record_id

    with pytest.raises(StoreError), store.write_tx(writer()) as uow:
        uow.records.take_over(record_id)


class QuotingFailure(FakeLlm):
    """Fails the extraction with an error, not an LLM failure, whose message repeats the text."""

    @override
    def extract_claims(
        self, raw_text: str, *, previous_text: str | None, scope: ScopeRef, record_id: int | None = None
    ) -> tuple[list[ExtractedClaimDraft], list[str], LlmCallMeta]:
        raise RuntimeError(f"cannot read {raw_text}")


class LosingUpdates(FakeLlm):
    """Takes the app role's UPDATE on raw_records away during the extraction, so the write after it fails."""

    def __init__(self, seeded: Seeded) -> None:
        super().__init__(claims=[claim()])
        self._seeded: Seeded = seeded

    @override
    def extract_claims(
        self, raw_text: str, *, previous_text: str | None, scope: ScopeRef, record_id: int | None = None
    ) -> tuple[list[ExtractedClaimDraft], list[str], LlmCallMeta]:
        with psycopg.connect(self._seeded.db.migrator_url) as conn:
            _ = conn.execute("REVOKE UPDATE ON raw_records FROM dure_app")
        return super().extract_claims(raw_text, previous_text=previous_text, scope=scope, record_id=record_id)


def error_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]


def test_a_failure_after_the_record_committed_is_logged_with_its_record_id(
    seeded: Seeded, store: PgStore, caplog: pytest.LogCaptureFixture
) -> None:
    with pytest.raises(StoreError):
        _ = service(store, LosingUpdates(seeded)).record(writer(), TEXT)

    [(record_id,)] = rows(seeded, "SELECT record_id FROM raw_records")
    assert error_lines(caplog) == [f"memory_record failed on stored record {record_id}: StoreError"]


def test_the_log_of_a_failure_does_not_repeat_the_text(store: PgStore, caplog: pytest.LogCaptureFixture) -> None:
    with pytest.raises(RuntimeError, match=TEXT):
        _ = service(store, QuotingFailure()).record(writer(), TEXT)

    assert (len(error_lines(caplog)), TEXT in caplog.text) == (1, False)


# The same text gets the same answer


def test_the_same_text_again_gets_the_first_answers_drop_reasons(seeded: Seeded, store: PgStore) -> None:
    with psycopg.connect(seeded.db.migrator_url) as conn:
        _ = conn.execute(
            "INSERT INTO suppressed_hmacs (org_id, scope_type, owner_id, quote_norm_hmac, hmac_key_id, reason)"
            " VALUES ('acme-org', 'team', 'team-a', %s, %s, 'retracted')",
            [quote_norm_hmac(KEY.secret, QUOTE), KEY.key_id],
        )
    ingest = service(store, FakeLlm(claims=[claim(quote="Deploys stop on Fridays."), claim()]))
    first = outcome(ingest.record(writer(), TEXT))

    again = outcome(ingest.record(writer(), TEXT))

    assert (first.reasons, again.outcome, again.reasons) == (
        ("quote_not_found", "suppressed_quote"),
        "no_change",
        ("quote_not_found", "suppressed_quote"),
    )


# NUL


@pytest.mark.parametrize(
    ("text", "external_doc_id", "field"), [("Deploys\x00stop.", None, "text"), (TEXT, "doc\x00", "external_doc_id")]
)
def test_a_nul_character_is_an_invalid_argument(
    seeded: Seeded, store: PgStore, text: str, external_doc_id: str | None, field: str
) -> None:
    with pytest.raises(DureError) as refused:
        _ = service(store).record(writer(), text, external_doc_id=external_doc_id)

    assert (refused.value.error_code, refused.value.field, record_count(seeded)) == ("INVALID_ARGUMENT", field, 0)


# A request that outlived its lease


class Overtaken(FakeLlm):
    """Plays the slow first request. While its extraction runs, its lease runs out and a second request for the same
    text takes the record over and finishes; only then does this extraction return."""

    def __init__(self, seeded: Seeded, second: IngestService) -> None:
        super().__init__(claims=[claim()])
        self._seeded: Seeded = seeded
        self._second: IngestService = second
        self.second_result: RecordOutcome | Admitted | None = None

    @override
    def extract_claims(
        self, raw_text: str, *, previous_text: str | None, scope: ScopeRef, record_id: int | None = None
    ) -> tuple[list[ExtractedClaimDraft], list[str], LlmCallMeta]:
        expire_leases(self._seeded)
        self.second_result = self._second.record(writer(), TEXT)
        return super().extract_claims(raw_text, previous_text=previous_text, scope=scope, record_id=record_id)


def overtaken(seeded: Seeded, store: PgStore) -> Overtaken:
    return Overtaken(seeded, service(store, FakeLlm(claims=[claim()])))


class Gate(FakeLlm):
    """An extraction that signals when it starts, waits until released, then answers as FakeLlm(**answer) would."""

    def __init__(self, answer: FakeLlm) -> None:
        super().__init__()
        self._answer: FakeLlm = answer
        self.started: threading.Event = threading.Event()
        self.release: threading.Event = threading.Event()

    @override
    def extract_claims(
        self, raw_text: str, *, previous_text: str | None, scope: ScopeRef, record_id: int | None = None
    ) -> tuple[list[ExtractedClaimDraft], list[str], LlmCallMeta]:
        self.started.set()
        assert self.release.wait(10)
        return self._answer.extract_claims(raw_text, previous_text=previous_text, scope=scope, record_id=record_id)


def late_first_request(
    seeded: Seeded, store: PgStore, first: FakeLlm, second: FakeLlm
) -> tuple[RecordOutcome | Admitted, RecordOutcome | Admitted]:
    """The first request stalls in extraction; its lease runs out and the second takes the record over. While the
    second is still extracting, the first returns late and tries to write. Returns (first, second)."""
    a, b = Gate(first), Gate(second)
    results: dict[str, RecordOutcome | Admitted] = {}

    def run(name: str, llm: Gate) -> None:
        results[name] = service(store, llm).record(writer(), TEXT)

    first_thread = threading.Thread(target=run, args=("first", a))
    first_thread.start()
    assert a.started.wait(10)
    expire_leases(seeded)
    second_thread = threading.Thread(target=run, args=("second", b))
    second_thread.start()
    assert b.started.wait(10)
    a.release.set()
    first_thread.join(10)
    b.release.set()
    second_thread.join(10)
    return results["first"], results["second"]


def test_a_late_llm_failure_does_not_overwrite_the_request_that_took_over(seeded: Seeded, store: PgStore) -> None:
    late, second = late_first_request(
        seeded, store, FakeLlm(fail_with="invalid_response"), FakeLlm(claims=[claim(quote="Not in it.")])
    )

    assert (outcome(late).reason, outcome(second).outcome) == (None, "no_change")
    assert rows(seeded, "SELECT ingest_status, last_error_code FROM raw_records") == [("judged", None)]


def test_a_late_no_change_does_not_overwrite_the_request_that_took_over(seeded: Seeded, store: PgStore) -> None:
    late, second = late_first_request(
        seeded, store, FakeLlm(claims=[claim(quote="Not in it.")]), FakeLlm(fail_with="llm_rate_limited")
    )

    assert (outcome(late).outcome, outcome(second).reason) == ("queued_for_judging", "llm_rate_limited")
    assert rows(seeded, "SELECT ingest_status, last_error_code FROM raw_records") == [
        ("judging_pending", "llm_rate_limited")
    ]


def test_a_late_request_is_not_handed_to_judging_while_another_holds_the_record(seeded: Seeded, store: PgStore) -> None:
    late, second = late_first_request(seeded, store, FakeLlm(claims=[claim()]), FakeLlm(claims=[claim()]))

    assert (isinstance(late, Admitted), isinstance(second, Admitted)) == (False, True)


def test_a_request_that_lost_its_lease_is_not_handed_to_judging(seeded: Seeded, store: PgStore) -> None:
    first_llm = overtaken(seeded, store)

    late = service(store, first_llm).record(writer(), TEXT)

    assert (isinstance(late, Admitted), isinstance(first_llm.second_result, Admitted)) == (False, True)


def test_the_request_handed_to_judging_holds_the_current_lease(seeded: Seeded, store: PgStore) -> None:
    first_llm = overtaken(seeded, store)
    _ = service(store, first_llm).record(writer(), TEXT)
    holder = first_llm.second_result
    assert isinstance(holder, Admitted)

    with store.write_tx(writer()) as uow:
        held = uow.records.mark_judged(holder.lease)

    assert held is True


def test_a_lease_that_was_renewed_is_no_longer_held(store: PgStore) -> None:
    current = admitted(service(store).record(writer(), TEXT)).lease
    with store.write_tx(writer()) as uow:
        renewed = uow.records.renew(current)
    assert renewed is not None

    with store.write_tx(writer()) as uow:
        held = (uow.records.mark_judged(current), uow.records.mark_judging_pending(current, "llm_error"))

    assert held == (False, False)


def test_an_expired_lease_nobody_took_over_still_finishes(seeded: Seeded, store: PgStore) -> None:
    lease = admitted(service(store).record(writer(), TEXT)).lease
    expire_leases(seeded)
    with psycopg.connect(seeded.db.migrator_url) as conn:
        row = conn.execute("SELECT next_retry_at FROM raw_records").fetchone()
    assert row is not None
    expired = replace(lease, until=row[0])

    with store.write_tx(writer()) as uow:
        held = uow.records.mark_judged(expired)

    assert held is True


# A holder that finishes while another request decides to take its record over


def finish_judged(records: RecordWriter, lease: Lease) -> bool:
    return records.mark_judged(lease)


def finish_pending(records: RecordWriter, lease: Lease) -> bool:
    return records.mark_judging_pending(lease, "llm_error")


def finish_renew(records: RecordWriter, lease: Lease) -> bool:
    return records.renew(lease) is not None


def expire(db: DbUnderTest, lease: Lease) -> Lease:
    """The holder's lease, run out but not yet taken over."""
    with psycopg.connect(db.migrator_url) as conn:
        row = conn.execute(
            "UPDATE raw_records SET next_retry_at = now() - interval '1 second' WHERE record_id = %s"
            " RETURNING next_retry_at",
            [lease.record_id],
        ).fetchone()
    assert row is not None
    return replace(lease, until=row[0])


def wait_until_blocked_or_done(db: DbUnderTest, worker: threading.Thread) -> None:
    """Until worker has ended or one backend waits for a row or transaction lock."""
    with psycopg.connect(db.migrator_url, autocommit=True) as conn:
        for _ in range(250):
            row = conn.execute(
                "SELECT count(*) FROM pg_stat_activity WHERE datname = %s AND wait_event_type = 'Lock'", [db.name]
            ).fetchone()
            if not worker.is_alive() or (row is not None and row[0] >= 1):
                return
            time.sleep(0.02)
    raise AssertionError("the holder's write neither ended nor waited")


@pytest.mark.parametrize("finish", [finish_judged, finish_pending, finish_renew])
def test_a_holder_that_writes_while_another_request_decides_does_not_break_the_takeover(
    fresh_db: DbUnderTest, finish: Callable[[RecordWriter, Lease], bool]
) -> None:
    scope = ScopeRef("acme-org", "team", "team-a")
    digest = content_hmac(KEY.secret, TEXT)
    held: list[bool] = []

    with open_store(fresh_db.app_url, LONG_LOCKS) as (pg, _):
        with pg.write_tx(writer()) as uow:
            lease = uow.records.add(NewRecord(scope, "bob", digest, KEY.key_id, TEXT, None))
        lease = expire(fresh_db, lease)

        def holder() -> None:
            with pg.write_tx(writer()) as uow:
                held.append(finish(uow.records, lease))

        with pg.write_tx(writer()) as uow:
            uow.records.lock_content(scope, digest)
            live = uow.records.lock_live(scope, digest)
            assert live is not None and live.lease_expired
            worker = threading.Thread(target=holder)
            worker.start()
            wait_until_blocked_or_done(fresh_db, worker)
            _ = uow.records.take_over(live.record_id)
        worker.join(10)

    assert held == [False]


def test_a_request_that_reads_during_the_holders_write_sees_the_holders_result(fresh_db: DbUnderTest) -> None:
    scope = ScopeRef("acme-org", "team", "team-a")
    digest = content_hmac(KEY.secret, TEXT)
    seen: list[LiveRecord | None] = []

    with open_store(fresh_db.app_url, LONG_LOCKS) as (pg, _):
        with pg.write_tx(writer()) as uow:
            lease = uow.records.add(NewRecord(scope, "bob", digest, KEY.key_id, TEXT, None))
        lease = expire(fresh_db, lease)

        def decider() -> None:
            with pg.write_tx(writer()) as uow:
                seen.append(uow.records.lock_live(scope, digest))

        with pg.write_tx(writer()) as uow:
            # The holder's write is done but not committed while the other request reads.
            assert uow.records.mark_judged(lease, no_change_reasons=["quote_not_found"])
            worker = threading.Thread(target=decider)
            worker.start()
            wait_until_blocked_or_done(fresh_db, worker)
        worker.join(10)

    assert [(r.status, r.lease_expired, r.no_change_reasons) for r in seen if r is not None] == [
        ("judged", False, ("quote_not_found",))
    ]

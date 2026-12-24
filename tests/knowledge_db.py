"""Indexed knowledge for the tests that search it: revisions written with the migration role, each with the hash
embedder's vector of its passage, as a confirm would have indexed it."""

import json
from collections.abc import Sequence

import psycopg

from dure_mem.domain.models import ScopeRef
from dure_mem.domain.terms import passage_text
from dure_mem.infra.hash_embedder import HASH_MODEL, hash_vector
from dure_mem.ports.embedder import Vector
from dure_mem.ports.llm import Condition
from tests.db import DbUnderTest
from tests.store_db import current_release


def passage_of(claim: str, conditions: Sequence[Condition] = ()) -> str:
    return passage_text(claim, [(c.key, c.value) for c in conditions])


def vector_of(claim: str, conditions: Sequence[Condition] = ()) -> Vector:
    """The vector the hash embedder gives a claim's passage, for a query that should find the claim."""
    return hash_vector(passage_of(claim, conditions))


def _literal(emb: Vector) -> str:
    return "[" + ",".join(repr(value) for value in emb) + "]"


def add_knowledge(  # noqa: PLR0913 - one keyword per column a test may need to set
    db: DbUnderTest,
    scope: ScopeRef,
    claim: str,
    *,
    quote: str | None = None,
    conditions: Sequence[Condition] = (),
    model: str = HASH_MODEL,
    from_release: int | None = None,
    to_release: int | None = None,
) -> int:
    """An active, indexed revision of scope that says claim, and its id. It is live from the org's current release
    unless from_release says otherwise, and quotes the claim unless quote is given."""
    stored = [{"key": c.key, "value": c.value, "quote_text": c.quote_text} for c in conditions]
    with psycopg.connect(db.migrator_url) as conn:
        row = conn.execute(
            "INSERT INTO knowledge_revisions (knowledge_id, rev_no, org_id, scope_type, owner_id, claim_text,"
            " quote_text, quote_norm_hmac, conditions, from_release_id, to_release_id, emb, emb_model)"
            " VALUES (nextval('knowledge_id_seq'), 1, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s::vector, %s)"
            " RETURNING revision_id",
            (
                scope.org_id,
                scope.scope_type,
                scope.owner_id,
                claim,
                claim if quote is None else quote,
                b"test",
                json.dumps(stored),
                current_release(conn, scope.org_id) if from_release is None else from_release,
                to_release,
                _literal(vector_of(claim, conditions)),
                model,
            ),
        ).fetchone()
    assert row is not None
    revision_id: object = row[0]
    assert isinstance(revision_id, int)
    return revision_id


def index_seeded(db: DbUnderTest) -> None:
    """Index every revision of the 14-bucket seed by its own claim, so a search can find each bucket's revision."""
    with psycopg.connect(db.migrator_url) as conn:
        claims = conn.execute("SELECT revision_id, claim_text FROM knowledge_revisions").fetchall()
        _ = conn.cursor().executemany(
            "UPDATE knowledge_revisions SET emb = %s::vector, emb_model = %s WHERE revision_id = %s",
            [(_literal(vector_of(str(claim))), HASH_MODEL, revision_id) for revision_id, claim in claims],
        )

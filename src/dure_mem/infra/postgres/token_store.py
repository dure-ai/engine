"""The token lookup on the app role's pool: the lookup behind every request's authentication, and the api_tokens
columns a token is read from, for every reader of the table.

It runs before the request has a caller, so it cannot be a unit of work bound to one. It reads only the row whose
digest the bearer token gives, and the principal that row names.
"""

from typing import Unpack, get_type_hints

from psycopg import sql
from psycopg.rows import kwargs_row

from dure_mem.domain.principals import PrincipalRecord
from dure_mem.domain.tokens import Role
from dure_mem.infra.postgres.pool import AsyncPool
from dure_mem.infra.postgres.session import pooled
from dure_mem.ports.tokens import TokenColumns, TokenLookup, TokenMatch, TokenRecord


def token_columns(qualifier: str) -> sql.Composed:
    """The api_tokens columns a token is read from (TokenColumns), qualified with the table name or alias the query
    gives api_tokens, for every reader of the table."""
    return sql.SQL(", ").join(sql.Identifier(qualifier, name) for name in get_type_hints(TokenColumns))


# One statement for both rows, so the token and its principal come from one snapshot. LEFT JOIN keeps a token
# whose principal is missing, which the foreign key should prevent, so the verifier can log its token id.
_FIND = sql.SQL(
    """SELECT {columns}, p.team_id, p.role
         FROM api_tokens t
         LEFT JOIN principals p ON p.org_id = t.org_id AND p.principal_id = t.principal_id
        WHERE t.token_hash = %(token_hash)s"""
).format(columns=token_columns("t"))


def pg_token_lookup(pool: AsyncPool) -> TokenLookup:
    """A TokenLookup that takes one pooled connection per lookup and gives it back, cancelled or not."""

    async def find(token_hash: bytes) -> TokenMatch | None:
        async with pooled(pool, "read") as conn, conn.cursor(row_factory=kwargs_row(_match)) as cur:
            _ = await cur.execute(_FIND, {"token_hash": token_hash})
            return await cur.fetchone()

    return find


def _match(*, team_id: str | None, role: Role | None, **columns: Unpack[TokenColumns]) -> TokenMatch:
    # team_id and role are NULL only when the LEFT JOIN found no principal.
    principal = None if team_id is None or role is None else PrincipalRecord(columns["principal_id"], team_id, role)
    return TokenMatch(TokenRecord.from_row(**columns), principal)

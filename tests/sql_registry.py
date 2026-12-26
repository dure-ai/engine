"""The reviewed exceptions to the store's access rules, checked by tests/test_raw_sql.py.

Queries that serve a request belong on the store access path (tests/sql_check.py ACCESS_PATH), in a unit of
work bound to an authenticated CallerPrincipal. The rows below are the other places the check lets run SQL
or build an identity. Adding a row is a reviewed change: it states why the exception is needed, who may call
it, and which tests cover it.

Kept here as well, because they live outside this repository and the check cannot see them: the harness
bench entry point builds an in-process CallerPrincipal for the dedicated bench org only, and its benchmark
reset uses the migration role for that org only. Both are reviewed in the harness repository.
"""

from tests.sql_check import Entry

REGISTRY: tuple[Entry, ...] = (
    Entry(
        path="config.py",
        allows=frozenset({"raw_sql"}),
        reason=(
            "Imports psycopg only to parse a conninfo string, so DbUrl can check its shape and name the host and"
            " database without the password. It opens no connection and runs no query."
        ),
        allowed_callers=frozenset(
            {
                "infra/postgres/connection.py",
                "infra/postgres/pool.py",
                "infra/postgres/role_check.py",
                "infra/postgres/session.py",
                "infra/postgres/server_limits.py",
                "infra/postgres/entry_audit.py",
                "infra/postgres/usage_ledger.py",
                "infra/postgres/llm_budget.py",
                "adapters/cli.py",
                "adapters/mcp/server.py",
                "infra/upstage/embedder.py",
                "infra/upstage/llm_client.py",
                "infra/upstage/paid_call.py",
                "infra/upstage/transport.py",
                "infra/upstage/budget.py",
            }
        ),
        tests=("tests/test_config.py", "tests/test_db_connect.py"),
    ),
    Entry(
        path="adapters/mcp/auth.py",
        allows=frozenset({"construct:CallerPrincipal"}),
        reason=(
            "Token verification: the only place a request's caller is built. org_id, principal_id, kind and"
            " scopes come from the api_tokens row found by the bearer token's digest, team_id and role from the"
            " server's principals registry; no header, tool argument or clientInfo is read."
        ),
        allowed_callers=frozenset({"adapters/mcp/server.py", "adapters/mcp/entry.py"}),
        tests=("tests/test_token_auth.py", "tests/test_mcp_http.py"),
    ),
    Entry(
        path="infra/postgres/connection.py",
        allows=frozenset({"raw_sql"}),
        reason=(
            "Opens a direct connection for the paths that run before or outside a request: applying migrations,"
            " the startup role check and the operator commands. It keeps the password out of errors. The only"
            " statements it runs itself set the pool's server timeouts on the role check's connection."
        ),
        allowed_callers=frozenset({"adapters/cli.py", "infra/postgres/role_check.py"}),
        tests=("tests/test_db_connect.py", "tests/test_db_role.py"),
    ),
    Entry(
        path="infra/postgres/operator_registry.py",
        allows=frozenset({"raw_sql"}),
        reason=(
            "The operator writes to principals, tokens and the org seed. They run with the migration role,"
            " because the app role may not insert tokens or change principals, and no request reaches them."
        ),
        allowed_callers=frozenset({"adapters/cli.py"}),
        tests=("tests/test_operator_cli.py",),
    ),
    Entry(
        path="adapters/cli.py",
        allows=frozenset({"raw_sql"}),
        reason=(
            "The dure operator command entry point. It imports psycopg for the connection type and to report a"
            " permission error; the SQL it runs is in infra/postgres/operator_registry.py. It is not mounted on any server."
        ),
        allowed_callers=frozenset(),
        tests=("tests/test_operator_cli.py",),
    ),
    Entry(
        path="infra/postgres/usage_ledger.py",
        allows=frozenset({"raw_sql"}),
        reason=(
            "The ledger sink for paid model calls. A model adapter writes the row after the call, with no caller"
            " in hand, so it cannot be a unit of work bound to one. It inserts one llm_usage_ledger row per call"
            " with the app role, in a transaction of its own; the row's org and scope are those of the call, and"
            " it reads no rows."
        ),
        allowed_callers=frozenset(),
        tests=("tests/test_usage_ledger.py",),
    ),
    Entry(
        path="infra/postgres/llm_budget.py",
        allows=frozenset({"raw_sql"}),
        reason=(
            "The LLM cost cap's counts, shared by every process on one API key. A model adapter asks before a call and"
            " settles after it, with no caller in hand, and the cap is over all orgs, so it cannot be a unit of work"
            " bound to a caller. It reads and writes only llm_budget_spent and llm_budget_holds, which hold amounts and"
            " the key's digest, and no org's data."
        ),
        allowed_callers=frozenset(),
        tests=("tests/test_llm_budget.py",),
    ),
    Entry(
        path="infra/postgres/server_limits.py",
        allows=frozenset({"raw_sql"}),
        reason=(
            "The limits every app-role connection gets: one statement that sets the pool's server timeouts on a"
            " connection, in autocommit, before any request uses it. It reads and writes no table."
        ),
        allowed_callers=frozenset({"infra/postgres/pool.py", "infra/postgres/connection.py"}),
        tests=("tests/test_pool.py", "tests/test_db_role.py"),
    ),
    Entry(
        path="infra/postgres/migrate.py",
        allows=frozenset({"raw_sql"}),
        reason="Applies sql/ with the migration role. It is not reachable from a request.",
        allowed_callers=frozenset(),
        tests=("tests/test_migrate.py",),
    ),
    Entry(
        path="infra/postgres/role_check.py",
        allows=frozenset({"raw_sql"}),
        reason=(
            "The startup check that the runtime role holds no more power than the app needs. It reads"
            " privilege catalogs only, never rows of any org."
        ),
        allowed_callers=frozenset({"adapters/mcp/server.py"}),
        tests=("tests/test_db_role.py", "tests/test_serve.py"),
    ),
    Entry(
        path="infra/postgres/token_store.py",
        allows=frozenset({"raw_sql"}),
        reason=(
            "Token verification, which runs before a request has a caller and so cannot be a unit of work bound"
            " to one. It reads the api_tokens row whose digest the bearer token gives and the principals row it"
            " names, in one statement, with the app role; it writes nothing. It also holds the one list of the"
            " api_tokens columns a token is read from, which the operator listing selects too."
        ),
        allowed_callers=frozenset({"adapters/mcp/server.py", "infra/postgres/operator_registry.py"}),
        tests=("tests/test_pg_auth_store.py", "tests/test_serve.py", "tests/test_token_state.py"),
    ),
    Entry(
        path="app/ingest_service.py",
        allows=frozenset({"construct:InternalCapability"}),
        reason=(
            "Builds the dedup_attach capability for the one transaction that adds a recorded text to the sources of"
            " a revision that already says the same. Its org is the caller's; the store checks it against the caller"
            " again, and attaches only through the record's lease and within the record's own scope."
        ),
        allowed_callers=frozenset(
            {
                "adapters/mcp/record_tool.py",
                "adapters/mcp/server.py",
                "app/judging_retry.py",
                "app/proposal_service.py",
            }
        ),
        tests=("tests/test_judging.py", "tests/test_dedup_attach.py", "tests/test_judging_retry.py"),
    ),
    Entry(
        path="infra/postgres/embedding_check.py",
        allows=frozenset({"raw_sql"}),
        reason=(
            "The startup check that every stored revision vector belongs to the configured embedding model. It runs"
            " before any request, so there is no caller to bind a unit of work to. It reads model names and row"
            " counts across all orgs, never a text or a vector."
        ),
        allowed_callers=frozenset(),
        tests=("tests/test_embed_index.py",),
    ),
    Entry(
        path="infra/postgres/retry_queue.py",
        allows=frozenset({"raw_sql", "construct:CallerPrincipal"}),
        reason=(
            "The judging retry job's queue. The job acts for no request, so there is no caller whose scopes could"
            " filter its rows: each method takes the job's judging_retry capability and touches only that org's"
            " memory_record rows (raw_records, record_blobs, and principals to rebuild the author). It builds the"
            " record's author as a CallerPrincipal from the principals registry, with only the write scope the"
            " record's scope needs and only while the author still writes to that scope, so the record's own work"
            " runs through the store as the author's request would."
        ),
        allowed_callers=frozenset({"adapters/mcp/server.py"}),
        tests=("tests/test_judging_retry.py",),
    ),
    Entry(
        path="app/judging_retry.py",
        allows=frozenset({"construct:InternalCapability"}),
        reason=(
            "The judging retry job builds its judging_retry capability for the org it visits, from the org ids the"
            " queue lists. No request reaches it: the server starts it beside its routes."
        ),
        allowed_callers=frozenset({"adapters/mcp/server.py"}),
        tests=("tests/test_judging_retry.py",),
    ),
)

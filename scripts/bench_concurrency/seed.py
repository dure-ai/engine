"""Creates a fresh bench database: drops and recreates it, applies sql/, sets the dure_app password, seeds one org
through the operator code, issues an agent token for a member, and inserts the knowledge rows the reads go over.

dure_app is a cluster-wide role, and this sets its password. So --admin-url has to name every host it may connect
to, each by a loopback address, `localhost` or a socket directory, and the password is made for the run and
written into --out-dir/app_url. The check reads the URL only: a tunnel or a forwarded port on a loopback address
passes it, so run this against the bench's own Postgres.

    uv run python -m scripts.bench_concurrency.seed \\
        --admin-url postgresql://dure_migrator:dure_migrator@127.0.0.1:55469/dure --out-dir /tmp/bench
"""

import argparse
import ipaddress
import secrets
from collections.abc import Sequence
from pathlib import Path

import psycopg
from psycopg import conninfo, sql

from dure_mem.domain.principals import OrgSeed, PrincipalRecord
from dure_mem.infra.postgres.connection import connect
from dure_mem.infra.postgres.migrate import apply_migrations
from dure_mem.infra.postgres.operator_registry import OrgOperator

SQL_DIR = Path(__file__).resolve().parents[2] / "sql"
BENCH_DB = "dure_bench"
APP_PASSWORD_BYTES = 32
ORG = "bench-org"
TEAM = "team-a"
ADMIN = "admin-1"
MEMBER = "agent-1"
DEFAULT_ROWS = 10_000

# Ten scope buckets by row number: 4 org-wide, 3 the member's team, 2 the member's own, 1 another principal's own
# (invisible to the member), so the reads filter as in a real org.
_INSERT_KNOWLEDGE = sql.SQL(
    """INSERT INTO knowledge_revisions
         (knowledge_id, rev_no, org_id, scope_type, owner_id, claim_text, quote_text, quote_norm_hmac,
          from_release_id, doc_len)
       SELECT i, 1, %(org)s,
              CASE WHEN i %% 10 < 4 THEN 'org' WHEN i %% 10 < 7 THEN 'team' ELSE 'personal' END,
              CASE WHEN i %% 10 < 4 THEN '*' WHEN i %% 10 < 7 THEN %(team)s
                   WHEN i %% 10 < 9 THEN %(member)s ELSE %(admin)s END,
              'bench claim ' || i || ': deploys on Friday need a second reviewer',
              'bench quote ' || i || ': deploys on Friday need a second reviewer',
              sha256(convert_to('bench ' || i, 'UTF8')),
              %(release)s, 12
         FROM generate_series(1, %(rows)s) AS i"""
)


class AdminUrlRefusedError(Exception):
    """The admin URL may reach a server that is not on this machine, or cannot be read."""


def is_local(host: str) -> bool:
    """A socket directory, `localhost`, or a loopback address. Any other name is not local, since only the
    connection would show what it resolves to."""
    if host.startswith("/") or host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def named_hosts(admin_url: str) -> tuple[str, ...]:
    """Every entry of host and hostaddr, since libpq may connect to any of them. An empty entry is kept: libpq
    fills it from its defaults."""
    try:
        params = conninfo.conninfo_to_dict(admin_url)
    except (psycopg.ProgrammingError, UnicodeDecodeError):
        # libpq quotes the string it could not parse, and that can include the password.
        raise AdminUrlRefusedError("cannot read --admin-url") from None
    return tuple(
        entry.strip() for key in ("host", "hostaddr") if key in params for entry in str(params[key]).split(",")
    )


def require_local_server(admin_url: str) -> None:
    """Raises AdminUrlRefusedError unless the URL names its hosts and all of them are local. A URL without a host
    is refused too: PGHOST or a service file would choose the server then."""
    hosts = named_hosts(admin_url)
    if not hosts:
        raise AdminUrlRefusedError("--admin-url names no host; name a loopback address or a socket directory")
    for host in hosts:
        if not is_local(host):
            raise AdminUrlRefusedError(
                f"--admin-url names the host {host!r}, which is not a loopback address, localhost or a socket"
                " directory; the seed sets the dure_app password for the whole server, so it runs only against a"
                " local one"
            )


def new_app_password() -> str:
    return secrets.token_urlsafe(APP_PASSWORD_BYTES)


def recreate_database(admin_url: str) -> None:
    with psycopg.connect(admin_url, autocommit=True) as conn:
        _ = conn.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(BENCH_DB)))
        _ = conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(BENCH_DB)))


def seed(admin_url: str, rows: int) -> tuple[str, str]:
    """Returns the app role's URL and the member's agent token. Raises AdminUrlRefusedError, before it connects,
    for an admin URL that may reach a server that is not local."""
    require_local_server(admin_url)
    app_password = new_app_password()
    recreate_database(admin_url)
    bench_url = conninfo.make_conninfo(admin_url, dbname=BENCH_DB)
    with connect(bench_url, autocommit=True) as conn:
        _ = apply_migrations(conn, SQL_DIR)
        _ = conn.execute(sql.SQL("ALTER ROLE dure_app PASSWORD {}").format(sql.Literal(app_password)))
        operator = OrgOperator(conn, ORG)
        _ = operator.seed(OrgSeed(ADMIN, TEAM, (PrincipalRecord(MEMBER, TEAM, "member"),)))
        token = operator.issue_token(MEMBER, "agent", None)
        row = conn.execute("SELECT current_release_id FROM release_pointers WHERE org_id = %s", (ORG,)).fetchone()
        if row is None:
            raise RuntimeError("the seeded org has no release pointer")
        params = {"org": ORG, "team": TEAM, "member": MEMBER, "admin": ADMIN, "release": row[0], "rows": rows}
        _ = conn.execute(_INSERT_KNOWLEDGE, params)
        _ = conn.execute("ANALYZE")
    app_url = conninfo.make_conninfo(bench_url, user="dure_app", password=app_password)
    return app_url, token


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bench-seed", description=__doc__)
    parser.add_argument("--admin-url", required=True, help="the migration role on the bench Postgres, by a local address")
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--out-dir", type=Path, required=True, help="gets app_url and token")
    args = parser.parse_args(argv)
    try:
        app_url, token = seed(args.admin_url, args.rows)
    except AdminUrlRefusedError as e:
        parser.error(str(e))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    _ = (args.out_dir / "app_url").write_text(app_url, encoding="utf-8")
    _ = (args.out_dir / "token").write_text(token, encoding="utf-8")
    print(f"seeded {args.rows} knowledge rows in {BENCH_DB}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

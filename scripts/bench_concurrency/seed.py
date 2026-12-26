"""Creates a fresh bench database: drops and recreates it, applies sql/, sets the dure_app password, seeds one org
through the operator code, issues an agent token for a member, and inserts the knowledge rows the reads go over.

dure_app is a cluster-wide role, and this sets its password. So --admin-url has to name every host it may connect
to, each by a loopback address, `localhost` or a socket directory, and the password is made for the run and
written into --out-dir/app_url, a file only its owner can read. Each connection's own address is checked again
before any statement, since PGHOSTADDR or a service file can send a URL that names a local host elsewhere. A tunnel
or a forwarded port on a loopback address passes both checks, so run this against the bench's own Postgres.

    uv run python -m scripts.bench_concurrency.seed \\
        --admin-url postgresql://dure_migrator:dure_migrator@127.0.0.1:55469/dure --out-dir /tmp/bench
"""

import argparse
import ipaddress
import os
import secrets
import tempfile
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path

from psycopg import conninfo, sql

from dure_mem.db_url import DbUrl
from dure_mem.domain.principals import OrgSeed, PrincipalRecord
from dure_mem.infra.postgres.connection import connect
from dure_mem.infra.postgres.connection_type import Connection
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


def is_socket_directory(host: str) -> bool:
    return host.startswith("/")


def is_loopback(address: str) -> bool:
    try:
        return ipaddress.ip_address(address).is_loopback
    except ValueError:
        return False


def names_local_host(host: str) -> bool:
    """For one host entry of a URL: a socket directory, `localhost`, or a loopback address. Any other name is not
    local, since only the connection would show what it resolves to."""
    return is_socket_directory(host) or host.lower() == "localhost" or is_loopback(host)


def named_hosts(admin_url: str) -> tuple[str, ...]:
    """Every entry of host and hostaddr, since libpq may connect to any of them. An empty entry is kept: libpq
    fills it from its defaults. Raises AdminUrlRefusedError for a URL libpq cannot parse, or may have split inside
    the password."""
    if not DbUrl(admin_url).is_unambiguous:
        raise AdminUrlRefusedError(
            "cannot read --admin-url as written; percent-encode any @, / or ? in the password, and check the host"
            " and the port"
        )
    params = conninfo.conninfo_to_dict(admin_url)
    named = ",".join(str(params[key]) for key in ("host", "hostaddr") if key in params)
    return tuple(entry.strip() for entry in named.split(",")) if named else ()


def require_local_server(admin_url: str) -> None:
    """Raises AdminUrlRefusedError unless the URL names its hosts and all of them are local. A URL without a host
    is refused too: PGHOST or a service file would choose the server then.

    No message repeats what libpq read from the URL. A password libpq split can end up in the host, and in a
    key=value string a keyword repeated after the password does that with no sign of it in the text."""
    hosts = named_hosts(admin_url)
    if not hosts:
        raise AdminUrlRefusedError("--admin-url names no host; name a loopback address or a socket directory")
    if not all(names_local_host(host) for host in hosts):
        raise AdminUrlRefusedError(
            "--admin-url names a host or hostaddr that is not a loopback address, localhost or a socket directory;"
            " the seed sets the dure_app password for the whole server, so it runs only against a local one"
        )


def reached_local_server(host: str, hostaddr: str) -> bool:
    """For the host and the address a connection reports: a loopback address, or a socket, which has no address."""
    return is_loopback(hostaddr) if hostaddr else is_socket_directory(host)


@contextmanager
def local_connection(url: str) -> Generator[Connection]:
    """An autocommit connection, given only once the server it reached is local. Raises AdminUrlRefusedError
    otherwise, with nothing run on it."""
    with connect(url, autocommit=True) as conn:
        if not reached_local_server(conn.info.host, conn.info.hostaddr):
            raise AdminUrlRefusedError(
                "the connection for --admin-url reached a server that is not on a loopback address or a socket;"
                " PGHOSTADDR or a service file may have chosen it"
            )
        yield conn


def new_app_password() -> str:
    return secrets.token_urlsafe(APP_PASSWORD_BYTES)


def recreate_database(admin_url: str) -> None:
    with local_connection(admin_url) as conn:
        _ = conn.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(BENCH_DB)))
        _ = conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(BENCH_DB)))


def seed(admin_url: str, rows: int) -> tuple[str, str]:
    """Returns the app role's URL and the member's agent token. Raises AdminUrlRefusedError for an admin URL that
    may reach a server that is not local, before it connects, and for a connection that did reach one, before any
    statement."""
    require_local_server(admin_url)
    app_password = new_app_password()
    recreate_database(admin_url)
    bench_url = conninfo.make_conninfo(admin_url, dbname=BENCH_DB)
    with local_connection(bench_url) as conn:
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


def write_private(path: Path, text: str) -> None:
    """Puts a new file only its owner can read at the path. What was there is replaced, not written through, so
    a link planted at the path is not followed and a file with a wider mode does not keep it."""
    descriptor, partial = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.")
    with os.fdopen(descriptor, "w", encoding="utf-8") as file:
        _ = file.write(text)
    Path(partial).replace(path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bench-seed", description=__doc__)
    parser.add_argument(
        "--admin-url", required=True, help="the migration role on the bench Postgres, by a local address"
    )
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--out-dir", type=Path, required=True, help="gets app_url and token")
    args = parser.parse_args(argv)
    try:
        app_url, token = seed(args.admin_url, args.rows)
    except AdminUrlRefusedError as e:
        parser.error(str(e))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_private(args.out_dir / "app_url", app_url)
    write_private(args.out_dir / "token", token)
    print(f"seeded {args.rows} knowledge rows in {BENCH_DB}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

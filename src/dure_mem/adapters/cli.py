"""The `dure` operator commands. They connect only through DURE_MIGRATOR_DB_URL and are not mounted on any
HTTP server: in 0.1 they are the only way to change principals and tokens."""

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import assert_never

import psycopg

from dure_mem.config import MIGRATOR_URL_ENV, OperatorSettings
from dure_mem.domain.principals import (
    MEMBER_SEPARATOR,
    NAME,
    ORG_ID,
    PRINCIPAL_ID,
    TEAM_ID,
    NameRule,
    OperatorError,
    OrgSeed,
    PrincipalRecord,
)
from dure_mem.domain.tokens import (
    ROLES,
    TOKEN_KINDS,
    Role,
    Scope,
    ScopeError,
    TokenKind,
    parse_scopes,
)
from dure_mem.errors import DbConnectError
from dure_mem.infra.postgres import operator_registry
from dure_mem.infra.postgres.connection import connect

EXIT_REFUSED = 1
EXIT_SETUP = 2  # also argparse's own status for a usage error
EXIT_DATABASE = 3
EXIT_BUSY = 4

_EXIT_STATUS = f"""exit status:
  0  done
  {EXIT_REFUSED}  request refused; nothing was written
  {EXIT_SETUP}  usage error, {MIGRATOR_URL_ENV} not set, a failed connection, or a role that is not the migration role
  {EXIT_DATABASE}  unexpected database error
  {EXIT_BUSY}  another session held a lock the command needs for too long; nothing was written, run it again
"""


@dataclass(frozen=True)
class SeedOrg:
    org_id: str
    admin_id: str
    admin_team: str
    members: tuple[PrincipalRecord, ...]


@dataclass(frozen=True)
class IssueToken:
    org_id: str
    principal_id: str
    kind: TokenKind
    scopes: frozenset[Scope] | None  # None: no --scope was given, so the token gets its default scopes


@dataclass(frozen=True)
class ListTokens:
    org_id: str
    principal_id: str | None  # None: every principal's tokens


@dataclass(frozen=True)
class RevokeToken:
    org_id: str
    token_id: str


@dataclass(frozen=True)
class AddPrincipal:
    org_id: str
    principal: PrincipalRecord


@dataclass(frozen=True)
class SetRole:
    org_id: str
    principal_id: str
    role: Role


# One value per command: what its command line asked for, already checked. Only parse_command and the _read_*
# functions see argparse's untyped Namespace.
type Command = SeedOrg | IssueToken | ListTokens | RevokeToken | AddPrincipal | SetRole


def _checked(rule: NameRule) -> Callable[[str], str]:
    def convert(text: str) -> str:
        try:
            rule.check(text)
        except ValueError as e:
            raise argparse.ArgumentTypeError(str(e)) from None
        return text

    return convert


# Commands that create a principal (seed-org, principal add) apply the full id rules. Commands that name one
# that already exists (token issue and list, set-role) take any usable name, so a principal stored before those
# rules, or outside these commands, can still be given a token, listed or changed. Its lookup decides the rest.
# Every command checks --org with ORG_ID, the rule of the identity values, so an org it creates is usable there.
_name = _checked(NAME)
_org_id = _checked(ORG_ID)
_principal_id = _checked(PRINCIPAL_ID)
_team_id = _checked(TEAM_ID)


def _one_of[T: str](values: tuple[T, ...]) -> Callable[[str], T]:
    def convert(text: str) -> T:
        for value in values:
            if value == text:
                return value
        raise argparse.ArgumentTypeError(f"expected one of {', '.join(values)}, got {text!r}")

    return convert


_role: Callable[[str], Role] = _one_of(ROLES)
_kind: Callable[[str], TokenKind] = _one_of(TOKEN_KINDS)


def _member(text: str) -> PrincipalRecord:
    match text.split(MEMBER_SEPARATOR):
        case [principal_id, team_id, role]:
            try:
                return PrincipalRecord(principal_id, team_id, _role(role))
            except ValueError as e:
                raise argparse.ArgumentTypeError(str(e)) from None
        case _:
            raise argparse.ArgumentTypeError(f"expected ID:TEAM:ROLE, got {text!r}")


def _seed_org(command: SeedOrg, op: operator_registry.OrgOperator) -> None:
    token = op.seed(OrgSeed(command.admin_id, command.admin_team, command.members))
    if token is None:
        print(f"org {op.org_id} is already seeded with these principals; nothing changed and no token was issued.")
        print("Use `dure token issue` if a token is needed.")
        return
    print(f"seeded org {op.org_id}. First admin token (shown once, store it now):")
    print(token)


def _issue_token(command: IssueToken, op: operator_registry.OrgOperator) -> None:
    token = op.issue_token(command.principal_id, command.kind, command.scopes)
    print("token (shown once, store it now):")
    print(token)


def _when(moment: datetime | None) -> str:
    return "-" if moment is None else moment.isoformat()


def _list_tokens(command: ListTokens, op: operator_registry.OrgOperator) -> None:
    for token in op.list_tokens(command.principal_id):
        row = token.record
        print(
            f"{row.token_id}\t{row.principal_id}\t{row.kind}\t{','.join(sorted(row.scopes))}\t{token.state}"
            f"\texpires={_when(row.expires_at)}\tlast_used={_when(row.last_used_at)}\tcreated={_when(row.created_at)}"
        )


def _revoke_token(command: RevokeToken, op: operator_registry.OrgOperator) -> None:
    op.revoke_token(command.token_id)
    print(f"revoked {command.token_id}")


def _add_principal(command: AddPrincipal, op: operator_registry.OrgOperator) -> None:
    added = command.principal
    op.add_principal(added)
    print(
        f"added {added.principal_id} to org {op.org_id} on team {added.team_id} as {added.role};"
        " no token was issued."
    )
    print(f"Use `dure token issue` to give {added.principal_id} a token.")


def _set_role(command: SetRole, op: operator_registry.OrgOperator) -> None:
    over_cap = op.set_role(command.principal_id, command.role)
    print(f"{command.principal_id} is now {command.role}")
    if not over_cap:
        return
    print(f"these active tokens carry scopes above the {command.role} cap; revoke them with `dure token revoke`:")
    for row in over_cap:
        print(f"{row.token_id}\t{','.join(sorted(row.scopes_over_cap(command.role)))}")


def _run(command: Command, op: operator_registry.OrgOperator) -> None:
    # A command without a case fails the type check, and fails the run too instead of doing nothing and exiting 0.
    match command:
        case SeedOrg():
            _seed_org(command, op)
        case IssueToken():
            _issue_token(command, op)
        case ListTokens():
            _list_tokens(command, op)
        case RevokeToken():
            _revoke_token(command, op)
        case AddPrincipal():
            _add_principal(command, op)
        case SetRole():
            _set_role(command, op)
        case _:
            assert_never(command)


type Subparsers = argparse._SubParsersAction[argparse.ArgumentParser]  # pyright: ignore[reportPrivateUsage]


def _seed_org_parser(commands: Subparsers, org: argparse.ArgumentParser) -> None:
    seed = commands.add_parser("seed-org", parents=[org], help="create an org, its first admin and the admin's token")
    seed.add_argument("--admin", required=True, type=_principal_id, help="principal id of the first admin")
    seed.add_argument("--team", required=True, type=_team_id, help="team of the first admin")
    seed.add_argument("--member", type=_member, action="append", default=[], metavar="ID:TEAM:ROLE")
    seed.set_defaults(read=_read_seed_org)


def _read_seed_org(args: argparse.Namespace) -> SeedOrg:
    return SeedOrg(org_id=args.org, admin_id=args.admin, admin_team=args.team, members=tuple(args.member))


def _token_parsers(commands: Subparsers, org: argparse.ArgumentParser) -> None:
    token = commands.add_parser("token", suggest_on_error=True).add_subparsers(dest="action", required=True)
    issue = token.add_parser("issue", parents=[org], help="issue a token and print it once")
    issue.add_argument("--principal", required=True, type=_name)
    issue.add_argument("--kind", required=True, type=_kind, metavar="|".join(TOKEN_KINDS))
    issue.add_argument("--scope", action="append", help="repeat for each scope; default: the cap without write:org")
    issue.set_defaults(read=_read_issue_token)
    listing = token.add_parser("list", parents=[org], help="list tokens without secrets")
    listing.add_argument("--principal", type=_name)
    listing.set_defaults(read=_read_list_tokens)
    revoke = token.add_parser("revoke", parents=[org], help="set revoked_at on a token")
    revoke.add_argument("--token-id", required=True, type=_name)
    revoke.set_defaults(read=_read_revoke_token)


def _read_issue_token(args: argparse.Namespace) -> IssueToken:
    """Raises ScopeError naming every unknown --scope value at once: they are checked together here, not one
    by one as argparse converts them."""
    requested: list[str] | None = args.scope
    scopes = None if requested is None else parse_scopes(requested)
    return IssueToken(org_id=args.org, principal_id=args.principal, kind=args.kind, scopes=scopes)


def _read_list_tokens(args: argparse.Namespace) -> ListTokens:
    return ListTokens(org_id=args.org, principal_id=args.principal)


def _read_revoke_token(args: argparse.Namespace) -> RevokeToken:
    return RevokeToken(org_id=args.org, token_id=args.token_id)


_PRINCIPAL_ADD_HELP = (
    "Register one more principal in an org after `dure seed-org` has created it. The org then no longer has"
    " exactly the principals the seed lists, so rerunning the original `dure seed-org` is refused. A principal"
    " that is already registered is refused too; its role changes with `dure principal set-role`. No token is"
    " issued; give the principal one with `dure token issue`."
)


def _principal_parsers(commands: Subparsers, org: argparse.ArgumentParser) -> None:
    principal = commands.add_parser("principal", suggest_on_error=True).add_subparsers(dest="action", required=True)
    add = principal.add_parser(
        "add",
        parents=[org],
        help="register a principal in a seeded org, without a token",
        description=_PRINCIPAL_ADD_HELP,
    )
    add.add_argument("--principal", required=True, type=_principal_id)
    add.add_argument("--team", required=True, type=_team_id)
    add.add_argument("--role", required=True, type=_role, metavar="|".join(ROLES))
    add.set_defaults(read=_read_add_principal)
    set_role = principal.add_parser(
        "set-role", parents=[org], help="change a principal's role and list its tokens above the new cap"
    )
    set_role.add_argument("--principal", required=True, type=_name)
    set_role.add_argument("--role", required=True, type=_role, metavar="|".join(ROLES))
    set_role.set_defaults(read=_read_set_role)


def _read_add_principal(args: argparse.Namespace) -> AddPrincipal:
    principal = PrincipalRecord(principal_id=args.principal, team_id=args.team, role=args.role)
    return AddPrincipal(org_id=args.org, principal=principal)


def _read_set_role(args: argparse.Namespace) -> SetRole:
    return SetRole(org_id=args.org, principal_id=args.principal, role=args.role)


def _parser() -> argparse.ArgumentParser:
    # suggest_on_error adds "maybe you meant" to an unknown subcommand. A parser made by add_parser does not take
    # it from its parent, so the parsers that have subcommands of their own (token, principal) set it as well.
    parser = argparse.ArgumentParser(
        prog="dure",
        description="dure operator commands",
        epilog=_EXIT_STATUS,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        suggest_on_error=True,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    org = argparse.ArgumentParser(add_help=False)
    org.add_argument("--org", required=True, type=_org_id)
    _seed_org_parser(commands, org)
    _token_parsers(commands, org)
    _principal_parsers(commands, org)
    return parser


def parse_command(argv: Sequence[str] | None) -> Command:
    """The command a command line names, with every argument checked, before any connection. A command line
    that is not usable ends the program with a usage error."""
    parser = _parser()
    args = parser.parse_args(argv)
    read: Callable[[argparse.Namespace], Command] = args.read
    try:
        return read(args)
    except ScopeError as e:
        parser.error(str(e))


# One return per exit code the operator can act on (EXIT_*), each after its own message.
def main(argv: Sequence[str] | None = None) -> int:  # noqa: PLR0911
    command = parse_command(argv)
    try:
        settings = OperatorSettings.from_env()
    except ValueError as e:
        print(f"dure: {e}", file=sys.stderr)
        return EXIT_SETUP
    try:
        with connect(settings.migrator_url, autocommit=True) as conn:
            _run(command, operator_registry.OrgOperator(conn, command.org_id))
    except (OperatorError, ScopeError) as e:
        print(f"dure: {e}", file=sys.stderr)
        return EXIT_REFUSED
    except DbConnectError as e:
        print(f"dure: {e}", file=sys.stderr)
        return EXIT_SETUP
    except operator_registry.OrgBusyError as e:
        print(f"dure: {e}", file=sys.stderr)
        return EXIT_BUSY
    except (operator_registry.NotMigrationRoleError, psycopg.errors.InsufficientPrivilege):
        print(f"dure: permission denied; {MIGRATOR_URL_ENV} must be the migration role", file=sys.stderr)
        return EXIT_SETUP
    except psycopg.Error as e:
        # Prints the SQLSTATE and the server's primary message, which usually names the failed constraint or
        # object, so the operator can act on it. That message is the server's own text and is not filtered here.
        # The driver's full text is left out, because its DETAIL and CONTEXT lines can quote row values, and so
        # is the exception chain.
        reason = e.diag.message_primary or type(e).__name__
        print(f"dure: unexpected database error ({e.sqlstate or 'no sqlstate'}): {reason}", file=sys.stderr)
        return EXIT_DATABASE
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Engine settings, read from the environment."""

import ipaddress
import math
import os
import re
import unicodedata
import urllib.parse
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, Self, cast, get_args, override

import psycopg
from psycopg import conninfo

# libpq reads a connection string as a URI only after one of these prefixes, matched case-sensitively.
_URI_PREFIXES = ("postgresql://", "postgres://")
# One port, or one per host; an empty entry means the default.
_PORT_LIST = re.compile(r"[0-9]*(?:,[0-9]*)*")
_UNPARSEABLE = "<unparseable database url>"
# The shape rule also refuses a raw @ or ? that libpq reads fine, such as ?application_name=a@b, so the advice
# covers the whole URL, not the user and password only.
_AMBIGUOUS = "<ambiguous database url: percent-encode @, / and ? anywhere in the url>"


def _refuse(what: str, problems: Iterable[str | None]) -> None:
    """The one exit of a settings check: raises a ValueError that names every problem, or returns when there is
    none."""
    found = [problem for problem in problems if problem is not None]
    if found:
        raise ValueError(f"invalid {what}: " + "; ".join(found))


def _unless(holds: bool, problem: str) -> str | None:
    """problem unless the rule holds, so a settings check reads as a list of rules, each with its message."""
    return None if holds else problem


def _finite_problem(
    name: str, value: object, bound: Literal[">", ">="], minimum: float, *, maximum: float = math.inf
) -> str | None:
    """Why value is not a finite number above (">") or at least (">=") minimum and at most maximum, or None. NaN
    compares false with everything, so a limit set to it would quietly be off. Takes object: a caller outside the type
    checker may pass anything, and a bool would read as 0 or 1."""
    limits = f"{bound} {minimum}" if maximum == math.inf else f"{bound} {minimum} and <= {maximum}"
    problem = f"{name} must be a finite number {limits}, got {value!r}"
    if isinstance(value, bool) or not isinstance(value, int | float):
        return problem
    try:
        above = value > minimum if bound == ">" else value >= minimum
        within = math.isfinite(value) and above and value <= maximum
    except OverflowError:  # an int too large for a float
        within = False
    return None if within else problem


def _below_one_problem(name: str, count: int) -> str | None:
    return _unless(count >= 1, f"{name} must be at least 1, got {count}")


@dataclass(frozen=True)
class DbUrl:
    """A database connection string, parsed once, that knows whether libpq reads it as written and how to show
    it without the password."""

    text: str = field(repr=False)
    # libpq's parse of text, or None when libpq cannot parse it.
    _fields: Mapping[str, str] | None = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_fields", self._parse(self.text))

    @classmethod
    def from_env(cls, env: str) -> Self:
        """The URL in the variable env. Unset and empty both read as "", which setting_problem refuses: libpq reads
        "" as "use the defaults"."""
        return cls(os.environ.get(env, ""))

    def setting_problem(self) -> str | None:
        """Why this URL cannot be a database setting, or None. It must be set and read by libpq as written, so a
        bad one fails at startup, not at connect."""
        if self.text == "":
            return "is not set"
        if not self.is_unambiguous:
            return f"is not a usable database url: {self.redacted()}"
        return None

    @property
    def is_unambiguous(self) -> bool:
        """Whether libpq parses the text and cannot have read part of the password as another field."""
        return self._fields is not None and not self._may_split(self._fields)

    def redacted(self) -> str:
        """user@host:port/dbname without the password, or a placeholder when the fields cannot be trusted."""
        if self._fields is None:
            return _UNPARSEABLE
        if self._may_split(self._fields):
            return _AMBIGUOUS
        get = self._fields.get
        return f"{get('user', '')}@{get('host', '')}:{get('port', '')}/{get('dbname', '')}"

    @override
    def __repr__(self) -> str:
        return f"DbUrl({self.redacted()!r})"

    @staticmethod
    def _parse(text: str) -> Mapping[str, str] | None:
        try:
            parsed = conninfo.conninfo_to_dict(text)
        # A percent-escape that is not UTF-8, such as %FF, fails while the driver decodes it, outside psycopg.Error.
        except (psycopg.Error, UnicodeError):
            return None
        return MappingProxyType({key: str(value) for key, value in parsed.items()})

    def _may_split(self, fields: Mapping[str, str]) -> bool:
        """The shape rule for a URI. libpq takes the user info up to the first @ unless a / comes first, and applies
        query parameters after the URI parts, so a later parameter can overwrite a field that held part of the
        password; the parsed fields cannot show that, the raw text can. A URI passes only with at most one @, no /
        or ? before it, and a port of digits. A URI with no @ whose password is all digits still passes, because it
        reads as a valid host:port (postgresql://app:12345/dure).

        A key=value string is not checked. A value ends at a space unless quoted, but libpq keeps the last of a
        repeated keyword, so text after the password can still become another field: in "user=app password=abc
        user=SECRETPART" the user is SECRETPART. That reads the same as a valid string, so it cannot be detected
        here and such a string is shown as libpq parses it."""
        if not self.text.startswith(_URI_PREFIXES):
            return False
        after_prefix = self.text.split("://", 1)[1]
        user_info, at, _ = after_prefix.partition("@")
        return (
            after_prefix.count("@") > 1
            or (at != "" and any(sep in user_info for sep in "/?"))
            or _PORT_LIST.fullmatch(fields.get("port", "")) is None
        )


def _require_db_url(url: DbUrl, env: str) -> None:
    if (problem := url.setting_problem()) is not None:
        raise ValueError(f"{env} {problem}")


APP_URL_ENV = "DURE_DB_URL"


@dataclass(frozen=True)
class DbSettings:
    """The serving process's database URL: app connects as dure_app, the restricted role that serves requests."""

    app: DbUrl

    def __post_init__(self) -> None:
        _require_db_url(self.app, APP_URL_ENV)

    @classmethod
    def from_env(cls) -> DbSettings:
        return cls(app=DbUrl.from_env(APP_URL_ENV))


# Operator commands connect with this; a process that serves requests never reads it.
MIGRATOR_URL_ENV = "DURE_MIGRATOR_DB_URL"


@dataclass(frozen=True)
class OperatorSettings:
    """The operator commands' database URL: migrator connects as the table owner."""

    migrator: DbUrl

    def __post_init__(self) -> None:
        _require_db_url(self.migrator, MIGRATOR_URL_ENV)

    @classmethod
    def from_env(cls) -> OperatorSettings:
        return cls(migrator=DbUrl.from_env(MIGRATOR_URL_ENV))

    @property
    def migrator_url(self) -> str:
        """The connection string itself, password included, for connect()."""
        return self.migrator.text


# Postgres takes its timeouts in whole milliseconds up to INT_MAX, and 0 means no limit, so a value below 1 ms
# would silently turn the limit off.
SERVER_TIMEOUT_MIN_S = 0.001
SERVER_TIMEOUT_MAX_S = 2_147_483.647


@dataclass(frozen=True)
class PoolSettings:
    """The per-process connection pool. A deployment may lower the sizes to stay under the server's connection
    limit. The three server timeouts are the same for every request, so they are session settings on each
    pooled connection:
    - lock_timeout_s bounds every row and advisory lock wait.
    - statement_timeout_s bounds one statement, its lock waits included, so it must be above lock_timeout_s
      for a lock wait to end as a lock timeout.
    - idle_in_transaction_timeout_s ends the session of a transaction that stays open with no statement
      running, so a stalled write cannot hold the release lock longer than that.

    transaction_timeout_s bounds a whole transaction that keeps running short statements. The store enforces
    it, not the server, because Postgres has transaction_timeout only from 17: no statement starts after it.
    """

    min_size: int = 1
    max_size: int = 10
    checkout_timeout_s: float = 5.0
    lock_timeout_s: float = 5.0
    statement_timeout_s: float = 30.0
    idle_in_transaction_timeout_s: float = 30.0
    transaction_timeout_s: float = 60.0

    def __post_init__(self) -> None:
        server_timeout_problems = {
            name: _finite_problem(name, value, ">=", SERVER_TIMEOUT_MIN_S, maximum=SERVER_TIMEOUT_MAX_S)
            for name, value in (
                ("lock_timeout_s", self.lock_timeout_s),
                ("statement_timeout_s", self.statement_timeout_s),
                ("idle_in_transaction_timeout_s", self.idle_in_transaction_timeout_s),
            )
        }
        # The two are compared only when each is a number within its own limits; otherwise its own problem says enough.
        lock_wait_is_comparable = (
            server_timeout_problems["lock_timeout_s"] is None and server_timeout_problems["statement_timeout_s"] is None
        )
        _refuse(
            "pool settings",
            [
                _below_one_problem("max_size", self.max_size),
                _unless(0 <= self.min_size <= self.max_size, "min_size must be between 0 and max_size"),
                _finite_problem("checkout_timeout_s", self.checkout_timeout_s, ">", 0),
                _finite_problem("transaction_timeout_s", self.transaction_timeout_s, ">", 0),
                *server_timeout_problems.values(),
                _unless(
                    not lock_wait_is_comparable or self.statement_timeout_s > self.lock_timeout_s,
                    "statement_timeout_s must be above lock_timeout_s, so a lock wait ends as a lock timeout",
                ),
            ],
        )


# The only host values for which the MCP SDK checks the Host header (DNS rebinding protection).
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


def _is_loopback_spelling(host: str) -> bool:
    """Whether host names the loopback interface in any spelling, such as LOCALHOST, [::1] or 127.0.0.2."""
    host = host.strip()
    if host.lower().rstrip(".") == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.removeprefix("[").removesuffix("]")).is_loopback
    except ValueError:
        return False


PORT_ENV = "DURE_PORT"
ALLOWED_HOSTS_ENV = "DURE_ALLOWED_HOSTS"
ALLOWED_ORIGINS_ENV = "DURE_ALLOWED_ORIGINS"
MAX_REQUEST_BODY_ENV = "DURE_MAX_REQUEST_BODY_BYTES"
REQUEST_TIME_LIMIT_ENV = "DURE_REQUEST_TIME_LIMIT_S"
MAX_CONCURRENT_REQUESTS_ENV = "DURE_MAX_CONCURRENT_REQUESTS"
LOG_LEVEL_ENV = "DURE_LOG_LEVEL"

# The level names of the standard logging module. Not its numbers, and not NOTSET, which would make the engine's
# loggers inherit the root's WARNING.
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
_LOG_LEVELS: tuple[str, ...] = get_args(LogLevel)
DEFAULT_LOG_LEVEL: LogLevel = "INFO"

# A model call with less time than this left before its request's time limit is not sent: it would most likely be cut
# off once sent, and be charged its whole reservation for no answer. A chat answer takes seconds; an embedding
# answers well within its minimum.
CHAT_MIN_SECONDS_LEFT = 5.0
EMBED_MIN_SECONDS_LEFT = 2.0

_MAX_PORT = 65535

# A lowercase name, IPv4 address or bracketed IPv6 address. nginx lowercases $host, and the SDK compares exactly,
# so an upper-case entry could never match.
_HOST = r"(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*|\[[0-9a-f:.]+\])"
_ALLOWED_HOST = re.compile(_HOST)
_HOST_WITH_PORT = re.compile(_HOST + r":[0-9]+")
# An Origin header has no path and no trailing slash, and keeps a port other than 443. Only https: a team
# deployment is reached through TLS.
_ALLOWED_ORIGIN = re.compile("https://" + _HOST + r"(?::[0-9]+)?")
# The SDK matches an entry ending in ":*" only when the header has a port after the colon, and does not check that
# it is a number. A Host from nginx never has a port, and a browser leaves :443 out of Origin, so such an entry
# would refuse the normal request.
_ANY_PORT = ":*"


def _allowed_host_problem(host: str) -> str | None:
    if host.endswith(_ANY_PORT):
        return "uses ':*', which matches only a Host header with a port, and the proxy forwards none"
    if _HOST_WITH_PORT.fullmatch(host) is not None:
        return "has a port, but the proxy forwards nginx's $host, which never has one"
    if _ALLOWED_HOST.fullmatch(host) is None:
        return "is not a lowercase host name or address"
    return None


def _allowed_origin_problem(origin: str) -> str | None:
    if origin.endswith(_ANY_PORT):
        return "uses ':*', which matches only an Origin header with a port, and a browser leaves :443 out"
    if _ALLOWED_ORIGIN.fullmatch(origin) is None:
        return "is not https://host or https://host:port"
    return None


@dataclass(frozen=True)
class ServerSettings:
    """The HTTP server's settings.

    host: the address the server is meant to be reached at. The MCP app uses it for its Host header check.
    Only for exactly "127.0.0.1", "localhost" or "::1" does it accept only loopback Host headers (DNS
    rebinding protection); for any other value it does no Host check. So an empty host, or another spelling of
    loopback (LOCALHOST, [::1], 127.0.0.2), is refused: each would turn the check off without looking like it.
    dure-serve binds to it. from_env does not read it: a team deployment keeps the loopback bind and is reached
    through a TLS reverse proxy. port is the TCP port dure-serve listens on.

    allowed_hosts and allowed_origins: the Host and Origin header values the proxy forwards, such as
    "mem.example.com" and "https://mem.example.com". When set, the MCP route accepts only these, in place of the
    loopback ones, and answers any other Host with 421 and any other Origin with 403. A request without an Origin
    header, as MCP clients outside a browser send it, is not checked for one. A host takes no port, because nginx
    forwards $host, which has none; an origin may name one, because a browser keeps a port other than 443 in
    Origin. Neither takes ":*", which the SDK matches only when the header has a port.

    max_request_body_bytes bounds the body of an MCP request (413 above it). request_time_limit_s bounds how long
    a caller waits for a response to start (504 after it); it does not stop every kind of work the request started,
    see adapters/mcp/time_limit.py. max_concurrent_requests bounds the requests in flight at once (503 above it, see
    adapters/mcp/request_cap.py); the default is above the burst of 80 requests a team server is sized for.

    log_level is the level the engine's own loggers and the HTTP server's log at; libraries stay at WARNING. from_env
    reads the name in any case.
    """

    host: str = "127.0.0.1"
    port: int = 8000
    allowed_hosts: tuple[str, ...] = ()
    allowed_origins: tuple[str, ...] = ()
    max_request_body_bytes: int = 4 * 1024 * 1024  # the MCP SDK's own default
    request_time_limit_s: float = 120.0
    max_concurrent_requests: int = 128
    log_level: LogLevel = DEFAULT_LOG_LEVEL

    def __post_init__(self) -> None:
        _refuse(
            "server settings",
            [
                self._host_problem(),
                _unless(
                    1 <= self.port <= _MAX_PORT, f"{PORT_ENV} must be between 1 and {_MAX_PORT}, got {self.port}"
                ),
                *(
                    f"{ALLOWED_HOSTS_ENV} entry {host!r} {problem}"
                    for host in self.allowed_hosts
                    if (problem := _allowed_host_problem(host)) is not None
                ),
                *(
                    f"{ALLOWED_ORIGINS_ENV} entry {origin!r} {problem}"
                    for origin in self.allowed_origins
                    if (problem := _allowed_origin_problem(origin)) is not None
                ),
                # Origins alone would turn the Host check on with no allowed host, and every request would get 421.
                _unless(
                    len(self.allowed_origins) == 0 or len(self.allowed_hosts) > 0,
                    f"{ALLOWED_ORIGINS_ENV} is set but {ALLOWED_HOSTS_ENV} is not",
                ),
                _below_one_problem(MAX_REQUEST_BODY_ENV, self.max_request_body_bytes),
                _finite_problem(REQUEST_TIME_LIMIT_ENV, self.request_time_limit_s, ">", 0),
                _below_one_problem(MAX_CONCURRENT_REQUESTS_ENV, self.max_concurrent_requests),
                _unless(
                    self.log_level in _LOG_LEVELS,
                    f"{LOG_LEVEL_ENV} must be one of {', '.join(_LOG_LEVELS)}, got {self.log_level!r}",
                ),
            ],
        )

    def _host_problem(self) -> str | None:
        if not self.host.strip():
            return "ServerSettings.host is empty"
        if self.host not in LOOPBACK_HOSTS and _is_loopback_spelling(self.host):
            return (
                f"ServerSettings.host {self.host!r} is a loopback address but not one of {LOOPBACK_HOSTS}, "
                "so the MCP app would not check the Host header"
            )
        return None

    def time_limit_warning(self) -> str | None:
        """Why request_time_limit_s leaves no room for a chat call, or None. Such a limit is valid for the HTTP
        boundary, and the tests of the time limit use one, but in a server every chat call would be refused before it
        is sent (infra/upstage/paid_call.py), which looks like a provider outage. dure-serve logs it at startup."""
        if self.request_time_limit_s > CHAT_MIN_SECONDS_LEFT:
            return None
        return (
            f"{REQUEST_TIME_LIMIT_ENV}={self.request_time_limit_s} is not above the {CHAT_MIN_SECONDS_LEFT} s a chat "
            "call needs before its request's time limit, so every chat call will be refused before it is sent"
        )

    @classmethod
    def from_env(cls) -> ServerSettings:
        """Unset and empty both mean "not set" and keep the default."""
        defaults = cls()
        return cls(
            port=_env_number(PORT_ENV, int, defaults.port),
            allowed_hosts=_env_list(ALLOWED_HOSTS_ENV),
            allowed_origins=_env_list(ALLOWED_ORIGINS_ENV),
            max_request_body_bytes=_env_number(MAX_REQUEST_BODY_ENV, int, defaults.max_request_body_bytes),
            request_time_limit_s=_env_number(REQUEST_TIME_LIMIT_ENV, float, defaults.request_time_limit_s),
            max_concurrent_requests=_env_number(MAX_CONCURRENT_REQUESTS_ENV, int, defaults.max_concurrent_requests),
            log_level=_env_log_level(defaults.log_level),
        )


def _env_list(name: str) -> tuple[str, ...]:
    """A comma-separated list. An empty entry stays in, so validation reports it rather than dropping a typo."""
    raw = os.environ.get(name) or None
    return () if raw is None else tuple(item.strip() for item in raw.split(","))


def _env_log_level(default: LogLevel) -> LogLevel:
    """The level name in upper case, as logging spells it; operators also write it in lower case, as uvicorn does.
    Text that is not a level's name is passed on as it was written, so that ServerSettings, which refuses it, reports
    what the operator wrote."""
    raw = os.environ.get(LOG_LEVEL_ENV) or None
    if raw is None:
        return default
    return cast(LogLevel, raw.upper() if raw.upper() in _LOG_LEVELS else raw)


def _env_number[N: (int, float), D](name: str, parse: Callable[[str], N], default: D) -> N | D:
    raw = os.environ.get(name) or None
    if raw is None:
        return default
    try:
        return parse(raw)
    except ValueError:
        raise ValueError(f"{name} cannot be read as {parse.__name__}: {raw!r}") from None


LLM_KEY_ENV = "UPSTAGE_API_KEY"
LLM_BUDGET_ENV = "DURE_LLM_BUDGET_USD"


@dataclass(frozen=True)
class UpstageEndpoint:
    """An Upstage API key and the base URL it is sent to. It cannot exist with a key that cannot go in a header, or
    with a URL the key must not be sent to: the key goes out as a Bearer header, so the URL must be https; plain http
    is allowed only to a loopback host, for a test server on the same machine. The URL has no whitespace, no character
    that is not printable and no @ in any spelling, so it holds no user info. It may still hold a secret written
    another way, such as a key in the query, so a message about a refused URL never shows the URL: at most which
    scheme it has, its host, and where a bad character stands. The settings of each model client hold one."""

    api_key: str = field(repr=False)
    base_url: str = "https://api.upstage.ai/v1"

    def __post_init__(self) -> None:
        _refuse("Upstage endpoint", [self._key_problem(), self._base_url_problem()])

    @classmethod
    def from_env(cls) -> Self:
        """The key in UPSTAGE_API_KEY, sent to the default URL."""
        return cls(os.environ.get(LLM_KEY_ENV, "").strip())  # secret files often end with a newline

    def _key_problem(self) -> str | None:
        """httpx2 takes a key with a line break or a space until the request is sent, and a non-ASCII key raises
        UnicodeEncodeError, not a transport error, so the key is checked up front. The message leaves the key out."""
        if not self.api_key:  # truthiness on purpose: a caller outside the type checker may pass None
            return f"the API key is empty: check {LLM_KEY_ENV}"
        if not self.api_key.isascii() or not self.api_key.isprintable() or " " in self.api_key:
            return f"the API key has whitespace, control or non-ASCII characters: check {LLM_KEY_ENV}"
        return None

    def _base_url_problem(self) -> str | None:
        """Why base_url is refused, or None. The text is checked before it is parsed, because a parser reads a URL
        with such characters in its own way."""
        return self._base_url_text_problem() or self._base_url_parts_problem()

    def _base_url_text_problem(self) -> str | None:
        """Why base_url has a character no base URL may have, anywhere in it, or None."""
        base_url = self.base_url
        # Checked on the text, so it does not matter where a URL parser would end the host. httpx2 would send user
        # info as Basic auth in place of the Bearer header, so the key would not be sent at all. %40 and a character
        # that normalizes to @, such as the fullwidth one, are no user info to a parser, but they are refused too: a
        # later message shows the host, and what a parser takes for the host of such a URL may be a user name.
        spelled_out = unicodedata.normalize("NFKC", base_url)
        if "@" in spelled_out or "%40" in spelled_out:
            return (
                "base_url has an @ (as written, as %40, or as a character that reads as one), which a URL reader takes "
                "as the end of user info; the URL is not shown because user info may hold a secret"
            )
        # httpx2 would percent-encode whitespace and unprintable characters into another URL and send the key there
        # without a word; refuse them where they are read.
        for position, character in enumerate(base_url, start=1):
            where = f"at character {position} of {len(base_url)}"
            if character.isspace():
                return f"base_url has whitespace in it, {where}"
            if not character.isprintable():
                return (
                    "base_url has a character that is not printable, such as a control or zero-width character: "
                    f"U+{ord(character):04X} {where}"
                )
        return None

    def _base_url_parts_problem(self) -> str | None:
        """Why base_url, once split, does not name a place the key may go, or None."""
        try:
            parts = urllib.parse.urlsplit(self.base_url)
        except ValueError:  # brackets that hold no IPv6 address, such as https://[::1
            return "base_url cannot be read as a URL: check the host and any brackets around it"
        host = parts.hostname or ""
        try:
            _ = parts.port  # a bad port raises here, not at the first call
        except ValueError:
            written = self._written_port(parts)
            problem = "is out of the range 0 to 65535" if written.isdigit() else "is not a number"
            return f"base_url has a port that {problem}, after the host {host!r}"
        if host == "" or not (parts.scheme == "https" or (parts.scheme == "http" and _is_loopback_spelling(host))):
            return (
                "base_url must be an https URL (http only to a loopback host), "
                f"got {self._scheme_kind(parts.scheme)} and the host {host!r}"
            )
        return None

    @staticmethod
    def _scheme_kind(scheme: str) -> str:
        """The scheme in words. One that is not http or https is not quoted: what a parser takes for the scheme of
        a mistyped URL is whatever stands before its first colon."""
        if scheme in ("https", "http"):
            return f"the scheme {scheme}"
        return "no scheme" if scheme == "" else "another scheme"

    @staticmethod
    def _written_port(parts: urllib.parse.SplitResult) -> str:
        """The port as written in the URL, after the host (or after the brackets of an IPv6 host), or "" for none.
        It reads the whole netloc as host and port, which holds only because _base_url_text_problem runs first and
        refuses a URL with an @, so there is no user info to skip."""
        host_and_port = parts.netloc
        if host_and_port.startswith("["):
            host_and_port = host_and_port.partition("]")[2]
        return host_and_port.partition(":")[2]


@dataclass(frozen=True)
class LlmSettings:
    """The LLM client's settings: the endpoint, the cost cap in USD (None, no cap, is for development only), the
    model, the request timeout and the concurrency limits. Only the key and the cap are read from the environment; the
    rest keep their defaults unless built in code. The concurrency limits are per process: the provider's rate limit is
    per API key, so max_concurrent_per_key caps all orgs together, and max_concurrent_per_org keeps one org from taking
    it all.

    max_connections bounds the model HTTP client's connections, open and kept alive (connection_limit). None, the
    default, follows max_concurrent_per_key: the key slots already bound the calls in flight, so the client needs one
    connection per slot. A value below max_concurrent_per_key is refused: the calls over it would wait inside the
    client for a connection, a wait that counts as model time and ends as a failure after timeout, and the per-key
    limit would not take effect. A larger value is allowed, for a client that more than one key's calls share."""

    endpoint: UpstageEndpoint
    budget_usd: float | None
    model: str = "solar-mini-4-5"
    max_tokens: int = 2048
    timeout: float = 60.0  # seconds per request
    max_concurrent_per_org: int = 4
    max_concurrent_per_key: int = 8
    max_connections: int | None = None

    def __post_init__(self) -> None:
        _refuse(
            "LLM settings",
            [
                # Truthiness on purpose: a caller outside the type checker may pass None.
                _unless(bool(self.model), "model is empty"),
                _finite_problem("timeout", self.timeout, ">", 0),
                None if self.budget_usd is None else _finite_problem(LLM_BUDGET_ENV, self.budget_usd, ">=", 0),
                # A limit of 0 would make every call wait forever for a slot.
                _below_one_problem("max_concurrent_per_org", self.max_concurrent_per_org),
                _below_one_problem("max_concurrent_per_key", self.max_concurrent_per_key),
                _unless(
                    self.connection_limit >= self.max_concurrent_per_key,
                    f"max_connections ({self.max_connections}) is below max_concurrent_per_key "
                    f"({self.max_concurrent_per_key}): the calls over it would wait for a connection inside the client",
                ),
            ],
        )

    @property
    def connection_limit(self) -> int:
        """How many connections the model HTTP client may hold, open and kept alive."""
        return self.max_concurrent_per_key if self.max_connections is None else self.max_connections

    @classmethod
    def from_env(cls) -> LlmSettings:
        """Unset and empty both mean "no cap"."""
        return cls(UpstageEndpoint.from_env(), budget_usd=_env_number(LLM_BUDGET_ENV, float, None))


@dataclass(frozen=True)
class EmbedSettings:
    """The embedding client's settings: the endpoint and the request timeout.

    Only the key is read from the environment, the same one as LlmSettings. The embedder has no cost cap or
    concurrency limits of its own: its caller passes it the LLM's PaidCalls, which holds the cap and the limits.
    """

    endpoint: UpstageEndpoint
    timeout: float = 30.0  # seconds per request

    def __post_init__(self) -> None:
        _refuse("embedding settings", [_finite_problem("timeout", self.timeout, ">", 0)])

    @classmethod
    def from_env(cls) -> EmbedSettings:
        return cls(UpstageEndpoint.from_env())

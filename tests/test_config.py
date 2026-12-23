"""DbUrl parses a connection string once and shows it without the password. The settings objects hold one,
and refuse an empty URL, however it was given, and one libpq may read differently from how it is written.
LlmSettings refuses an empty or unsendable key and a budget that is not a finite non-negative number, and hides
the key. EmbedSettings reads the same key and refuses a batch size the provider would not take. ServerSettings reads
the deployment host, origin and request limits, keeps the loopback bind and refuses a value that could never match
or would turn a limit off."""

import math
from collections.abc import Callable

import pytest
from psycopg import conninfo

from dure_mem.config import (
    EMBED_PASSAGE_MODEL,
    EMBED_QUERY_MODEL,
    DbSettings,
    DbUrl,
    EmbedSettings,
    LlmSettings,
    OperatorSettings,
    ServerSettings,
    llm_api_key_problem,
)

CLEAN = "postgresql://dure_migrator:s3cret-9q8w@db.internal:5432/dure"
SPLIT = "postgresql://app:pa@ss@db.internal:5432/dure"


def test_settings_refuse_an_empty_url() -> None:
    with pytest.raises(ValueError, match=r"^DURE_DB_URL is not set$"):
        DbSettings(app=DbUrl(""))


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_from_env_refuses_a_missing_url(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv("DURE_DB_URL", raising=False)
    else:
        monkeypatch.setenv("DURE_DB_URL", value)
    with pytest.raises(ValueError, match=r"^DURE_DB_URL is not set$"):
        DbSettings.from_env()


def test_operator_settings_refuse_an_empty_url() -> None:
    with pytest.raises(ValueError, match=r"^DURE_MIGRATOR_DB_URL is not set$"):
        OperatorSettings(migrator=DbUrl(""))


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_operator_from_env_refuses_a_missing_url(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv("DURE_MIGRATOR_DB_URL", raising=False)
    else:
        monkeypatch.setenv("DURE_MIGRATOR_DB_URL", value)
    with pytest.raises(ValueError, match=r"^DURE_MIGRATOR_DB_URL is not set$"):
        OperatorSettings.from_env()


def test_settings_refuse_a_url_split_inside_the_password() -> None:
    with pytest.raises(ValueError) as caught:
        DbSettings(app=DbUrl(SPLIT))

    assert str(caught.value) == f"DURE_DB_URL is not a usable database url: {AMBIGUOUS}"


def test_operator_settings_refuse_a_url_split_inside_the_password(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DURE_MIGRATOR_DB_URL", SPLIT)

    with pytest.raises(ValueError) as caught:
        OperatorSettings.from_env()

    assert str(caught.value) == f"DURE_MIGRATOR_DB_URL is not a usable database url: {AMBIGUOUS}"


def test_settings_refuse_an_unparseable_url() -> None:
    with pytest.raises(ValueError) as caught:
        DbSettings(app=DbUrl("postgresql://app:s3cret@[bad"))

    assert str(caught.value) == "DURE_DB_URL is not a usable database url: <unparseable database url>"


def test_operator_settings_repr_hides_the_password() -> None:
    settings = OperatorSettings(migrator=DbUrl(CLEAN))

    assert repr(settings) == "OperatorSettings(migrator=DbUrl('dure_migrator@db.internal:5432/dure'))"


def test_operator_settings_give_connect_the_whole_url() -> None:
    assert OperatorSettings(migrator=DbUrl(CLEAN)).migrator_url == CLEAN


AMBIGUOUS = "<ambiguous database url: percent-encode @, / and ? anywhere in the url>"


@pytest.mark.parametrize(
    ("url", "fragment"),
    [
        # More than one @.
        ("postgresql://app:pa@ss@db.internal:5432/dure", "ss"),
        ("postgresql://app:pa@s3cret:9876@db.internal/dure?port=5432", "s3cret"),
        # A / before the @.
        ("postgresql://app:12/ss@db.internal:5432/dure", "12"),
        ("postgresql://app:9876/s3cret@db.internal:5432/?dbname=dure", "9876"),
        ("postgresql://app:8080/s3cret?password=x@db.internal:5432/dure", "s3cret"),
        # A ? before the @.
        ("postgresql://db.internal?user=app&password=s3cret@123", "s3cret"),
        # A port that is not digits.
        ("postgresql://app:secret", "secret"),
        ("postgresql://app:s3cret/dure", "s3cret"),
        ("postgresql://app:pa/ss?host=db.internal", "pa"),
        # More than one of the above.
        ("postgresql://app:pa/ss@db.internal:5432/dure", "pa"),
        ("postgresql://app:pa/s3cret@db.internal:5432/?dbname=dure", "pa"),
    ],
    ids=[
        "two-at-signs",
        "two-at-signs-port-overwritten",
        "slash-after-digits",
        "slash-dbname-overwritten",
        "slash-password-parameter",
        "query-before-at-sign",
        "no-at-sign",
        "no-at-sign-with-dbname",
        "no-at-sign-host-parameter",
        "slash",
        "slash-port-and-dbname",
    ],
)
def test_db_url_hides_a_url_split_inside_the_password(url: str, fragment: str) -> None:
    # libpq puts part of the password in a field other than the password; checking that first keeps the case real.
    parts = conninfo.conninfo_to_dict(url)
    others = [str(value) for key, value in parts.items() if key != "password"]
    assert any(fragment in value for value in others)

    db_url = DbUrl(url)

    assert db_url.redacted() == AMBIGUOUS
    assert db_url.is_unambiguous is False


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("postgresql://app:pa:ss@db.internal:5432/dure", "app@db.internal:5432/dure"),
        ("postgresql://app:pa%40s%2Fs@db.internal:5432/dure", "app@db.internal:5432/dure"),
        ("postgresql://app%40corp:s3cret@db.internal/dure", "app@corp@db.internal:/dure"),
        ("postgres://app:s3cret@db.internal/dure", "app@db.internal:/dure"),
        ("postgresql://app:s3cret@[2001:db8::1]:5432/dure", "app@2001:db8::1:5432/dure"),
        ("postgresql://app:s3cret@db1:5432,db2:/dure", "app@db1,db2:5432,/dure"),
        ("postgresql://app:s3cret@%2Fvar%2Frun%2Fpostgresql/dure", "app@/var/run/postgresql:/dure"),
        ("postgresql:///dure?host=/var/run/postgresql&user=app&password=s3cret", "app@/var/run/postgresql:/dure"),
        ("host=/var/run/postgresql user=app password=s3cret dbname=dure", "app@/var/run/postgresql:/dure"),
        ("host=db.internal user=app@corp password=s3cret dbname=dure", "app@corp@db.internal:/dure"),
    ],
    ids=[
        "colon-in-password",
        "escaped-password",
        "escaped-at-sign-in-user",
        "short-prefix",
        "ipv6-host",
        "two-hosts",
        "socket-dir-url",
        "socket-dir-parameter",
        "socket-dir-keywords",
        "at-sign-in-keyword-user",
    ],
)
def test_db_url_shows_a_clean_url_without_its_password(url: str, expected: str) -> None:
    db_url = DbUrl(url)

    assert db_url.redacted() == expected
    assert db_url.is_unambiguous is True


@pytest.mark.parametrize(
    "url",
    ["postgresql://app:s3cret@[bad", "postgresql://localhost/%FF", "postgresql://app:%FF@localhost/dure"],
    ids=["bad-ipv6-host", "non-utf8-dbname", "non-utf8-password"],
)
def test_db_url_hides_an_unparseable_url(url: str) -> None:
    db_url = DbUrl(url)

    assert db_url.redacted() == "<unparseable database url>"
    assert db_url.is_unambiguous is False


def test_settings_refuse_an_at_sign_in_a_query_parameter_and_say_to_encode_it_anywhere() -> None:
    # libpq reads this URL fine, but the shape rule cannot tell it from a split password, so it is refused and
    # the message must not point at the user and password only.
    url = "postgresql://app:s3cret@db.internal:5432/dure?application_name=a@b"
    assert conninfo.conninfo_to_dict(url)["application_name"] == "a@b"

    with pytest.raises(ValueError) as caught:
        DbSettings(app=DbUrl(url))

    assert str(caught.value) == (
        "DURE_DB_URL is not a usable database url: "
        "<ambiguous database url: percent-encode @, / and ? anywhere in the url>"
    )


def test_db_url_cannot_see_a_repeated_keyword_in_a_key_value_string() -> None:
    # A documented limit: libpq keeps the last of a repeated keyword, so text written after the password can
    # become the user name, and nothing in the parsed fields or the raw text tells it from a valid string.
    url = "host=127.0.0.1 user=dure_migrator password=abc user=SECRETPART dbname=dure"

    db_url = DbUrl(url)

    assert db_url.is_unambiguous is True
    assert db_url.redacted() == "SECRETPART@127.0.0.1:/dure"


def test_db_url_repr_hides_the_password() -> None:
    assert repr(DbUrl(CLEAN)) == "DbUrl('dure_migrator@db.internal:5432/dure')"


def test_db_url_repr_hides_a_url_split_inside_the_password() -> None:
    assert repr(DbUrl(SPLIT)) == f"DbUrl({AMBIGUOUS!r})"


@pytest.fixture
def llm_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    monkeypatch.setenv("UPSTAGE_API_KEY", "test-key")
    monkeypatch.delenv("DURE_LLM_BUDGET_USD", raising=False)
    return monkeypatch


@pytest.mark.parametrize("value", ["nan", "inf", "-1", "abc"])
def test_llm_from_env_rejects_a_budget_that_is_not_a_finite_non_negative_number(
    llm_env: pytest.MonkeyPatch, value: str
) -> None:
    llm_env.setenv("DURE_LLM_BUDGET_USD", value)
    with pytest.raises(ValueError, match="DURE_LLM_BUDGET_USD"):
        LlmSettings.from_env()


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_llm_from_env_without_a_budget_has_no_cap(llm_env: pytest.MonkeyPatch, value: str | None) -> None:
    if value is not None:
        llm_env.setenv("DURE_LLM_BUDGET_USD", value)
    assert LlmSettings.from_env().budget_usd is None


def test_llm_from_env_reads_the_budget(llm_env: pytest.MonkeyPatch) -> None:
    llm_env.setenv("DURE_LLM_BUDGET_USD", "2.5")
    assert LlmSettings.from_env().budget_usd == 2.5


@pytest.mark.parametrize("value", [None, "", "\n"], ids=["unset", "empty", "newline"])
def test_llm_from_env_names_a_missing_key(llm_env: pytest.MonkeyPatch, value: str | None) -> None:
    if value is None:
        llm_env.delenv("UPSTAGE_API_KEY")
    else:
        llm_env.setenv("UPSTAGE_API_KEY", value)
    with pytest.raises(ValueError, match="UPSTAGE_API_KEY"):
        LlmSettings.from_env()


@pytest.mark.parametrize("key", ["abc def", "abc\tdef", "ключ", "abc\x00"], ids=["space", "tab", "non-ascii", "control"])
def test_llm_settings_refuse_a_key_that_cannot_be_sent_and_name_the_variable(key: str) -> None:
    with pytest.raises(ValueError, match="UPSTAGE_API_KEY"):
        LlmSettings(api_key=key, budget_usd=None)


@pytest.mark.parametrize("key", ["", "test-key\n", "test-key\r\n", "test key", "test\tkey", "test-kéy"])
def test_llm_settings_refuse_a_key_that_cannot_go_in_a_header_without_showing_it(key: str) -> None:
    with pytest.raises(ValueError) as e:
        LlmSettings(api_key=key, budget_usd=None)
    assert "test" not in str(e.value)


def test_llm_api_key_problem_accepts_a_printable_ascii_key() -> None:
    assert llm_api_key_problem("up_abc-123.XYZ") is None


def test_llm_from_env_strips_a_trailing_newline_from_the_key(llm_env: pytest.MonkeyPatch) -> None:
    llm_env.setenv("UPSTAGE_API_KEY", "test-key\n")
    assert LlmSettings.from_env().api_key == "test-key"


@pytest.mark.parametrize("budget", [float("nan"), float("inf"), -1.0])
def test_llm_settings_built_in_code_follow_the_same_budget_rule(budget: float) -> None:
    with pytest.raises(ValueError, match="DURE_LLM_BUDGET_USD"):
        LlmSettings(api_key="test-key", budget_usd=budget)


def test_llm_settings_repr_hides_the_key() -> None:
    assert "s3cret-key" not in repr(LlmSettings(api_key="s3cret-key", budget_usd=1.0))


def test_llm_settings_default_to_solar_mini_and_its_limits() -> None:
    settings = LlmSettings(api_key="test-key", budget_usd=None)
    assert (settings.model, settings.base_url, settings.max_tokens, settings.timeout) == (
        "solar-mini-4-5",
        "https://api.upstage.ai/v1",
        2048,
        60.0,
    )
    assert (settings.max_concurrent_per_org, settings.max_concurrent_per_key) == (4, 8)


@pytest.mark.parametrize("limit", [0, -1])
def test_llm_settings_refuse_an_org_concurrency_limit_below_one(limit: int) -> None:
    """A limit of 0 would make every call wait forever for a slot."""
    with pytest.raises(ValueError, match="max_concurrent_per_org"):
        _ = LlmSettings(api_key="test-key", budget_usd=None, max_concurrent_per_org=limit)


@pytest.mark.parametrize("limit", [0, -1])
def test_llm_settings_refuse_a_key_concurrency_limit_below_one(limit: int) -> None:
    with pytest.raises(ValueError, match="max_concurrent_per_key"):
        _ = LlmSettings(api_key="test-key", budget_usd=None, max_concurrent_per_key=limit)


SERVER_ENV = (
    "DURE_PORT",
    "DURE_ALLOWED_HOSTS",
    "DURE_ALLOWED_ORIGINS",
    "DURE_MAX_REQUEST_BODY_BYTES",
    "DURE_REQUEST_TIME_LIMIT_S",
    "DURE_MAX_CONCURRENT_REQUESTS",
)


@pytest.fixture
def server_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in SERVER_ENV:
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.fixture
def deployed_env(server_env: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    server_env.setenv("DURE_ALLOWED_HOSTS", "mem.example.com, mem2.example.com")
    server_env.setenv("DURE_ALLOWED_ORIGINS", "https://mem.example.com")
    server_env.setenv("DURE_MAX_REQUEST_BODY_BYTES", "1048576")
    server_env.setenv("DURE_REQUEST_TIME_LIMIT_S", "30")
    server_env.setenv("DURE_MAX_CONCURRENT_REQUESTS", "64")
    server_env.setenv("DURE_PORT", "8100")
    return server_env


def test_server_settings_default_to_loopback_no_deployment_host_4_mib_120_seconds_and_128_requests() -> None:
    settings = ServerSettings()
    assert (settings.host, settings.port, settings.allowed_hosts, settings.allowed_origins) == ("127.0.0.1", 8000, (), ())
    assert (settings.max_request_body_bytes, settings.request_time_limit_s) == (4_194_304, 120.0)
    assert settings.max_concurrent_requests == 128


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_server_from_env_without_the_variables_keeps_the_defaults(
    server_env: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is not None:
        for name in SERVER_ENV:
            server_env.setenv(name, value)
    assert ServerSettings.from_env() == ServerSettings()


def test_server_from_env_reads_the_deployment_hosts(deployed_env: pytest.MonkeyPatch) -> None:
    assert ServerSettings.from_env().allowed_hosts == ("mem.example.com", "mem2.example.com")


def test_server_from_env_reads_the_deployment_origins(deployed_env: pytest.MonkeyPatch) -> None:
    assert ServerSettings.from_env().allowed_origins == ("https://mem.example.com",)


def test_server_from_env_reads_the_request_limits(deployed_env: pytest.MonkeyPatch) -> None:
    settings = ServerSettings.from_env()
    assert (settings.max_request_body_bytes, settings.request_time_limit_s) == (1_048_576, 30.0)


def test_server_from_env_reads_the_request_cap(deployed_env: pytest.MonkeyPatch) -> None:
    assert ServerSettings.from_env().max_concurrent_requests == 64


def test_server_from_env_reads_the_port(deployed_env: pytest.MonkeyPatch) -> None:
    assert ServerSettings.from_env().port == 8100


@pytest.mark.parametrize("port", [0, 65536])
def test_server_settings_refuse_a_port_outside_1_to_65535(port: int) -> None:
    with pytest.raises(ValueError, match="DURE_PORT"):
        _ = ServerSettings(port=port)


def test_server_from_env_keeps_the_loopback_bind_on_a_deployment(deployed_env: pytest.MonkeyPatch) -> None:
    assert ServerSettings.from_env().host == "127.0.0.1"


@pytest.mark.parametrize("value", ["4MiB", "1.5", "lots"])
def test_server_from_env_names_a_body_size_that_is_not_a_whole_number(
    server_env: pytest.MonkeyPatch, value: str
) -> None:
    server_env.setenv("DURE_MAX_REQUEST_BODY_BYTES", value)
    with pytest.raises(ValueError, match="DURE_MAX_REQUEST_BODY_BYTES"):
        ServerSettings.from_env()


@pytest.mark.parametrize("value", ["fast", "30s"])
def test_server_from_env_names_a_time_limit_that_is_not_a_number(server_env: pytest.MonkeyPatch, value: str) -> None:
    server_env.setenv("DURE_REQUEST_TIME_LIMIT_S", value)
    with pytest.raises(ValueError, match="DURE_REQUEST_TIME_LIMIT_S"):
        ServerSettings.from_env()


@pytest.mark.parametrize("value", ["many", "1.5", "64 requests"])
def test_server_from_env_names_a_request_cap_that_is_not_a_whole_number(
    server_env: pytest.MonkeyPatch, value: str
) -> None:
    server_env.setenv("DURE_MAX_CONCURRENT_REQUESTS", value)
    with pytest.raises(ValueError, match="DURE_MAX_CONCURRENT_REQUESTS"):
        ServerSettings.from_env()


@pytest.mark.parametrize("cap", [0, -1])
def test_server_settings_refuse_a_request_cap_below_one(cap: int) -> None:
    with pytest.raises(ValueError, match="DURE_MAX_CONCURRENT_REQUESTS"):
        _ = ServerSettings(max_concurrent_requests=cap)


def test_server_settings_accept_a_request_cap_of_one() -> None:
    assert ServerSettings(max_concurrent_requests=1).max_concurrent_requests == 1


@pytest.mark.parametrize("size", [0, -1])
def test_server_settings_refuse_a_body_size_below_one_byte(size: int) -> None:
    with pytest.raises(ValueError, match="DURE_MAX_REQUEST_BODY_BYTES"):
        _ = ServerSettings(max_request_body_bytes=size)


@pytest.mark.parametrize("limit", [0.0, -1.0, float("nan"), float("inf")])
def test_server_settings_refuse_a_time_limit_that_is_not_finite_and_above_zero(limit: float) -> None:
    with pytest.raises(ValueError, match="DURE_REQUEST_TIME_LIMIT_S"):
        _ = ServerSettings(request_time_limit_s=limit)


@pytest.mark.parametrize("host", ["mem.example.com", "10.0.0.5", "[2001:db8::1]"])
def test_server_settings_accept_a_host_header_value(host: str) -> None:
    assert ServerSettings(allowed_hosts=(host,)).allowed_hosts == (host,)


# Each can never equal a Host header the proxy forwards, so every request would get 421.
@pytest.mark.parametrize(
    "host",
    ["", "Mem.example.com", "https://mem.example.com", "mem.example.com/", "mem example.com", "*", "*.example.com", "mem.example.com:"],
)
def test_server_settings_refuse_an_allowed_host_that_cannot_match_a_host_header(host: str) -> None:
    with pytest.raises(ValueError, match="DURE_ALLOWED_HOSTS"):
        _ = ServerSettings(allowed_hosts=(host,))


# nginx forwards $host, which never has a port, so an entry with one would get 421 on every request.
@pytest.mark.parametrize("host", ["mem.example.com:8443", "mem.example.com:443", "[2001:db8::1]:443", "10.0.0.5:8000"])
def test_server_settings_refuse_a_port_in_an_allowed_host(host: str) -> None:
    with pytest.raises(ValueError, match=r"DURE_ALLOWED_HOSTS entry .* has a port"):
        _ = ServerSettings(allowed_hosts=(host,))


# The SDK matches "base:*" only when a port follows, so a portless Host or Origin, the normal case on 443,
# would get 421 or 403.
@pytest.mark.parametrize("host", ["mem.example.com:*", "[2001:db8::1]:*"])
def test_server_settings_refuse_a_wildcard_port_in_an_allowed_host(host: str) -> None:
    with pytest.raises(ValueError, match=r"DURE_ALLOWED_HOSTS entry .* ':\*'"):
        _ = ServerSettings(allowed_hosts=(host,))


def test_server_settings_refuse_a_wildcard_port_in_an_allowed_origin() -> None:
    with pytest.raises(ValueError, match=r"DURE_ALLOWED_ORIGINS entry .* ':\*'"):
        _ = ServerSettings(allowed_hosts=("mem.example.com",), allowed_origins=("https://mem.example.com:*",))


# A browser keeps a port other than 443 in the Origin header, so an origin may name one.
@pytest.mark.parametrize("origin", ["https://mem.example.com", "https://mem.example.com:8443", "https://[2001:db8::1]:8443"])
def test_server_settings_accept_an_https_origin(origin: str) -> None:
    settings = ServerSettings(allowed_hosts=("mem.example.com",), allowed_origins=(origin,))
    assert settings.allowed_origins == (origin,)


# Plain http would put the token on the network in clear; the others can never equal an Origin header.
@pytest.mark.parametrize(
    "origin",
    ["http://mem.example.com", "mem.example.com", "https://mem.example.com/", "https://mem.example.com/mcp", "HTTPS://mem.example.com"],
)
def test_server_settings_refuse_an_origin_that_is_not_an_https_origin(origin: str) -> None:
    with pytest.raises(ValueError, match="DURE_ALLOWED_ORIGINS"):
        _ = ServerSettings(allowed_hosts=("mem.example.com",), allowed_origins=(origin,))


def test_server_settings_refuse_origins_without_hosts() -> None:
    """With an explicit Host check and no allowed host, every request would get 421."""
    with pytest.raises(ValueError, match="DURE_ALLOWED_HOSTS"):
        _ = ServerSettings(allowed_origins=("https://mem.example.com",))


def test_server_settings_list_every_problem_at_once() -> None:
    with pytest.raises(ValueError) as caught:
        _ = ServerSettings(max_request_body_bytes=0, request_time_limit_s=0.0)
    assert "DURE_MAX_REQUEST_BODY_BYTES" in str(caught.value)
    assert "DURE_REQUEST_TIME_LIMIT_S" in str(caught.value)


def test_embed_from_env_reads_the_llm_key_and_defaults_to_solar_embedding_2(llm_env: pytest.MonkeyPatch) -> None:
    settings = EmbedSettings.from_env()
    assert settings.api_key == "test-key"
    assert (EMBED_PASSAGE_MODEL, EMBED_QUERY_MODEL) == ("solar-embedding-2-passage", "solar-embedding-2-query")
    assert settings.batch_size == 100


def test_embed_settings_hide_the_key() -> None:
    assert "test-key" not in repr(EmbedSettings(api_key="test-key"))


@pytest.mark.parametrize("key", ["", "has space"])
def test_embed_settings_refuse_a_key_that_cannot_be_sent_and_name_the_variable(key: str) -> None:
    with pytest.raises(ValueError, match="UPSTAGE_API_KEY"):
        EmbedSettings(api_key=key)


@pytest.mark.parametrize("size", [0, 101])
def test_embed_settings_refuse_a_batch_size_outside_what_the_provider_takes(size: int) -> None:
    with pytest.raises(ValueError, match=f"batch_size must be within 1..100, got {size}"):
        EmbedSettings(api_key="test-key", batch_size=size)


def llm_settings(*, base_url: str = "https://api.upstage.ai/v1", timeout: float = 60.0) -> LlmSettings:
    return LlmSettings(api_key="test-key", budget_usd=None, base_url=base_url, timeout=timeout)


def embed_settings(*, base_url: str = "https://api.upstage.ai/v1", timeout: float = 30.0) -> EmbedSettings:
    return EmbedSettings(api_key="test-key", base_url=base_url, timeout=timeout)


type MakeSettings = Callable[..., LlmSettings | EmbedSettings]
ENDPOINT_SETTINGS = [pytest.param(llm_settings, id="llm"), pytest.param(embed_settings, id="embed")]


@pytest.mark.parametrize("make", ENDPOINT_SETTINGS)
@pytest.mark.parametrize(
    "base_url",
    [
        "",
        "api.upstage.ai/v1",
        "http://api.upstage.ai/v1",
        "http://other.example/v1",
        "ftp://api.upstage.ai/v1",
        "https:///v1",
    ],
)
def test_settings_refuse_an_endpoint_the_key_must_not_go_to(make: MakeSettings, base_url: str) -> None:
    with pytest.raises(ValueError, match="base_url must be an https URL"):
        make(base_url=base_url)


@pytest.mark.parametrize("make", ENDPOINT_SETTINGS)
@pytest.mark.parametrize(
    "base_url",
    [
        "https://api.upstage.ai/v1",
        "http://127.0.0.1:8080/v1",
        "http://localhost/v1",
        # Any spelling of loopback, not only the exact names the server's Host check takes.
        "http://[::1]:8080/v1",
        "http://LOCALHOST/v1",
        "http://127.0.0.2/v1",
    ],
)
def test_settings_take_https_or_plain_http_to_a_loopback_host(make: MakeSettings, base_url: str) -> None:
    make(base_url=base_url)


@pytest.mark.parametrize("make", ENDPOINT_SETTINGS)
@pytest.mark.parametrize(
    "base_url",
    [" https://api.upstage.ai/v1", "https://api.upstage.ai/v1\n", "https://api.upstage.ai/v1\t"],
    ids=["leading-space", "trailing-newline", "trailing-tab"],
)
def test_settings_refuse_a_base_url_with_whitespace_around_it(make: MakeSettings, base_url: str) -> None:
    with pytest.raises(ValueError, match="whitespace around it"):
        make(base_url=base_url)


@pytest.mark.parametrize("make", ENDPOINT_SETTINGS)
@pytest.mark.parametrize(
    "base_url",
    ["https://api.upstage.ai/\x00v1", "https://api\u200b.upstage.ai/v1", "https://api.upstage.ai/v1\u200b"],
    ids=["control-inside", "zero-width-in-host", "zero-width-at-end"],
)
def test_settings_refuse_a_base_url_with_a_character_that_is_not_printable(make: MakeSettings, base_url: str) -> None:
    with pytest.raises(ValueError, match="not printable"):
        make(base_url=base_url)


@pytest.mark.parametrize("make", ENDPOINT_SETTINGS)
@pytest.mark.parametrize(
    ("base_url", "problem"),
    [
        ("https://api.upstage.ai:abc/v1", "port that is not a number"),
        ("https://api.upstage.ai:99999/v1", "port that is out of the range 0 to 65535"),
        ("http://[::1]:99999/v1", "port that is out of the range 0 to 65535"),
        ("http://[::1]:x/v1", "port that is not a number"),
    ],
    ids=["letters", "too-large", "ipv6-too-large", "ipv6-letters"],
)
def test_settings_name_what_is_wrong_with_a_bad_port(make: MakeSettings, base_url: str, problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        make(base_url=base_url)


@pytest.mark.parametrize("make", ENDPOINT_SETTINGS)
@pytest.mark.parametrize(
    "timeout",
    [0.0, -1.0, math.nan, math.inf, True, 10**400],
    ids=["zero", "negative", "nan", "inf", "bool", "past-float"],
)
def test_settings_refuse_a_timeout_that_is_not_a_finite_number_above_zero(make: MakeSettings, timeout: float) -> None:
    with pytest.raises(ValueError, match="timeout must be a finite number"):
        make(timeout=timeout)


def test_llm_settings_refuse_an_empty_model() -> None:
    with pytest.raises(ValueError, match="model is empty"):
        LlmSettings(api_key="test-key", budget_usd=None, model="")


@pytest.mark.parametrize(("limit", "warns"), [(4.0, True), (5.0, True), (5.5, False), (120.0, False)])
def test_a_request_time_limit_that_leaves_a_chat_call_no_time_is_warned_about(limit: float, warns: bool) -> None:
    """Every chat call needs CHAT_MIN_SECONDS_LEFT (5 s) before its request's limit, or it is refused unsent."""
    warning = ServerSettings(request_time_limit_s=limit).time_limit_warning()
    assert (warning is not None) == warns
    if warning is not None:
        assert warning.startswith(f"DURE_REQUEST_TIME_LIMIT_S={limit} is not above the 5.0 s a chat call needs")


@pytest.mark.parametrize(
    ("per_key", "max_connections", "expected"),
    [(8, None, 8), (128, None, 128), (8, 8, 8), (8, 200, 200)],
    ids=["default", "default-past-httpx-default", "equal", "above"],
)
def test_the_model_clients_connection_limit_follows_the_key_limit_unless_set(
    per_key: int, max_connections: int | None, expected: int
) -> None:
    settings = LlmSettings("k", budget_usd=None, max_concurrent_per_key=per_key, max_connections=max_connections)
    assert settings.connection_limit == expected


@pytest.mark.parametrize("max_connections", [7, 1, 0], ids=["one-below", "one", "zero"])
def test_a_connection_limit_below_the_key_limit_is_refused(max_connections: int) -> None:
    """The calls over it would wait inside the client for a connection, and the per-key limit would not take effect."""
    with pytest.raises(ValueError, match=r"max_connections \(\d+\) is below max_concurrent_per_key \(8\)"):
        LlmSettings("k", budget_usd=None, max_concurrent_per_key=8, max_connections=max_connections)

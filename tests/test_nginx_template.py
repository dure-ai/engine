"""The nginx template's list of served MCP protocol versions follows the installed MCP SDK, so an SDK update that
adds or drops a handshake version fails here until the template follows it. And every location that passes requests
on to the engine sends it the proxy's own request id."""

import re
from pathlib import Path

# The MCP SDK's session manager reads this constant to choose the request path: a version outside it takes the
# second path, which the proxy refuses.
from mcp_types.version import HANDSHAKE_PROTOCOL_VERSIONS

TEMPLATE = Path(__file__).resolve().parents[1] / "deploy" / "nginx" / "dure-mem.conf"
_PROTOCOL_MAP = re.compile(r"map \$http_mcp_protocol_version \$dure_mem_protocol_served \{(?P<body>[^}]*)\}")
_ENTRY = re.compile(r'^\s*(?:"(?P<value>[^"]*)"|(?P<default>default))\s+(?P<served>[01]);\s*$')


def protocol_map() -> dict[str, str]:
    """The template's protocol map, value to 1 or 0; "default" stands for its default entry."""
    match = _PROTOCOL_MAP.search(TEMPLATE.read_text(encoding="utf-8"))
    assert match is not None, "no protocol version map in the template"
    entries: dict[str, str] = {}
    for line in match.group("body").splitlines():
        if not line.strip():
            continue
        entry = _ENTRY.match(line)
        assert entry is not None, f"unexpected line in the protocol map: {line!r}"
        key = "default" if entry.group("default") else entry.group("value")
        entries[key] = entry.group("served")
    return entries


def test_the_proxy_serves_exactly_the_sdk_handshake_versions() -> None:
    served = {value for value, flag in protocol_map().items() if flag == "1" and value not in {"", "default"}}
    assert served == set(HANDSHAKE_PROTOCOL_VERSIONS)


def test_the_proxy_serves_a_request_without_a_version_and_refuses_any_other() -> None:
    entries = protocol_map()
    assert (entries[""], entries["default"]) == ("1", "0")


_COMMENT = re.compile(r"#[^\n]*")
# A location of any kind (exact, prefix or pattern) and its body, which may hold blocks one level deep.
_LOCATION = re.compile(r"location\s+(?P<match>[^{]*?)\s*\{(?P<body>(?:[^{}]|\{[^{}]*\})*)\}")


def directives() -> str:
    """The template without its comments, so a directive that is commented out is not there. No directive of the
    template has a # in a quoted value."""
    return _COMMENT.sub("", TEMPLATE.read_text(encoding="utf-8"))


def proxied_locations() -> dict[str, str]:
    """The body of each location that passes requests on to the engine, by what the location matches."""
    return {
        m.group("match"): m.group("body") for m in _LOCATION.finditer(directives()) if "proxy_pass " in m.group("body")
    }


def test_the_template_passes_requests_on_somewhere() -> None:
    assert directives().count("proxy_pass ") == len(proxied_locations()) > 0


def test_the_proxy_passes_requests_on_from_the_mcp_route_and_the_health_check_alone() -> None:
    assert sorted(proxied_locations()) == ["= /healthz", "= /mcp"]


def test_every_location_that_passes_requests_on_sends_the_engine_the_proxys_own_request_id() -> None:
    """nginx's $request_id is 32 hex characters it makes itself; the allowlist drops the header a client sent. Every
    such location is checked, whatever it matches, so one that is added without the header fails here too."""
    sent = {
        match: ("proxy_pass_request_headers off;" in body, re.findall(r"proxy_set_header X-Request-Id (\S+);", body))
        for match, body in proxied_locations().items()
    }
    assert sent == dict.fromkeys(proxied_locations(), (True, ["$request_id"]))


def test_the_proxys_access_log_has_the_request_id() -> None:
    """So a line of the engine's log can be matched with the proxy's line for the same request."""
    log_format = re.search(r"log_format dure_mem (?P<format>[^;]*);", directives())
    assert log_format is not None
    assert "$request_id" in log_format.group("format")

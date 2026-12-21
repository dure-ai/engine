"""The nginx template's list of served MCP protocol versions follows the installed MCP SDK, so an SDK update that
adds or drops a handshake version fails here until the template follows it."""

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

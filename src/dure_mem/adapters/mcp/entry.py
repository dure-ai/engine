"""Checks every tool call passes before its handler runs: unknown arguments, then the token's scopes, then the
role the tool needs. The transport has already checked the token itself.

The server registers only what runs on the event loop: an async tool whose resolvers are async too. The SDK would run
a sync tool, a sync resolver, a resource or a prompt in a worker thread, and the engine serves no resources or
prompts, so registration refuses each of those.

Row visibility and owner rules (a forged scope or owner_id) need the storage layer's scope rule and are checked
inside each tool, not here.
"""

import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Never, TypeIs, override

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError
from mcp.server.mcpserver.prompts import Prompt
from mcp.server.mcpserver.resources import Resource, ResourceSecurity
from mcp.server.mcpserver.tools import Tool as RegisteredTool
from mcp.shared.exceptions import MCPError
from mcp.types import (
    Annotations,
    CallToolResult,
    Icon,
    InputRequiredResult,
    TextContent,
    Tool,
    ToolAnnotations,
)
from pydantic import ValidationError
from starlette.requests import Request

from dure_mem.adapters.mcp.auth import caller_of
from dure_mem.adapters.mcp.call_writes import CallWrites, tool_call
from dure_mem.domain.models import CallerPrincipal
from dure_mem.domain.tokens import Scope
from dure_mem.errors import DureError, StoreError, store_failure_error
from dure_mem.ports.audit import ROLE_REFUSAL, SCOPE_REFUSAL, AuditPort, EntryRefusal

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EntryRule:
    """any_of: the call needs at least one of these scopes. admin_only: the call also needs the admin role.

    Write tools check one of the write scopes here; the exact scope for the target range is checked after the
    target is resolved.
    """

    any_of: frozenset[Scope]
    admin_only: bool = False

    def refusal(self, caller: CallerPrincipal) -> EntryRefusal | None:
        """Why caller may not make this call, or None when they may. A missing scope is reported before the role."""
        if not (self.any_of & caller.scopes):
            return SCOPE_REFUSAL
        if self.admin_only and not caller.is_admin:
            return ROLE_REFUSAL
        return None


READ = EntryRule(frozenset({"memory:read"}))
WRITE = EntryRule(frozenset({"memory:write:personal", "memory:write:team", "memory:write:org"}))

# The scope and role each tool needs.
TOOL_RULES: Mapping[str, EntryRule] = MappingProxyType(
    {
        "memory_record": WRITE,
        "propose": WRITE,
        "memory_recall": READ,
        "memory_check_current": READ,
        "memory_pending": READ,
        "report_feedback": READ,
        "memory_decide": EntryRule(frozenset({"memory:decide"})),
        "memory_retract": EntryRule(frozenset({"memory:retract"})),
        "memory_delete": EntryRule(frozenset({"memory:delete"}), admin_only=True),
        "memory_policy": EntryRule(frozenset({"memory:policy"}), admin_only=True),
        "memory_admin": EntryRule(frozenset({"memory:admin"}), admin_only=True),
    }
)

# Rows that depend on the action argument. Only an exact match selects one; any other value, a missing action
# or one of another type gets the tool's own row, which is the stricter one.
ACTION_RULES: Mapping[tuple[str, str], EntryRule] = MappingProxyType({("memory_delete", "request_delete"): WRITE})


def _is_http_request(value: object) -> TypeIs[Request]:
    # isinstance alone narrows to Request[Unknown]: the SDK types the request as Any, and Request is generic.
    return isinstance(value, Request)


def tool_caller(ctx: Context) -> CallerPrincipal:
    """The authenticated caller, as the bearer middleware resolved it. Tools take identity from here only, never
    from their arguments or from clientInfo. Raises when the call did not come through an HTTP request."""
    request = ctx.request_context.request
    if not _is_http_request(request):
        raise TypeError("tool called outside an HTTP request")
    return caller_of(request)


class DureMCPServer(MCPServer):
    def __init__(self, audit: AuditPort, rules: Mapping[str, EntryRule] = TOOL_RULES) -> None:
        super().__init__(name="dure-mem")
        self._audit = audit
        self._rules: Mapping[str, EntryRule] = rules

    @override
    def add_tool(
        self,
        fn: Callable[..., object],
        name: str | None = None,
        title: str | None = None,
        description: str | None = None,
        annotations: ToolAnnotations | None = None,
        icons: list[Icon] | None = None,
        meta: dict[str, object] | None = None,
        structured_output: bool | None = None,
    ) -> None:
        """The @tool() decorator registers through here, so a tool without an entry rule fails at registration
        and can never be called. So does a tool the SDK would run in a worker thread: one that is not async, or one
        with a parameter filled by a sync resolver. Whether each is async is read from the SDK's own tool, built the
        way the SDK builds it, so the check cannot disagree with how the SDK decides to await it."""
        tool_name = name or fn.__name__
        if tool_name not in self._rules:
            raise RuntimeError(f"tool {tool_name} has no entry rule")
        _refuse_thread_hand_offs(RegisteredTool.from_function(fn, name=tool_name))
        super().add_tool(
            fn,
            name=tool_name,
            title=title,
            description=description,
            annotations=annotations,
            icons=icons,
            meta=meta,
            structured_output=structured_output,
        )

    @override
    def add_resource(self, resource: Resource) -> Never:
        _refuse_resources_and_prompts()

    @override
    def resource(
        self,
        uri: str,
        *,
        name: str | None = None,
        title: str | None = None,
        description: str | None = None,
        mime_type: str | None = None,
        icons: list[Icon] | None = None,
        annotations: Annotations | None = None,
        meta: dict[str, object] | None = None,
        security: ResourceSecurity | None = None,
    ) -> Never:
        _refuse_resources_and_prompts()

    @override
    def add_prompt(self, prompt: Prompt) -> Never:
        _refuse_resources_and_prompts()

    @override
    def prompt(
        self,
        name: str | None = None,
        title: str | None = None,
        description: str | None = None,
        icons: list[Icon] | None = None,
    ) -> Never:
        _refuse_resources_and_prompts()

    @override
    async def call_tool(
        self, name: str, arguments: dict[str, object], context: Context | None = None
    ) -> CallToolResult | InputRequiredResult:
        tool = next((t for t in await self.list_tools() if t.name == name), None)
        if tool is None:
            return await super().call_tool(name, arguments, context)  # unknown tool: the SDK's own error
        with tool_call() as writes:
            return await self._call_checked(tool, arguments, context, writes)

    async def _call_checked(
        self, tool: Tool, arguments: dict[str, object], context: Context | None, writes: CallWrites
    ) -> CallToolResult | InputRequiredResult:
        """Run the entry checks and then the tool, and turn what they raise into what the caller is told."""
        name = tool.name
        try:
            await self._check_entry(tool, arguments, context)
            return await super().call_tool(name, arguments, context)
        except DureError as e:
            return _error_result(e)
        except UnexpectedToolError as e:
            # The tool crashed. A DureError it raised on purpose, or a store failure the caller may retry, gets the
            # envelope; anything else stays a server error, logged by the SDK, and the caller sees only that the
            # tool failed.
            error = _tool_error(name, e.__cause__, writes)
            if error is None:
                raise
            return _error_result(error)
        except ToolError as e:
            # Only the SDK's own argument validation is the caller's fault.
            if isinstance(e.__cause__, ValidationError):
                field = ".".join(str(p) for p in e.__cause__.errors()[0]["loc"])
                return _error_result(DureError("INVALID_ARGUMENT", "the arguments do not match the tool schema", field=field))
            raise
        except MCPError:
            raise
        except StoreError as e:
            # The entry check refused the call and could not write its audit row. The call stays refused; the caller
            # gets the same answer as for that failure anywhere else in a tool, so it may send a call again only when
            # the store failure says so.
            error = _retryable_store_failure(name, e)
            if error is None:
                raise UnexpectedToolError(f"Error executing tool {name}") from e
            return _error_result(error)
        except Exception as e:
            # Raised by the entry check itself (no caller, a bug): keep its text on the server.
            raise UnexpectedToolError(f"Error executing tool {name}") from e

    async def _check_entry(self, tool: Tool, arguments: Mapping[str, object], context: Context | None) -> None:
        if context is None:
            raise TypeError(f"tool {tool.name} called without a request context")  # no caller: fail closed
        caller = tool_caller(context)
        # Unknown fields (user_id, role, team, ...) are refused, not ignored, and not audited.
        unknown = sorted(set(arguments) - set(tool.input_schema.get("properties", {})))
        if unknown:
            raise DureError("INVALID_ARGUMENT", f"unknown argument {unknown[0]}", field=unknown[0])
        rule = self._rules[tool.name]
        action = arguments.get("action")
        if isinstance(action, str):
            rule = ACTION_RULES.get((tool.name, action), rule)
        refusal = rule.refusal(caller)
        if refusal is not None:
            await self._audit(caller, tool.name, refusal)
            raise refusal.error()


def _refuse_thread_hand_offs(tool: RegisteredTool) -> None:
    """Raises RuntimeError when the SDK would run tool, or one of its resolvers, in a worker thread."""
    if not tool.is_async:
        raise RuntimeError(f"tool {tool.name} is not async; the SDK would run it in a worker thread")
    # The SDK keeps each resolver's plan (its function and whether it is async) untyped.
    sync = sorted(plan.fn.__name__ for plan in tool.resolver_plans.values() if plan.is_async is not True)
    if sync:
        raise RuntimeError(f"tool {tool.name} has sync resolvers {sync}; the SDK would run them in a worker thread")


def _refuse_resources_and_prompts() -> Never:
    raise RuntimeError(
        "the engine serves tools only: the SDK would run a sync resource or prompt in a worker thread, and none is "
        "registered, so none is accepted"
    )


def _tool_error(tool: str, failure: BaseException | None, writes: CallWrites) -> DureError | None:
    """The envelope error for what a tool raised, or None when the caller is only told that the tool failed.

    A DureError the tool raised on purpose keeps its code, whatever the call wrote. A store failure gets a retryable
    code only when no write committed earlier in the call: sending the call again would apply that write twice."""
    if isinstance(failure, DureError):
        return failure
    if writes.committed or not isinstance(failure, StoreError):
        return None
    return _retryable_store_failure(tool, failure)


def _retryable_store_failure(tool: str, failure: StoreError) -> DureError | None:
    """The retryable envelope error for a store failure, logged, or None when it is a server error. A tool whose
    failure needs another code, such as DELETE_FAILED for a lock timeout while deleting, raises that DureError
    itself."""
    error = store_failure_error(failure)
    if error is None:
        return None
    # The SDK logs only the failures it raises; this one reaches the caller as an envelope instead.
    logger.warning(
        "tool %s failed with %s (sqlstate %s); the caller gets %s",
        tool,
        type(failure).__name__,
        failure.sqlstate,
        error.error_code,
    )
    return error


def _error_result(error: DureError) -> CallToolResult:
    envelope = error.envelope()
    return CallToolResult(
        content=[TextContent(type="text", text=json.dumps(envelope))], structured_content=envelope, is_error=True
    )

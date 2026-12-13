"""The 13.2 tool error envelope. Authentication failures never reach here: they are a generic HTTP 401 from the
bearer middleware. Tool failures are a CallToolResult with is_error and this envelope."""

from __future__ import annotations

import json
from typing import Any, Literal

from mcp.types import CallToolResult, TextContent

ErrorCode = Literal[
    "INVALID_ARGUMENT",
    "INSUFFICIENT_SCOPE",
    "PERMISSION_DENIED",
    "NOT_FOUND_OR_HIDDEN",
    "CHANGE_SET_NOT_PENDING",
    "SELF_APPROVAL_FORBIDDEN",
    "JUDGE_INCONSISTENT",
    "DIFF_HASH_MISMATCH",
    "STALE_CHANGE_SET",
    "QUOTE_NOT_RESTORED",
    "CONFIRMATION_MISMATCH",
    "POLICY_SCOPE_INVALID",
    "POLICY_THRESHOLD_REQUIRED",
    "SUPPRESSED_CONTENT",
    "RATE_LIMIT_EXCEEDED",
    "DELETE_RESIDUAL_FOUND",
    "DELETE_FAILED",
    "LOCK_TIMEOUT",
]

RETRYABLE: frozenset[ErrorCode] = frozenset(
    {"STALE_CHANGE_SET", "RATE_LIMIT_EXCEEDED", "DELETE_RESIDUAL_FOUND", "DELETE_FAILED", "LOCK_TIMEOUT"}
)


class DureToolError(Exception):
    """Raised by a tool, or by the entry checks, to answer with the envelope."""

    def __init__(
        self,
        error_code: ErrorCode,
        message: str,
        *,
        field: str | None = None,
        new_change_set_id: int | None = None,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(f"{error_code}: {message}")
        self.error_code: ErrorCode = error_code
        self.message = message
        self.details: dict[str, Any] = {
            "new_change_set_id": new_change_set_id,
            "retry_after_s": retry_after_s,
            "field": field,
        }

    def envelope(self) -> dict[str, Any]:
        return {
            "error_code": self.error_code,
            "message": self.message,
            "retryable": self.error_code in RETRYABLE,
            "details": dict(self.details),
        }

    def result(self) -> CallToolResult:
        envelope = self.envelope()
        return CallToolResult(
            content=[TextContent(type="text", text=json.dumps(envelope))],
            structured_content=envelope,
            is_error=True,
        )

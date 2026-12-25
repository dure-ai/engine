"""Engine errors. Standard library only, so every layer may import this module.

The errors fall into four families, each answered in one place:

- Startup refusals (DbConnectError, DbRoleError) stop dure-serve or a dure command with an exit status; no request
  ever sees them. EmbeddingModelError is the refusal of a startup check too (verify_embedding_model); the command
  that runs that check decides its exit status.
- The pipeline signal (LlmUnavailableError) is not an error to memory_record's caller: the pipeline moves the record
  to judging_pending, and memory_record answers queued_for_judging. memory_recall stores nothing to come back to, so
  it answers EMBEDDING_UNAVAILABLE when its query embedding raises it.
- Store failures (StoreError and its subclasses) leave the store as they are. At each request boundary
  store_failure_error decides whether the caller may send the same request again; any other store failure is a
  server error there.
- The caller contract (ErrorCode, RETRYABLE, RETRYABLE_BY_CAUSE, DureError) is what a tool call fails with; the MCP
  entry turns a DureError into the tool error envelope.

A ValueError from a domain value is not in any family: the same checks also run on stored rows, where a failure is
our bug, not the caller's. A tool turns one into INVALID_ARGUMENT only in its own argument parse step, where the
value came from the caller.
"""

from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass
from types import MappingProxyType
from typing import Literal, assert_never, override

# ---- Startup refusals: an exit status of dure-serve or a dure command.


# SQLSTATE classes of a database failure that starting again does not fix: 42, a privilege or an object the check
# needs is missing, and 28, an authorization the server refused on an open connection. A login refused while
# connecting carries no sqlstate in the driver, so it is not among them (see DbConnectError.from_driver).
_PERMANENT_SQLSTATE_CLASSES = frozenset({"28", "42"})


class DbConnectError(Exception):
    """A database connection failed. The message names the host and database but never the password.
    retryable says whether starting again later may succeed; the place that raises knows, so it says. sqlstate is
    the server's error code when the driver reports one."""

    def __init__(self, message: str, *, retryable: bool, sqlstate: str | None = None) -> None:
        super().__init__(message)
        self.retryable: bool = retryable
        self.sqlstate: str | None = sqlstate

    @classmethod
    def from_driver(cls, message: str, sqlstate: str | None) -> DbConnectError:
        """For a failure the driver reported: retryable unless its sqlstate is of a class starting again does not
        fix. A failure to connect at all carries no sqlstate in the driver, so every one counts as retryable, a
        wrong password, database name or connection option too: by class it cannot be told apart from a server that
        is still starting."""
        permanent = sqlstate is not None and sqlstate[:2] in _PERMANENT_SQLSTATE_CLASSES
        return cls(message, retryable=not permanent, sqlstate=sqlstate)


class DbRoleError(Exception):
    """The runtime database role holds more power than the app may have, so startup stops."""

    def __init__(self, problems: Sequence[str]) -> None:
        # A copy, so the caller changing its list later does not change this error.
        self.problems: tuple[str, ...] = tuple(problems)
        super().__init__("unsafe database role: " + "; ".join(self.problems))


class EmbeddingModelError(Exception):
    """Stored revision vectors belong to a model other than the configured one. Search filters on the configured
    model, so those revisions would drop out of search without a word; startup stops instead. counts maps each other
    model to its number of revisions."""

    def __init__(self, configured: str, counts: Mapping[str, int]) -> None:
        self.configured: str = configured
        # A copy, so the caller changing its mapping later does not change this error.
        self.counts: Mapping[str, int] = MappingProxyType(dict(counts))
        found = ", ".join(f"{model} ({n} revision{'' if n == 1 else 's'})" for model, n in sorted(self.counts.items()))
        super().__init__(f"stored vectors belong to {found}, not the configured {configured}; embed them again first")


# ---- The pipeline signal: judging_pending, not an error to the caller.

# What the pipeline does next depends on the reason, so it is a closed set.
LlmFailureReason = Literal["budget_exceeded", "llm_rate_limited", "llm_error", "invalid_response"]


class LlmUnavailableError(Exception):
    """The LLM call gave no usable answer.

    This is not a tool error: the record is already stored, the pipeline puts it in judging_pending and
    memory_record answers queued_for_judging(<reason>). The embedder raises it too, for an embedding call that gave
    no usable answer.
    """

    def __init__(self, reason: LlmFailureReason, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason: LlmFailureReason = reason


class NoTimeForCallError(Exception):
    """A model call was not made, or not retried after a 429, because the request's time limit leaves less time than
    the call needs. That call is not charged: it sent nothing, or only requests answered 429. A call made before it in
    the same request, such as the extraction before a judging call, keeps its charge.

    Not an LlmUnavailableError: the provider did not fail, the request ran short. The pipeline does not queue the record
    for judging; it ends the record's lease, as for a cancelled request, so the same text sent again takes it over at
    once, and the caller is told NOT_ENOUGH_TIME. purpose names the call that was not made (extract, judge, embed).
    """

    def __init__(self, purpose: str, detail: str) -> None:
        super().__init__(f"{purpose}: {detail}")
        self.purpose = purpose


# ---- Store failures: retryable or a server error, decided by store_failure_error at each request boundary.


@dataclass(frozen=True)
class DriverDiag:
    """What a store failure keeps of the driver error behind it: the error's class name, the server's error code, and
    the constraint, table and column the server named, each None when it named none. Codes and schema names only: the
    driver's own text can quote the values of a row, recorded text and its HMAC included, so none of it is kept."""

    error_class: str
    sqlstate: str | None = None
    _: KW_ONLY
    constraint: str | None = None
    table: str | None = None
    column: str | None = None

    @override
    def __str__(self) -> str:
        named = {
            "sqlstate": self.sqlstate,
            "constraint": self.constraint,
            "table": self.table,
            "column": self.column,
        }
        return ", ".join([self.error_class, *(f"{what} {name}" for what, name in named.items() if name is not None)])


class StoreError(Exception):
    """A storage-layer failure. retryable tells the caller whether running the same request again may
    succeed. driver says what the database driver reported, when the failure came from it. The message is the engine's
    own, followed by driver. The store builds it with no driver exception in its chain
    (session.driver_errors_translated), so a logged traceback names what failed without quoting a row."""

    retryable: bool = False

    def __init__(self, message: str, *, driver: DriverDiag | None = None) -> None:
        super().__init__(message if driver is None else f"{message} ({driver})")
        self.driver: DriverDiag | None = driver

    @property
    def sqlstate(self) -> str | None:
        """The server's error code when there is one."""
        return None if self.driver is None else self.driver.sqlstate


class StoreAccessError(StoreError):
    """The store refused to open a transaction: no valid caller, an admin_review that is not a bool or is for a
    caller who is not an admin, or an internal capability for another org. The entry checks should have
    stopped the request first, so this is a server bug, not a caller error."""


class StoreUnavailableError(StoreError):
    """No connection could be had, or it was lost. A connection lost inside a write transaction is not
    retryable. Only a loss during COMMIT leaves it unknown whether the write committed, but the store does not
    tell that loss from an earlier one, so it treats every loss in a write transaction alike."""

    def __init__(self, message: str, *, retryable: bool, driver: DriverDiag | None = None) -> None:
        super().__init__(message, driver=driver)
        self.retryable: bool = retryable


class ConnectionLostError(StoreUnavailableError):
    """The connection was lost: the server ended the session or went away. Told apart from a pool that has no free
    connection, because only a lost read is run again; waiting for the pool again would only double the wait.
    retryable is False in a write transaction, and when the server ended the session because its block sat idle in
    the transaction: running that block again would stall the same way."""


class LockTimeoutError(StoreError):
    """A row or advisory lock wait passed lock_timeout. The transaction cannot commit and is rolled back when
    its block ends, so running the request again is safe, in a write transaction too."""

    retryable: bool = True


type IndexReason = Literal["missing", "not_active", "already_indexed"]


class RevisionNotIndexableError(StoreError):
    """A revision cannot be indexed at confirm. reason says why: missing (it does not exist or the caller may not
    see it), not_active (held, retracted or deleted), or already_indexed (a caller that confirms again can treat that
    one as done). The transaction cannot commit. It is a StoreError, so a caller that also catches StoreError catches
    this one first; otherwise already_indexed would be handled like a database failure."""

    def __init__(self, reason: IndexReason) -> None:
        super().__init__(_index_message(reason))
        self.reason: IndexReason = reason


def _index_message(reason: IndexReason) -> str:
    # A match over the closed set: the type checker reports a reason added to IndexReason without a message here.
    match reason:
        case "missing":
            return "the revision to index does not exist or the caller may not see it"
        case "not_active":
            return "only an active revision is indexed"
        case "already_indexed":
            return "the revision is already indexed"
        case _:
            assert_never(reason)


class IndexInputMissingError(StoreError):
    """A revision cannot be indexed at confirm because embed_cache holds no vector for its passage under the given
    model. The confirming transaction cannot commit. The caller embeds the passage outside a transaction, puts the
    vector in the cache and confirms again; running the same confirm again unchanged fails the same way. It is a
    StoreError, so a caller that also catches StoreError catches this one first; otherwise a missing vector would be
    handled like a database failure."""


class CommitRefusedError(StoreError):
    """A failure inside the transaction was caught and the block still ended normally. The transaction was
    rolled back instead of committing a partial write; the first caught failure is the cause."""


# ---- The caller contract: the tool error envelope.

# The codes a tool call can fail with. app/ services decide several of them (a stale change set, a
# self-approval), so they live here rather than in the MCP adapter.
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
    "STORE_UNAVAILABLE",
    "NOT_ENOUGH_TIME",
    "EMBEDDING_UNAVAILABLE",
]

# A caller may try again for these. STALE_CHANGE_SET is retried against details.new_change_set_id, which makes it
# a different call; for the others the same call may be sent again. Every other code needs the caller to change
# the call.
RETRYABLE: frozenset[ErrorCode] = frozenset(
    {
        "STALE_CHANGE_SET",
        "RATE_LIMIT_EXCEEDED",
        "DELETE_RESIDUAL_FOUND",
        "DELETE_FAILED",
        "LOCK_TIMEOUT",
        "STORE_UNAVAILABLE",
        "NOT_ENOUGH_TIME",
    }
)

# Codes whose answer depends on what caused them, so each DureError of these says whether it is retryable. A query
# embedding that hit a rate limit or a provider error may succeed when sent again; one refused by the cost cap, or
# answered with something unusable, would fail the same way.
RETRYABLE_BY_CAUSE: frozenset[ErrorCode] = frozenset({"EMBEDDING_UNAVAILABLE"})


class DureError(Exception):
    """A failure the caller is told about, with a code from ErrorCode. The MCP adapter turns it into the tool
    error envelope; authentication failures never get here, they are a plain HTTP 401.

    It is not the base of the other engine errors, on purpose: `except DureError` at the entry would otherwise turn
    a store failure or a startup refusal into an envelope.

    retryable is given for a code in RETRYABLE_BY_CAUSE, and only for those: every other code's answer is fixed by
    RETRYABLE, so a flag could only contradict it."""

    def __init__(  # noqa: PLR0913 - each is a field of the envelope
        self,
        error_code: ErrorCode,
        message: str,
        *,
        field: str | None = None,
        new_change_set_id: int | None = None,
        retry_after_s: float | None = None,
        retryable: bool | None = None,
    ) -> None:
        if (error_code in RETRYABLE_BY_CAUSE) != (retryable is not None):
            raise ValueError(f"{error_code} {'needs' if retryable is None else 'takes no'} retryable flag")
        super().__init__(f"{error_code}: {message}")
        self.error_code: ErrorCode = error_code
        self.message: str = message
        self.field: str | None = field
        self.new_change_set_id: int | None = new_change_set_id
        self.retry_after_s: float | None = retry_after_s
        self.retryable: bool = self.error_code in RETRYABLE if retryable is None else retryable

    def envelope(self) -> dict[str, object]:
        return {
            "error_code": self.error_code,
            "message": self.message,
            "retryable": self.retryable,
            "details": {
                "new_change_set_id": self.new_change_set_id,
                "retry_after_s": self.retry_after_s,
                "field": self.field,
            },
        }


# ---- From a store failure to what the caller is told.


def store_failure_error(failure: StoreError) -> DureError | None:
    """The error a caller gets for a store failure it may send again unchanged, or None when it is a server error.

    The one rule for every request boundary (the tool entry and its audit row, the bearer check), so they cannot
    answer the same failure differently. A connection lost in a write is not retryable: whether the write committed
    is unknown, and no code says so."""
    match failure:
        case StoreUnavailableError(retryable=True):
            return DureError("STORE_UNAVAILABLE", "the database is unavailable; the same call may be sent again")
        case LockTimeoutError():
            return DureError("LOCK_TIMEOUT", "a lock wait timed out; the same call may be sent again")
        case _:
            return None

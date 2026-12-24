"""Turns the JSON a Solar prompt answers with into the port's values, failing on anything outside its schema."""

import json
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import TypeGuard, TypeIs, cast

from dure_mem.domain.models import Condition
from dure_mem.domain.proposals import Verdict
from dure_mem.errors import LlmUnavailableError
from dure_mem.infra.upstage.prompts import RATIONALE_CODES, VERDICTS
from dure_mem.ports.llm import (
    ExtractedClaimDraft,
    Inconsistency,
    LlmComparisonResult,
    RationaleCode,
)

# Model output quoted in an error message is cut to this length: it derives from the source text.
_QUOTE_LIMIT = 80


def content_object(content: str) -> Mapping[str, object]:
    """The answer's message content as a JSON object."""
    try:
        data: object = json.loads(content)
    except ValueError as e:
        raise LlmUnavailableError("invalid_response", f"content is not JSON: {e}") from None
    fields = _fields(data)
    if fields is None:
        raise LlmUnavailableError("invalid_response", "content is not a JSON object")
    try:
        # json.loads accepts an unpaired surrogate escape, which would fail the next request's encode.
        _ = json.dumps(fields, ensure_ascii=False).encode()
    except UnicodeEncodeError:
        raise LlmUnavailableError("invalid_response", "content has a lone surrogate") from None
    if _holds_nul(fields):
        # A database text holds no NUL. Stored, the answer would fail its record's transaction, and again for every
        # request that judges the record after it: the model gives the same answer.
        raise LlmUnavailableError("invalid_response", "content has a NUL character")
    return fields


def _holds_nul(value: object) -> bool:
    """Whether a NUL is in any string of a JSON value, the names of its objects included."""
    if isinstance(value, str):
        return "\x00" in value
    if (items := _array(value)) is not None:
        return any(_holds_nul(item) for item in items)
    if (fields := _fields(value)) is not None:
        return any(_holds_nul(name) or _holds_nul(field) for name, field in fields.items())
    return False


def extract_result(data: Mapping[str, object]) -> tuple[tuple[ExtractedClaimDraft, ...], tuple[str, ...]]:
    match _array(data.get("claims")), _array(data.get("unclaimed_sentences")):
        case list() as claims, list() as unclaimed:
            pass
        case _:
            raise LlmUnavailableError("invalid_response", "extract: no claims and unclaimed_sentences lists")
    sentences = tuple(s for s in unclaimed if isinstance(s, str))
    if len(sentences) != len(unclaimed):
        raise LlmUnavailableError("invalid_response", "extract: an unclaimed sentence is not a string")
    return tuple(_claim(c) for c in claims), sentences


def _claim(item: object) -> ExtractedClaimDraft:
    fields = _fields(item)
    if fields is None:
        raise LlmUnavailableError("invalid_response", "extract: a claim has the wrong shape")
    match fields.get("claim_text"), fields.get("quote_text"), _array(fields.get("conditions")):
        case str() as claim, str() as quote, list() as conditions:
            return ExtractedClaimDraft(claim, quote, tuple(_condition(c) for c in conditions))
        case _:
            raise LlmUnavailableError("invalid_response", "extract: a claim has the wrong shape")


def _condition(item: object) -> Condition:
    try:
        return Condition.from_json(item)
    except ValueError:
        raise LlmUnavailableError("invalid_response", "extract: a condition has the wrong shape") from None


def _fields(value: object) -> Mapping[str, object] | None:
    """A JSON object's fields, or None when the value is not an object. JSON object keys are always strings."""
    return cast(Mapping[str, object], value) if isinstance(value, dict) else None


def _array(value: object) -> list[object] | None:
    """A JSON array's items, or None when the value is not an array."""
    return cast(list[object], value) if isinstance(value, list) else None


def _is_verdict(value: object) -> TypeIs[Verdict]:
    return value in VERDICTS


def _is_rationale_code(value: object) -> TypeIs[RationaleCode]:
    return value in RATIONALE_CODES


def _is_flag(value: object) -> TypeIs[bool]:
    return isinstance(value, bool)


def _is_confidence(value: object) -> TypeGuard[int | float]:
    """A JSON number within 0..1, both ends included. A bool is an int to isinstance and is not a number here.

    A TypeGuard, not a TypeIs: it refuses numbers outside the range, so False does not mean "not a number".
    """
    return not isinstance(value, bool) and isinstance(value, int | float) and 0.0 <= value <= 1.0


def _is_target(value: object) -> TypeGuard[int | None]:
    """A revision id or null. A bool is an int to isinstance and is not an id.

    A TypeGuard, not a TypeIs: it refuses a bool, which is an int, so False does not mean "not an int".
    """
    return value is None or (isinstance(value, int) and not isinstance(value, bool))


# The judge schema's fields and what each must be, in the order a failure names them. judge_result reads the same
# five keys by name, because the type checker narrows only a local. A key misspelt there reads None, which the tests
# of valid judge answers report; one misspelt here names the wrong field, which the test that a judge answer lists
# every value outside the contract reports.
_JUDGE_FIELDS: Mapping[str, Callable[[object], bool]] = MappingProxyType({
    "verdict": _is_verdict,
    "rationale_code": _is_rationale_code,
    "confidence": _is_confidence,
    "conditions_preserved": _is_flag,
    "target_revision_id": _is_target,
})


def judge_result(data: Mapping[str, object], read_ids: set[int]) -> LlmComparisonResult:
    """Fail on values outside the schema; clamping them would feed auto-approval. A verdict/target mismatch is
    not a failure: it comes back as given, flagged, so a person decides instead of a timed retry that gets the same
    answer at temperature 0 and then drops the record."""
    verdict = data.get("verdict")
    target = data.get("target_revision_id")
    confidence = data.get("confidence")
    preserved = data.get("conditions_preserved")
    rationale = data.get("rationale_code")
    # The type checker narrows each value through this condition, so the result below is built without a cast.
    if not (
        _is_verdict(verdict)
        and _is_rationale_code(rationale)
        and _is_confidence(confidence)
        and _is_flag(preserved)
        and _is_target(target)
    ):
        raise LlmUnavailableError("invalid_response", "judge: " + ", ".join(_judge_problems(data)))
    return LlmComparisonResult(
        verdict=verdict,
        target_revision_id=target,
        verbalized_confidence=float(confidence),
        inconsistency=_inconsistency(verdict, target, read_ids),
        conditions_preserved=preserved,
        rationale_code=rationale,
    )


def _judge_problems(data: Mapping[str, object]) -> list[str]:
    """Every field outside the judge schema, with the value given."""
    given = ((name, data.get(name), is_valid) for name, is_valid in _JUDGE_FIELDS.items())
    return [f"{name}={_quote(value)}" for name, value, is_valid in given if not is_valid(value)]


def _inconsistency(verdict: Verdict, target: int | None, read_ids: set[int]) -> Inconsistency | None:
    """This adapter never returns duplicate_target."""
    match verdict, target:
        case "new", None:
            return None
        case _, None:
            return "missing_target"
        # An unread id wins even for new, so the pipeline blanks it instead of showing an id the judge was not given.
        case _, unread if unread not in read_ids:
            return "unread_target"
        case "new", _:
            return "new_with_target"
        case _:
            return None


def _quote(value: object) -> str:
    return repr(value)[:_QUOTE_LIMIT]

"""Solar mini 4.5 behind LlmPort.

SolarLlm turns a prompt into a chat completions request and the answer into claims or a judgement. The call itself,
from the time-limit check and the concurrency slots to the charge and the ledger row, runs through PaidCalls, which
every Upstage client on the same API key shares.
Not owned here: moving a record to judging_pending (the pipeline does that on LlmUnavailableError).
"""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from functools import partial
from typing import cast

from dure_mem.config import CHAT_MIN_SECONDS_LEFT, LlmSettings
from dure_mem.domain.models import ScopeRef
from dure_mem.errors import LlmUnavailableError
from dure_mem.infra.upstage.answers import content_object, extract_result, judge_result
from dure_mem.infra.upstage.model_ids import ModelIdWarnings
from dure_mem.infra.upstage.paid_call import Endpoint, PaidCalls, paid_request
from dure_mem.infra.upstage.pricing import PRICES, PriceBand, estimated_usage, reported_chat_usage
from dure_mem.infra.upstage.prompts import EXTRACT_PROMPT, JUDGE_PROMPT, Prompt, as_data
from dure_mem.infra.upstage.transport import Unreadable, json_envelope, reported_model_id
from dure_mem.ports.ledger import TokenUsage
from dure_mem.ports.llm import (
    Comparison,
    ExistingKnowledgeBrief,
    ExtractedClaimDraft,
    Extraction,
    LlmCallMeta,
)

# version_tag names this id. Each call's meta names the id the response returned, which is the one that answered.
PINNED_MODEL_ID = "solar-mini-4-5-261203"
CLIENT_NAME = "LLM"  # in log lines


@dataclass(frozen=True)
class Answered:
    """A 200 with a readable chat completion envelope."""

    content: str = field(repr=False)  # the model's answer, which quotes the input
    finish_reason: object
    model_id: str | None
    usage: TokenUsage  # as reported, or estimated when the response has no usable usage block


_NO_CONTENT = Unreadable("envelope: no choices[0].message.content string")


def read_chat_200(body: bytes, *, payload: str) -> Answered | Unreadable:
    """The reader for a chat completion's 200 body sent with payload. Without a usable usage block the counts are
    estimated: one token per character of the payload in and of the answer out."""
    out = json_envelope(body)
    if isinstance(out, Unreadable):
        return out
    choice = _first_choice(out)
    if choice is None:
        return _NO_CONTENT
    match choice.get("message"):
        case {"content": str() | None as content}:
            text = content or ""
        case _:
            return _NO_CONTENT
    usage = reported_chat_usage(out.get("usage"))
    return Answered(
        content=text,
        finish_reason=choice.get("finish_reason"),
        model_id=reported_model_id(out.get("model")),
        usage=estimated_usage(payload, len(text)) if usage is None else usage,
    )


def _first_choice(out: Mapping[str, object]) -> Mapping[str, object] | None:
    choices = out.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = cast("list[object]", choices)[0]
    return cast("dict[str, object]", first) if isinstance(first, dict) else None


class SolarLlm:
    """LlmPort on Upstage Solar mini 4.5 (OpenAI-compatible chat completions)."""

    def __init__(
        self,
        settings: LlmSettings,
        *,
        calls: PaidCalls,
        prompt_hmac: Callable[[bytes], bytes],
        prices: tuple[PriceBand, ...] = PRICES,
    ) -> None:
        """calls is the PaidCalls of settings' API key (PaidCalls.from_settings); another key's is refused.
        prompt_hmac is the keyed hash of a request body, so the prompt itself is never stored."""
        calls.check_key(settings.endpoint.api_key)
        calls.check_prices_cover_now(prices)
        self._endpoint = Endpoint.under(
            settings.endpoint.base_url,
            "/chat/completions",
            name=CLIENT_NAME,
            timeout=settings.timeout,
            prices=prices,
            min_seconds_left=CHAT_MIN_SECONDS_LEFT,
        )
        self._settings = settings
        self._calls = calls
        self._prompt_hmac = prompt_hmac
        self._model_id_warnings = ModelIdWarnings(PINNED_MODEL_ID, CLIENT_NAME)

    @property
    def model(self) -> str:
        return self._settings.model

    @property
    def version_tag(self) -> str:
        """The configured pinned id and both prompt ids. A call's meta names the model id that actually answered."""
        return f"{PINNED_MODEL_ID}@{EXTRACT_PROMPT.id}+{JUDGE_PROMPT.id}"

    async def extract_claims(
        self, raw_text: str, *, previous_text: str | None, scope: ScopeRef, record_id: int | None = None
    ) -> Extraction:
        texts = {"text": raw_text} if previous_text is None else {"previous_text": previous_text, "text": raw_text}
        data, meta = await self._call(EXTRACT_PROMPT, as_data(texts), scope, record_id)
        claims, unclaimed = extract_result(data)
        return Extraction(claims, unclaimed, meta)

    async def compare_claim(
        self,
        candidate: ExtractedClaimDraft,
        existing: Sequence[ExistingKnowledgeBrief],
        *,
        scope: ScopeRef,
        record_id: int | None = None,
    ) -> Comparison:
        user = as_data({"candidate": asdict(candidate), "existing": [asdict(e) for e in existing]})
        data, meta = await self._call(JUDGE_PROMPT, user, scope, record_id)
        return Comparison(judge_result(data, {e.revision_id for e in existing}), meta)

    async def _call(
        self, prompt: Prompt, user: str, scope: ScopeRef, record_id: int | None
    ) -> tuple[Mapping[str, object], LlmCallMeta]:
        """The answer's content object and the call's meta. A truncated answer is paid and in the ledger, and still
        raises."""
        payload = self._payload(prompt, user)
        request = paid_request(
            self._endpoint,
            payload,
            scope=scope,
            record_id=record_id,
            purpose=prompt.purpose,
            model=PINNED_MODEL_ID,
            max_output_tokens=self._settings.max_tokens,
            prompt_hmac=self._prompt_hmac,
        )
        paid = await self._calls.run(request, partial(read_chat_200, payload=payload))
        row = paid.row
        self._model_id_warnings.note(row.model)
        if paid.answer.finish_reason == "length":
            raise LlmUnavailableError("invalid_response", f"output truncated at max_tokens={self._settings.max_tokens}")
        return content_object(paid.answer.content), LlmCallMeta(f"{row.model}@{prompt.id}", row.usage, row.estimated_usd)

    def _payload(self, prompt: Prompt, user: str) -> str:
        """The request as JSON text. Its UTF-8 bytes are what is sent and hashed, as prompt_hmac's body: a JSON object
        starts with "{", never with one of the content and quote digests' labels."""
        message = {
            "model": self._settings.model,
            "messages": [{"role": "system", "content": prompt.system}, {"role": "user", "content": user}],
            "max_tokens": self._settings.max_tokens,
            "temperature": 0,
            # No logprobs and no reasoning_effort: confidence is verbalized, and the answer must not vary with effort.
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": prompt.schema_name, "strict": True, "schema": prompt.schema},
            },
        }
        return json.dumps(message, ensure_ascii=False)

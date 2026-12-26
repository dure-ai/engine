"""What judging a record's candidates gives, and the rules that read it: which revision a candidate names, whether it
would change a value of that revision, which candidates only repeat a revision, and which name one revision together.

It holds no step on a record and reaches no port. The use case that judges a record makes these values, and the one
that makes its proposal reads them.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from dure_mem.domain.gates import same_condition_quotes, same_quote, values_preserved
from dure_mem.domain.models import ScopeRef
from dure_mem.domain.proposals import Verdict
from dure_mem.ports.llm import ExistingKnowledgeBrief, ExtractedClaimDraft, LlmComparisonResult
from dure_mem.ports.store import Lease

# The verdicts whose candidate would stand in its target's place. deleted retracts the target and states nothing new,
# so it has no values to compare.
_REPLACES_TARGET: frozenset[Verdict] = frozenset({"update", "contradict", "same"})


@dataclass(frozen=True)
class GatedCandidate:
    """A candidate whose quote is in the text and not suppressed. quote_start and quote_end index the stored text, and
    draft's quote_text is what the stored text has there; its other strings are in NFC like the text.
    conditions_quoted is False when a condition's quote is not in the text: the candidate is still judged, so a
    person sees what it would change, but it fails the gate (gate_failed)."""

    draft: ExtractedClaimDraft
    quote_start: int
    quote_end: int
    quote_norm_hmac: bytes
    conditions_quoted: bool


@dataclass(frozen=True)
class JudgedCandidate:
    """A candidate with the judge's answer about it and the revisions the judge was shown for it, nearest first.

    comparison keeps the answer as the judge gave it, so the id to show or to store is target's, never comparison's.
    The one value judging sets in comparison is the inconsistency duplicate_target, for a candidate that names a
    revision another candidate left for the proposal names too. There, and where candidates are attached, a
    candidate names the revision whose id its answer gives, shown to the judge or not: an answer about a revision
    the judge did not read still keeps the others from being settled without a person.

    What follows from the candidate, the answer and the revisions shown is read from them and kept nowhere else, so
    it cannot disagree with them."""

    candidate: GatedCandidate
    comparison: LlmComparisonResult
    shown: tuple[ExistingKnowledgeBrief, ...]

    @property
    def read_revision_ids(self) -> tuple[int, ...]:
        """The revisions the judge was shown, nearest first."""
        return tuple(brief.revision_id for brief in self.shown)

    @property
    def target(self) -> ExistingKnowledgeBrief | None:
        """The revision the judge named, and None when it named none or one it was not shown. It is looked up among
        the revisions the judge was shown, never in the store: an id it was not shown names nothing here, whatever
        the port made of the answer."""
        named = self.comparison.target_revision_id
        return next((brief for brief in self.shown if brief.revision_id == named), None)

    @property
    def value_changed(self) -> bool:
        """Whether the candidate would change a number, a date, a negation or an exception marker of target: whether,
        standing in target's place, it states other values than it in its claim, in its quote, or in its condition
        quotes taken together.

        Each is compared with its own counterpart. Counted over all the texts of a side, a negation that comes in
        the claim would stand in for one that goes with a dropped condition.
        """
        draft, target = self.candidate.draft, self.target
        if target is None or self.comparison.verdict not in _REPLACES_TARGET:
            return False
        return not (
            values_preserved([draft.claim_text], [target.claim_text])
            and values_preserved([draft.quote_text], [target.quote_text])
            and values_preserved([c.quote_text for c in draft.conditions], [c.quote_text for c in target.conditions])
        )


@dataclass(frozen=True)
class Judged:
    """A record whose candidates were judged at base_release_id, with those a proposal is made of: a candidate that
    only repeated a revision has joined that revision's sources and is not among them. The record stays collected
    until the proposal is made, which writes with lease. extractor_version names the model and prompt that extracted
    the candidates, hmac_key_id the key their quote HMACs were made with."""

    lease: Lease
    scope: ScopeRef
    base_release_id: int
    judge_version: str
    candidates: tuple[JudgedCandidate, ...]
    unclaimed_sentences: tuple[str, ...]
    extractor_version: str
    hmac_key_id: str

    def __post_init__(self) -> None:
        if not self.candidates:
            # A record whose candidates all joined a revision ends as attached, and a proposal is made of at least
            # one candidate.
            raise ValueError("a judged record has no candidate left for a proposal")

    @property
    def record_id(self) -> int:
        return self.lease.record_id


def with_duplicate_targets(judged: Sequence[JudgedCandidate]) -> list[JudgedCandidate]:
    """judged, with duplicate_target as the inconsistency of each candidate that names a revision another of them
    names too. An answer that was inconsistent already keeps its own. As in repeated_by_all, a candidate names the
    revision whose id its answer gives, shown to the judge or not.

    A proposal that held two candidates for one revision would apply one and drop the other without a word, so such
    candidates may only be rejected. judged is what the attach left for the proposal. The attach takes every
    candidate that names a revision or none of them (repeated_by_all), so those left that name one revision are
    all that named it. Candidates that all repeat a revision are among them when the revision took no source.
    """
    named = Counter(one.comparison.target_revision_id for one in judged)
    return [
        replace(one, comparison=replace(one.comparison, inconsistency="duplicate_target"))
        if _names_a_shared_revision(one.comparison, named)
        else one
        for one in judged
    ]


def _names_a_shared_revision(comparison: LlmComparisonResult, named: Mapping[int | None, int]) -> bool:
    revision = comparison.target_revision_id
    return revision is not None and comparison.inconsistency is None and named[revision] > 1


def repeated_by_all(judged: Sequence[JudgedCandidate]) -> list[int | None]:
    """For each candidate, the revision it only repeats (_repeated_revision), or None when another candidate names
    that revision without repeating it.

    Candidates that all repeat one revision say nothing it does not, and attaching the record to it once drops none
    of them. One that would change the revision has to reach a person together with those that repeat it: attached,
    they would leave it looking like the only candidate that names the revision.
    """
    repeated = [_repeated_revision(one) for one in judged]
    # The id in the answer, also when the judge was not shown that revision: an answer about a revision it did not
    # read decides nothing, but with it the candidates do not all repeat the revision, and a person sees them.
    named, repeats = Counter(one.comparison.target_revision_id for one in judged), Counter(repeated)
    return [revision if repeats[revision] == named[revision] else None for revision in repeated]


def _repeated_revision(judged: JudgedCandidate) -> int | None:
    """The revision a candidate only repeats, or None. The judge calls it the same as a revision it was shown, with
    no inconsistency and with its conditions preserved, and the text bears that out: its quote is that revision's
    quote, and both state their conditions in the same words. The judge's answer can only keep a candidate from
    this; what each side quotes decides.

    A candidate that failed the gate repeats nothing: a person has to see a condition the text does not state. The
    values of the two claim texts are not compared here: with the same quotes they differ only in how each was put
    into words, and the candidate's wording is not kept.
    """
    comparison, target, draft = judged.comparison, judged.target, judged.candidate.draft
    if comparison.verdict != "same" or comparison.inconsistency is not None or target is None:
        return None
    if not (judged.candidate.conditions_quoted and comparison.conditions_preserved):
        return None
    if not same_quote(draft.quote_text, target.quote_text):
        return None
    stated, stored = (c.quote_text for c in draft.conditions), (c.quote_text for c in target.conditions)
    return target.revision_id if same_condition_quotes(stated, stored) else None

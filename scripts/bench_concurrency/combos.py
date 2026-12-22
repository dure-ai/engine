"""The combinations: stage 1 (today's model limits) and stage 2 (other providers) from issue #69, each before the
request cap (a cap no run reaches) and after it (the default cap), and the time-limit run."""

from dataclasses import dataclass
from typing import Literal, get_args

from scripts.bench_concurrency.latency import LatencyName

Stage = Literal["stage1", "stage2", "timelimit"]
STAGES: tuple[Stage, ...] = get_args(Stage)

# Stages 1 and 2: high enough that queueing for the model slots alone cannot reach it, so a 504 there is a stack
# problem. The time-limit run uses a short limit on purpose. #69 ran it at 5 s; a model call is now not started with
# under 5 s left (config.CHAT_MIN_SECONDS_LEFT), so at 5 s every call would be refused unsent and the run would
# measure nothing. 15 s leaves room to send a call and still cuts most of the long-latency ones.
DEFAULT_TIME_LIMIT_S = 900.0
TIME_LIMIT_RUN_S = 15.0
# "Before the cap": a cap no run reaches. "After": the engine's default (ServerSettings.max_concurrent_requests).
CAP_OFF = 10_000
CAP_DEFAULT = 128
# Every client calls as one member of one org.
ORGS = 1
# Every READ_EVERY-th call of a client is the read-only call.
READ_EVERY = 10


@dataclass(frozen=True)
class Combination:
    """One point of the matrix. The per-org model limit equals the per-key limit, so with the bench's single org the
    per-key limit is the one that binds, not the per-org default of 4."""

    stage: Stage
    latency: LatencyName
    per_key: int
    pool: int
    clients: int
    cap: int
    time_limit_s: float = DEFAULT_TIME_LIMIT_S

    @property
    def is_time_limit_run(self) -> bool:
        return self.time_limit_s == TIME_LIMIT_RUN_S

    @property
    def over_cap(self) -> bool:
        """Each client has one call in flight, so more clients than places means some calls are refused."""
        return self.clients > self.cap

    @property
    def per_org(self) -> int:
        return self.per_key

    @property
    def name(self) -> str:
        base = f"{self.stage}-{self.latency}-k{self.per_key}-p{self.pool}-c{self.clients}-cap{self.cap}"
        return base if self.time_limit_s == DEFAULT_TIME_LIMIT_S else f"{base}-tl{self.time_limit_s:g}"


STAGE1: tuple[Combination, ...] = tuple(
    Combination("stage1", latency, per_key=8, pool=10, clients=clients, cap=cap)
    for latency in ("short", "long")
    for clients in (20, 80, 200)
    for cap in (CAP_OFF, CAP_DEFAULT)
)

# Pool 10 only: in #69 pool 30 gave the same numbers in every case.
STAGE2: tuple[Combination, ...] = tuple(
    Combination("stage2", "long", per_key=per_key, pool=10, clients=clients, cap=cap)
    for per_key in (32, 128)
    for clients in (80, 200)
    for cap in (CAP_OFF, CAP_DEFAULT)
)

# Today's settings at the steady target load, so the 504s come from the time limit, not from a flood.
TIME_LIMIT: tuple[Combination, ...] = (
    Combination("timelimit", "long", per_key=8, pool=10, clients=20, cap=CAP_DEFAULT, time_limit_s=TIME_LIMIT_RUN_S),
)

MATRIX: dict[Stage, tuple[Combination, ...]] = {"stage1": STAGE1, "stage2": STAGE2, "timelimit": TIME_LIMIT}


def by_name(name: str) -> Combination:
    for combos in MATRIX.values():
        for combo in combos:
            if combo.name == name:
                return combo
    raise KeyError(f"no combination named {name!r}")

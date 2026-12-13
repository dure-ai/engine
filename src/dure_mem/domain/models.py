"""Domain value objects (design v1.3 11.3 domain/models.py). Standard library only.

E08 needs only ScopeRef; the rest of this module (CallerPrincipal, RawRecord, ...) comes with E01.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ScopeType = Literal["personal", "team", "org"]


@dataclass(frozen=True)
class ScopeRef:
    org_id: str
    scope_type: ScopeType
    owner_id: str  # org: "*", team: team_id, personal: principal_id

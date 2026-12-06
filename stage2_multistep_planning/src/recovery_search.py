from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable

@dataclass
class RecoveryCandidate:
    skill: str
    value: float
    retrieval_score: float = 0.0

@dataclass
class SearchResult:
    sequence: list[str]
    score: float
    expected_success: float
    should_escalate: bool
    reason: str

def greedy_select(
    candidates: Iterable[RecoveryCandidate],
    success_threshold: float = 0.70,
    escalation_threshold: float = 0.35,
) -> SearchResult:
    candidates = sorted(list(candidates), key=lambda x: -x.value)
    if not candidates:
        return SearchResult([], 0.0, 0.0, True, "no_known_candidates")
    best = candidates[0]
    if best.value < escalation_threshold:
        return SearchResult([], best.value, best.value, True,
                            "all_known_values_below_escalation_threshold")
    return SearchResult(
        [best.skill], best.value, best.value, False,
        "known_recovery_above_success_threshold"
        if best.value >= success_threshold else "best_known_recovery_selected"
    )

def rank_for_search(candidates: Iterable[RecoveryCandidate], action_cost: float = 0.02):
    return sorted(
        candidates,
        key=lambda c: -(c.value - action_cost),
    )

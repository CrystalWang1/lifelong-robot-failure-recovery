from __future__ import annotations
from dataclasses import dataclass
from typing import Mapping
import math
import numpy as np
from .knowledge_base import RecoveryKnowledgeBase

@dataclass
class RetrievedCase:
    case_id: str
    recovery_skill: str
    failure_family: str
    distance: float
    similarity: float

class RecoveryRetriever:
    def __init__(self, kb: RecoveryKnowledgeBase, features: list[str]):
        self.kb = kb
        self.features = list(features)
        states = [kb.decode_state(r) for _, r in kb.validated_cases().iterrows()]
        self.mean = {}
        self.scale = {}
        for f in self.features:
            vals = np.array([float(s[f]) for s in states if f in s], dtype=float)
            self.mean[f] = float(vals.mean()) if len(vals) else 0.0
            sd = float(vals.std()) if len(vals) else 1.0
            self.scale[f] = sd if sd > 1e-12 else 1.0

    def _distance(self, q: Mapping[str,float], c: Mapping[str,float]) -> float:
        terms = []
        for f in self.features:
            if f not in q or f not in c:
                continue
            qv = (float(q[f]) - self.mean[f]) / self.scale[f]
            cv = (float(c[f]) - self.mean[f]) / self.scale[f]
            terms.append((qv-cv)**2)
        return math.inf if not terms else float(math.sqrt(sum(terms)/len(terms)))

    def retrieve_cases(self, query_state: Mapping[str,float], top_k: int = 5):
        out = []
        for _, row in self.kb.validated_cases().iterrows():
            d = self._distance(query_state, self.kb.decode_state(row))
            out.append(RetrievedCase(
                case_id=str(row["case_id"]),
                recovery_skill=str(row["recovery_skill"]),
                failure_family=str(row["failure_family"]),
                distance=d,
                similarity=0.0 if not np.isfinite(d) else 1.0/(1.0+d),
            ))
        out.sort(key=lambda x: x.distance)
        return out[:top_k]

    def retrieve_skills(self, query_state: Mapping[str,float], top_k_cases: int = 10):
        cases = self.retrieve_cases(query_state, top_k_cases)
        grouped = {}
        for c in cases:
            grouped.setdefault(c.recovery_skill, []).append(c)
        scored = []
        for skill, xs in grouped.items():
            scored.append({
                "recovery_skill": skill,
                "score": float(np.mean([x.similarity for x in xs])),
                "best_case_distance": min(x.distance for x in xs),
                "supporting_case_ids": [x.case_id for x in xs],
                "n_support": len(xs),
            })
        return sorted(scored, key=lambda x: (-x["score"], x["best_case_distance"]))

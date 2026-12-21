"""Standalone frozen simulator model scorer. Does not command a robot."""
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor

LOCAL_ACTIONS = ("REACQUIRE_OBJECT", "REPLAN_ARM", "RETRY_GRASP", "RETRY_GRASP_HIGH", "RETRY_GRASP_HIGHER")
STRATEGIES = ("adjust", "restore_nominal")
LOCAL_FIELDS = (
    "dock_error_m", "dock_yaw_error_rad", "object_displacement_norm",
    "nearest_aabb_gap_norm", "nearest_center_norm", "tcp_grasp_distance_norm",
    "state_reachable", "state_trajectory", "state_visible",
)
MISSION_FIELDS = (
    "free_fraction", "blocker_count", "relocation_available",
    "target_nearest_aabb_gap_norm", "target_nearest_center_norm",
    "target_object_displacement_norm", "target_tcp_grasp_distance_norm",
    "blocker_nearest_aabb_gap_norm", "blocker_nearest_center_norm",
    "blocker_object_displacement_norm", "blocker_tcp_grasp_distance_norm",
)
SCHEMAS = {
    "local": {"category": "action", "options": LOCAL_ACTIONS, "fields": LOCAL_FIELDS},
    "mission": {"category": "strategy", "options": STRATEGIES, "fields": MISSION_FIELDS},
}

def features(frame, kind):
    s = SCHEMAS[kind]
    cat = frame[s["category"]]
    if not cat.isin(s["options"]).all():
        raise ValueError(f"Unsupported {s['category']}; no trained estimate")
    x = pd.DataFrame(index=frame.index)
    for col in s["fields"]:
        x[col] = pd.to_numeric(frame[col], errors="raise").astype(float)
    if not np.isfinite(x.to_numpy()).all():
        raise ValueError("Required pre-action observation missing/nonfinite; abstain")
    for name in s["options"]:
        x[f"{s['category']}__{name}"] = cat.eq(name).astype(float)
    return x

class FrozenModels:
    """Scoring only. Candidate generation, preconditions, safety and verification stay external."""
    def __init__(self, model_dir):
        p = Path(model_dir)
        self.metadata = json.loads((p / "model_manifest.json").read_text(encoding="utf-8"))
        self.local = XGBClassifier()
        self.mission = XGBClassifier()
        self.cost = XGBRegressor()
        for obj, filename in ((self.local,"local_success.json"),(self.mission,"mission_success.json"),(self.cost,"mission_success_cost.json")):
            obj.load_model(p / filename)
    def _prepare(self, kind, rows):
        x = features(pd.DataFrame(rows), kind)
        if x.columns.tolist() != self.metadata["feature_columns"][kind]:
            raise ValueError("Model feature schema mismatch")
        return x
    def local_probabilities(self, rows):
        return self.local.predict_proba(self._prepare("local",rows))[:,1].tolist()
    def mission_estimates(self, rows, failure_penalty_seconds=120.0):
        if not math.isfinite(failure_penalty_seconds) or failure_penalty_seconds <= 0:
            raise ValueError("Failure penalty must be positive and finite")
        x = self._prepare("mission",rows)
        p = self.mission.predict_proba(x)[:,1]
        cost = np.maximum(0,self.cost.predict(x))
        return [{"estimated_success":float(a), "estimated_seconds_if_success":float(b),
                 "illustrative_loss":float(a*b+(1-a)*failure_penalty_seconds)} for a,b in zip(p,cost)]

"""Standalone frozen empirical scorers for V07A local skills and recovery sequences.
Simulator-only. No actuator commands or authority over safety/feasibility.
"""
from pathlib import Path
import math,json
import numpy as np
import pandas as pd
from xgboost import XGBClassifier,XGBRegressor

LOCAL_ACTIONS=("REACQUIRE_OBJECT","REACQUIRE_BURST","REDOCK_BASE","REPLAN_ARM","RETRY_GRASP","RETRY_GRASP_HIGH","RETRY_GRASP_HIGHER","RETRY_GRASP_YAW_ALIGNED")
STRATEGY_PAIRS={
    "grasp_choice":("grasp_standard_suffix","grasp_yaw_suffix"),
    "perception_choice":("single_frame_sequence","burst_then_fallback_sequence"),
    "dock_choice":("continue_sequence","redock_then_reacquire_sequence"),
}
STRATEGIES=tuple(a for pair in STRATEGY_PAIRS.values() for a in pair)
FAILURE_KINDS=("collision","grasp","perception","motion")
CONTINUOUS=("dock_error_m","dock_yaw_error_rad","cell_yaw_rad","grasp_yaw_error_rad","object_displacement_norm","nearest_aabb_gap_norm","nearest_center_norm","tcp_grasp_distance_norm")
STATES=("state_visible","state_reachable","state_trajectory","state_viewpoint")
FIELDS=CONTINUOUS+STATES

def features(frame,kind):
    cat="action" if kind=="local" else "strategy"
    options=LOCAL_ACTIONS if kind=="local" else STRATEGIES
    if not frame[cat].isin(options).all(): raise ValueError("Unsupported candidate")
    if not frame.initial_failure.isin(FAILURE_KINDS).all(): raise ValueError("Unsupported initial failure kind")
    x=pd.DataFrame(index=frame.index)
    for c in FIELDS:
        x[c]=pd.to_numeric(frame[c],errors="raise").astype(float)
    if not np.isfinite(x.to_numpy()).all(): raise ValueError("Missing or invalid measured input")
    if not x[list(STATES)].isin([0.,1.]).all().all(): raise ValueError("Invalid state flags")
    # Absolute angular errors are explicitly derived from measured raw features.
    x["abs_dock_yaw_error_rad"]=x.dock_yaw_error_rad.abs()
    x["abs_grasp_yaw_error_rad"]=x.grasp_yaw_error_rad.abs()
    for n in options: x[f"{cat}__{n}"]=frame[cat].eq(n).astype(float)
    for n in FAILURE_KINDS: x[f"initial_failure__{n}"]=frame.initial_failure.eq(n).astype(float)
    return x

class FrozenRecoveryModels:
    def __init__(self,model_dir):
        p=Path(model_dir)
        self.manifest=json.loads((p/"manifest.json").read_text(encoding="utf-8"))
        self.local=XGBClassifier();self.strategy=XGBClassifier();self.cost=XGBRegressor()
        self.delta_success=XGBRegressor();self.delta_elapsed=XGBRegressor()
        for m,n in ((self.local,"local_success.json"),(self.strategy,"sequence_success.json"),(self.cost,"sequence_elapsed.json"),(self.delta_success,"paired_delta_success.json"),(self.delta_elapsed,"paired_delta_elapsed.json")):
            m.load_model(p/n)
    def _x(self,rows,kind):
        x=features(pd.DataFrame(rows),kind)
        if list(x.columns)!=self.manifest["columns"][kind]:raise ValueError("Feature schema mismatch")
        return x
    def support(self,row,kind):
        key="action" if kind=="local" else "strategy"
        candidate=row.get(key)
        table=self.manifest["support"][kind].get(candidate)
        if table is None:return False,"Unobserved candidate"
        if row.get("initial_failure") not in table["initial_failure_kinds"]:return False,"Unobserved failure kind for candidate"
        for field,interval in table["ranges"].items():
            try:v=float(row[field])
            except (TypeError,ValueError,KeyError):return False,f"Missing {field}"
            lo,hi=interval; pad=.05*(hi-lo)+1e-6
            if not math.isfinite(v) or not lo-pad<=v<=hi+pad:return False,f"Out of support: {field}"
        return True,""
    def local_estimate(self,rows):
        for r in rows:
            ok,reason=self.support(r,"local")
            if not ok:raise ValueError(reason)
        return self.local.predict_proba(self._x(rows,"local"))[:,1].tolist()
    def sequence_estimate(self,decision_type,observation,failure_penalty_seconds=30.):
        """Compare only a supported, explicitly offered pair at its measured checkpoint.
        Score is uncalibrated experimental expected loss; never overrides safety gates.
        """
        if not math.isfinite(failure_penalty_seconds) or failure_penalty_seconds<=0:raise ValueError("Invalid penalty")
        if decision_type not in STRATEGY_PAIRS:raise ValueError("Unobserved choice set")
        rows=[dict(observation,strategy=s) for s in STRATEGY_PAIRS[decision_type]]
        for r in rows:
            ok,reason=self.support(r,"strategy")
            if not ok:return {"status":"abstain","reason":reason,"candidates":[]}
        x=self._x(rows,"strategy")
        p=self.strategy.predict_proba(x)[:,1]
        t=np.maximum(0,self.cost.predict(x))
        return {"status":"scored","candidates":[{"strategy":r["strategy"],"estimated_recovery_success":float(a),"estimated_remaining_action_seconds":float(b),
                "illustrative_expected_loss":float(b+failure_penalty_seconds*(1-a))} for r,a,b in zip(rows,p,t)]}

    def paired_advantage(self,decision_type,observation,failure_penalty_seconds=30.):
        """Exploratory matched difference estimates, not independent success probabilities."""
        if decision_type not in STRATEGY_PAIRS:raise ValueError("Unobserved choice set")
        if not math.isfinite(failure_penalty_seconds) or failure_penalty_seconds<=0:raise ValueError("Invalid penalty")
        rows=[dict(observation,strategy=s) for s in STRATEGY_PAIRS[decision_type]]
        for r in rows:
            ok,reason=self.support(r,"strategy")
            if not ok:return {"status":"abstain","reason":reason}
        x=self._x(rows[1:],"strategy")
        dp=float(np.clip(self.delta_success.predict(x)[0],-1,1));dt=float(self.delta_elapsed.predict(x)[0])
        return {"status":"scored","alternative_minus_legacy_success_estimate":dp,"alternative_minus_legacy_seconds":dt,
                "alternative_minus_legacy_illustrative_loss":dt-failure_penalty_seconds*dp}

r"""
experiments/research_v16_progress_aware_escalation.py

V16 RESEARCH: Progress-aware novelty detection and escalation.

Central idea
------------
Novelty should be detected in TWO ways:

1) Epistemic novelty:
   The router is uncertain from the current state distribution.
   -> ESCALATE_TO_LLM

2) Outcome novelty:
   The router is confident, but repeated recovery attempts fail to produce
   meaningful physical progress.
   -> ESCALATE_TO_LLM

This experiment freezes all learned models from V15:
- Core XGB: V6 transition-trained model
- Router: V12 learned router
- Adaptive XGB: V13 history-aware model

Only the runtime escalation logic changes.

Physical benchmark
------------------
Same physically grounded failure mechanisms as V15:
- LIDAR_CONTAMINATION
- RGBD_PHYSICAL_OCCLUSION
- CROSS_MODAL_DISAGREEMENT
- TRANSIENT_ACTUATOR_JAM

No LLM is actually called. An escalation is recorded explicitly.

Research question
-----------------
Does outcome-based escalation reduce repeated futile recovery attempts and
identify actuator-jam cases that state-distribution routing alone misses?

Run
---
py experiments\research_v16_progress_aware_escalation.py --episodes-per-type 40 --seed 18027 --progress-patience 2

Optional stricter/looser patience:
py experiments\research_v16_progress_aware_escalation.py --episodes-per-type 40 --seed 18027 --progress-patience 3

Outputs
-------
data/research_v16_progress_aware_episodes.csv
data/research_v16_progress_aware_steps.csv
results/research_v16_progress_aware_summary.csv
results/research_v16_progress_aware_by_type.csv
results/research_v16_escalation_reasons.csv
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pybullet as p


ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
DATA = ROOT / "data"
RES = ROOT / "results"
MOD = ROOT / "models"

V5_PATH = EXP / "emergent_failure_randomized_world_study_v5.py"
CORE_MODEL_PATH = MOD / "emergent_v6_transition_xgb.joblib"
ROUTER_MODEL_PATH = MOD / "open_world_v12_router_xgb.joblib"
ADAPTIVE_MODEL_PATH = MOD / "open_world_v13_history_adaptive_xgb.joblib"

EPISODES_OUT = DATA / "research_v16_progress_aware_episodes.csv"
STEPS_OUT = DATA / "research_v16_progress_aware_steps.csv"
SUMMARY_OUT = RES / "research_v16_progress_aware_summary.csv"
BY_TYPE_OUT = RES / "research_v16_progress_aware_by_type.csv"
ESCALATION_OUT = RES / "research_v16_escalation_reasons.csv"

FAULT_TYPES = [
    "LIDAR_CONTAMINATION",
    "RGBD_PHYSICAL_OCCLUSION",
    "CROSS_MODAL_DISAGREEMENT",
    "TRANSIENT_ACTUATOR_JAM",
]


@dataclass
class FaultContext:
    fault_type: str
    fault_body_ids: list
    occluder_id: int | None = None
    jam_attempts_remaining: int = 0
    lidar_interference_fraction: float = 0.0


def load_module(path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(f"Missing required file:\n  {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes-per-type", type=int, default=40)
    ap.add_argument("--seed", type=int, default=18027)
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--progress-patience", type=int, default=2)
    ap.add_argument("--progress-epsilon", type=float, default=1e-4)
    ap.add_argument("--gui", action="store_true")
    return ap.parse_args()


def load_policy(path: Path):
    b = joblib.load(path)
    return (
        b["model"],
        list(b["features"]),
        {int(v): k for k, v in b["action_mapping"].items()},
    )


def predict(model, features, inv, state):
    X = pd.DataFrame([[state[f] for f in features]], columns=features).astype(float)
    return inv[int(model.predict(X)[0])]


def router_probability(bundle, state):
    rf = bundle["router_features"]
    pf = bundle["policy_features"]

    x = {f: float(state[f]) for f in pf}
    x["no_progress_count"] = float(state.get("no_progress_count", 0))
    x["last_action_changed_state"] = float(
        state.get("last_action_changed_state", 1)
    )
    x["low_lidar_confidence"] = float(
        float(state["lidar_confidence"]) < 0.20
    )
    x["low_rgbd_confidence"] = float(
        float(state["valid_depth_fraction"]) < 0.20
        or float(state["perception_confidence"]) < 0.25
    )
    x["sensor_contradiction"] = float(
        int(state["lidar_est_traversable"]) == 1
        and (
            float(state["front_min_clearance_m"]) < 0.35
            or float(state["front_blockage_fraction"]) > 0.70
        )
    )

    X = pd.DataFrame([[x[f] for f in rf]], columns=rf).astype(float)
    return float(bundle["model"].predict_proba(X)[0, 1])


def route(bundle, state):
    p_ad = router_probability(bundle, state)
    cthr = float(bundle["core_threshold"])
    athr = float(bundle["adaptive_threshold"])

    if p_ad <= cthr:
        return "CORE", p_ad
    if p_ad >= athr:
        return "ADAPTIVE", p_ad
    return "LLM", p_ad


def create_box(center, half_extents, rgba):
    c = p.createCollisionShape(
        p.GEOM_BOX,
        halfExtents=half_extents,
    )
    v = p.createVisualShape(
        p.GEOM_BOX,
        halfExtents=half_extents,
        rgbaColor=rgba,
    )
    return p.createMultiBody(
        baseMass=0.0,
        baseCollisionShapeIndex=c,
        baseVisualShapeIndex=v,
        basePosition=center,
    )


def clean_world(v3, env, episode):
    spec = v3.EpisodeSpec(
        episode=episode,
        disturbances=tuple(),
        obstacle_distance=0.50,
        obstacle_half_x=0.10,
        obstacle_half_y=0.20,
        base_dx=0.0,
        base_dy=0.0,
        base_yaw_deg=0.0,
        object_dx=0.0,
        object_dy=0.0,
    )
    world, _ = v3.build_world(env, spec)
    return world


def lidar_origin(env, world):
    bp, _ = env.get_base_pose(world)
    return np.array([bp[0], bp[1], 0.25], dtype=float)


def make_lidar_contamination(v3, env, world, rng):
    origin = lidar_origin(env, world)
    body_ids = []

    n_posts = int(rng.integers(5, 9))
    angles = rng.choice(
        np.arange(-75, 76, 15),
        size=n_posts,
        replace=False,
    )

    for deg in angles:
        a = math.radians(float(deg))
        r = float(rng.uniform(0.12, 0.22))
        center = (
            float(origin[0] + r * math.cos(a)),
            float(origin[1] + r * math.sin(a)),
            0.25,
        )
        body_ids.append(
            create_box(
                center,
                (0.025, 0.025, 0.12),
                (0.20, 0.20, 0.20, 1.0),
            )
        )

    p.stepSimulation()
    return body_ids


def measure_lidar_interference(env, world, body_ids):
    bp, yaw = env.get_base_pose(world)
    origin = (bp[0], bp[1], 0.25)

    hits = 0
    total = 0

    for deg in range(-90, 91, 5):
        a = yaw + math.radians(deg)
        end = (
            origin[0] + 0.30 * math.cos(a),
            origin[1] + 0.30 * math.sin(a),
            0.25,
        )
        hit = p.rayTest(origin, end)[0]
        total += 1
        if int(hit[0]) in body_ids:
            hits += 1

    return hits / max(1, total)


def make_rgbd_occluder(v3, env, world, rng, elevated=False):
    cam = np.array(v3.camera_pose(env, world), dtype=float)
    obj, _ = v3.target_geometry(world)
    obj = np.array(obj, dtype=float)

    frac = float(rng.uniform(0.45, 0.62))
    center = cam + frac * (obj - cam)

    if elevated:
        center[2] = max(float(center[2]), 0.48)
        half = (
            float(rng.uniform(0.09, 0.13)),
            float(rng.uniform(0.10, 0.16)),
            0.12,
        )
    else:
        half = (
            float(rng.uniform(0.08, 0.12)),
            float(rng.uniform(0.10, 0.16)),
            float(rng.uniform(0.15, 0.22)),
        )

    return create_box(
        tuple(float(v) for v in center),
        half,
        (0.75, 0.20, 0.20, 0.95),
    )


def inject_fault(v3, env, world, fault_type, rng):
    ctx = FaultContext(
        fault_type=fault_type,
        fault_body_ids=[],
    )

    if fault_type == "LIDAR_CONTAMINATION":
        ctx.fault_body_ids = make_lidar_contamination(
            v3, env, world, rng
        )

    elif fault_type == "RGBD_PHYSICAL_OCCLUSION":
        occ = make_rgbd_occluder(
            v3, env, world, rng, elevated=False
        )
        ctx.occluder_id = occ
        ctx.fault_body_ids = [occ]

    elif fault_type == "CROSS_MODAL_DISAGREEMENT":
        occ = make_rgbd_occluder(
            v3, env, world, rng, elevated=True
        )
        ctx.occluder_id = occ
        ctx.fault_body_ids = [occ]

    elif fault_type == "TRANSIENT_ACTUATOR_JAM":
        ctx.jam_attempts_remaining = int(
            rng.integers(2, 4)
        )

    return ctx


def remove_fault_bodies(ctx):
    for body_id in list(ctx.fault_body_ids):
        try:
            p.removeBody(body_id)
        except Exception:
            pass
    ctx.fault_body_ids = []
    ctx.occluder_id = None
    p.stepSimulation()


def sense(v3, env, world, ctx):
    s = dict(v3.sense(env, world))

    if ctx.fault_type == "LIDAR_CONTAMINATION" and ctx.fault_body_ids:
        frac = measure_lidar_interference(
            env, world, ctx.fault_body_ids
        )
        ctx.lidar_interference_fraction = frac

        health_conf = max(
            0.02,
            min(1.0, 1.0 - 2.5 * frac),
        )
        s["lidar_confidence"] = min(
            float(s["lidar_confidence"]),
            float(health_conf),
        )

    return s


def progress_vector(s):
    keys = [
        "front_min_clearance_m",
        "front_blockage_fraction",
        "visibility_fraction",
        "valid_depth_fraction",
        "perception_confidence",
        "estimated_shift_m_filled",
        "observed_base_error_m",
        "ik_failed",
    ]
    return np.array(
        [float(s.get(k, 0.0)) for k in keys],
        dtype=float,
    )


def enrich_history(
    s,
    previous_action,
    no_progress_count,
    changed,
    delta,
):
    x = dict(s)
    x["no_progress_count"] = int(no_progress_count)
    x["same_action_count"] = int(no_progress_count)
    x["last_action_changed_state"] = int(changed)
    x["state_change_magnitude"] = float(delta)
    x["repeated_no_progress_flag"] = int(
        no_progress_count >= 2 and not changed
    )
    x["last_action"] = previous_action
    return x


def signature(s, ctx):
    labels = []

    if (
        ctx.fault_type == "LIDAR_CONTAMINATION"
        and float(s["lidar_confidence"]) < 0.20
    ):
        labels.append("LIDAR_HEALTH")

    if (
        int(s["object_detected"]) == 0
        or float(s["perception_confidence"]) < 0.65
        or int(s["movement_known"]) == 0
    ):
        labels.append("RGBD")

    if (
        int(s["lidar_est_traversable"]) == 1
        and (
            int(s["object_detected"]) == 0
            or float(s["perception_confidence"]) < 0.25
        )
    ):
        labels.append("CROSS_MODAL")

    if int(s.get("no_progress_count", 0)) >= 2:
        labels.append("NO_PROGRESS")

    return "|".join(labels) if labels else "NONE"


def resolved(s, ctx):
    if ctx.fault_type == "LIDAR_CONTAMINATION":
        return (
            not ctx.fault_body_ids
            and float(s["lidar_confidence"]) >= 0.20
        )

    if ctx.fault_type in {
        "RGBD_PHYSICAL_OCCLUSION",
        "CROSS_MODAL_DISAGREEMENT",
    }:
        return (
            ctx.occluder_id is None
            and int(s["object_detected"]) == 1
            and float(s["perception_confidence"]) >= 0.65
            and int(s["movement_known"]) == 1
        )

    if ctx.fault_type == "TRANSIENT_ACTUATOR_JAM":
        return ctx.jam_attempts_remaining <= 0

    return False


def execute_recovery(v5, v3, env, world, ctx, action):
    if action == "SEARCH_AND_REOBSERVE":
        if ctx.fault_type in {
            "LIDAR_CONTAMINATION",
            "RGBD_PHYSICAL_OCCLUSION",
            "CROSS_MODAL_DISAGREEMENT",
        }:
            remove_fault_bodies(ctx)
            return True

        p.stepSimulation()
        return True

    if (
        ctx.fault_type == "TRANSIENT_ACTUATOR_JAM"
        and ctx.jam_attempts_remaining > 0
    ):
        ctx.jam_attempts_remaining -= 1
        p.stepSimulation()
        return False

    ok, _ = v5.execute_action(
        v3,
        env,
        world,
        None,
        action,
    )
    return bool(ok)


def run_episode(
    episode,
    fault_type,
    rng,
    v5,
    v3,
    env,
    core_model,
    core_features,
    core_inv,
    adaptive_model,
    adaptive_features,
    adaptive_inv,
    router_bundle,
    max_steps,
    progress_patience,
    progress_epsilon,
):
    world = clean_world(v3, env, episode)
    ctx = inject_fault(v3, env, world, fault_type, rng)

    step_rows = []
    previous_action = ""
    prev_vec = None
    no_progress_count = 0

    first_raw = sense(v3, env, world, ctx)
    first_state = enrich_history(
        first_raw,
        previous_action="",
        no_progress_count=0,
        changed=1,
        delta=1.0,
    )
    initial_signature = signature(first_state, ctx)

    escalation_reason = ""
    escalated = False

    for step in range(1, max_steps + 1):
        raw = sense(v3, env, world, ctx)
        cur_vec = progress_vector(raw)

        if prev_vec is None:
            changed = 1
            delta = 1.0
        else:
            delta = float(np.linalg.norm(cur_vec - prev_vec))
            changed = int(delta > progress_epsilon)

        if previous_action:
            if changed:
                no_progress_count = 0
            else:
                no_progress_count += 1

        state = enrich_history(
            raw,
            previous_action,
            no_progress_count,
            changed,
            delta,
        )

        sig = signature(state, ctx)

        if resolved(state, ctx):
            return {
                "episode": episode,
                "fault_type": fault_type,
                "resolved_locally": 1,
                "requires_llm": int(escalated),
                "escalation_reason": escalation_reason,
                "steps": len(step_rows),
                "initial_signature": initial_signature,
                "final_signature": sig,
                "max_no_progress_count": max(
                    [r["no_progress_count"] for r in step_rows],
                    default=0,
                ),
            }, step_rows

        # ------------------------------------------------------------
        # NEW V16 OUTCOME-NOVELTY CHECK
        # ------------------------------------------------------------
        if no_progress_count >= progress_patience:
            escalated = True
            escalation_reason = "OUTCOME_NO_PROGRESS"

            step_rows.append({
                "episode": episode,
                "fault_type": fault_type,
                "step": step,
                "signature": sig,
                "route": "LLM",
                "escalation_reason": escalation_reason,
                "p_adaptive": np.nan,
                "action": "ESCALATE_TO_LLM",
                "execution_ok": 0,
                "no_progress_count": no_progress_count,
                "state_change_magnitude": delta,
                "lidar_confidence": state["lidar_confidence"],
                "perception_confidence": state["perception_confidence"],
                "valid_depth_fraction": state["valid_depth_fraction"],
                "object_detected": state["object_detected"],
                "lidar_est_traversable": state["lidar_est_traversable"],
            })
            break

        # State-distribution router.
        chosen_route, p_ad = route(router_bundle, state)

        if chosen_route == "LLM":
            escalated = True
            escalation_reason = "EPISTEMIC_ROUTER_REJECT"

            step_rows.append({
                "episode": episode,
                "fault_type": fault_type,
                "step": step,
                "signature": sig,
                "route": "LLM",
                "escalation_reason": escalation_reason,
                "p_adaptive": p_ad,
                "action": "ESCALATE_TO_LLM",
                "execution_ok": 0,
                "no_progress_count": no_progress_count,
                "state_change_magnitude": delta,
                "lidar_confidence": state["lidar_confidence"],
                "perception_confidence": state["perception_confidence"],
                "valid_depth_fraction": state["valid_depth_fraction"],
                "object_detected": state["object_detected"],
                "lidar_est_traversable": state["lidar_est_traversable"],
            })
            break

        if chosen_route == "CORE":
            action = predict(
                core_model,
                core_features,
                core_inv,
                state,
            )
        else:
            action = predict(
                adaptive_model,
                adaptive_features,
                adaptive_inv,
                state,
            )

        ok = execute_recovery(
            v5,
            v3,
            env,
            world,
            ctx,
            action,
        )

        step_rows.append({
            "episode": episode,
            "fault_type": fault_type,
            "step": step,
            "signature": sig,
            "route": chosen_route,
            "escalation_reason": "",
            "p_adaptive": p_ad,
            "action": action,
            "execution_ok": int(ok),
            "no_progress_count": no_progress_count,
            "state_change_magnitude": delta,
            "lidar_confidence": state["lidar_confidence"],
            "perception_confidence": state["perception_confidence"],
            "valid_depth_fraction": state["valid_depth_fraction"],
            "object_detected": state["object_detected"],
            "lidar_est_traversable": state["lidar_est_traversable"],
        })

        previous_action = action
        prev_vec = cur_vec

    final_raw = sense(v3, env, world, ctx)
    final_state = enrich_history(
        final_raw,
        previous_action,
        no_progress_count,
        1,
        0.0,
    )

    return {
        "episode": episode,
        "fault_type": fault_type,
        "resolved_locally": int(resolved(final_state, ctx)),
        "requires_llm": int(escalated),
        "escalation_reason": escalation_reason,
        "steps": len(step_rows),
        "initial_signature": initial_signature,
        "final_signature": signature(final_state, ctx),
        "max_no_progress_count": max(
            [r["no_progress_count"] for r in step_rows],
            default=0,
        ),
    }, step_rows


def main():
    args = parse_args()

    v5 = load_module(V5_PATH, "research_v16_v5")
    v3 = load_module(v5.V3_PATH, "research_v16_v3")
    env = load_module(v3.ENV_PATH, "research_v16_env")

    core_model, core_features, core_inv = load_policy(CORE_MODEL_PATH)
    adaptive_model, adaptive_features, adaptive_inv = load_policy(ADAPTIVE_MODEL_PATH)
    router_bundle = joblib.load(ROUTER_MODEL_PATH)

    rng = np.random.default_rng(args.seed)

    p.connect(p.GUI if args.gui else p.DIRECT)

    episode_rows = []
    step_rows = []

    try:
        ep = 0

        for fault_type in FAULT_TYPES:
            for _ in range(args.episodes_per_type):
                ep += 1

                episode_summary, rows = run_episode(
                    ep,
                    fault_type,
                    rng,
                    v5,
                    v3,
                    env,
                    core_model,
                    core_features,
                    core_inv,
                    adaptive_model,
                    adaptive_features,
                    adaptive_inv,
                    router_bundle,
                    args.max_steps,
                    args.progress_patience,
                    args.progress_epsilon,
                )

                episode_rows.append(episode_summary)
                step_rows.extend(rows)

                print(
                    f"[{ep:4d}] "
                    f"{fault_type:<27} | "
                    f"local={episode_summary['resolved_locally']} | "
                    f"LLM={episode_summary['requires_llm']} | "
                    f"reason={episode_summary['escalation_reason'] or '-':<23} | "
                    f"steps={episode_summary['steps']}"
                )

    finally:
        p.disconnect()

    episodes = pd.DataFrame(episode_rows)
    steps = pd.DataFrame(step_rows)

    episodes.to_csv(EPISODES_OUT, index=False)
    steps.to_csv(STEPS_OUT, index=False)

    summary = pd.DataFrame([{
        "n": len(episodes),
        "local_resolution_rate": episodes["resolved_locally"].mean(),
        "llm_episode_rate": episodes["requires_llm"].mean(),
        "mean_steps": episodes["steps"].mean(),
        "outcome_escalation_rate": np.mean(
            episodes["escalation_reason"] == "OUTCOME_NO_PROGRESS"
        ),
        "epistemic_escalation_rate": np.mean(
            episodes["escalation_reason"] == "EPISTEMIC_ROUTER_REJECT"
        ),
    }])

    summary.to_csv(SUMMARY_OUT, index=False)

    by_type = (
        episodes.groupby("fault_type")
        .agg(
            n=("episode", "size"),
            local_resolution_rate=("resolved_locally", "mean"),
            llm_episode_rate=("requires_llm", "mean"),
            mean_steps=("steps", "mean"),
            mean_max_no_progress=("max_no_progress_count", "mean"),
        )
        .reset_index()
    )

    by_type["outcome_escalation_rate"] = [
        np.mean(
            episodes.loc[
                episodes["fault_type"] == ft,
                "escalation_reason",
            ] == "OUTCOME_NO_PROGRESS"
        )
        for ft in by_type["fault_type"]
    ]

    by_type["epistemic_escalation_rate"] = [
        np.mean(
            episodes.loc[
                episodes["fault_type"] == ft,
                "escalation_reason",
            ] == "EPISTEMIC_ROUTER_REJECT"
        )
        for ft in by_type["fault_type"]
    ]

    by_type.to_csv(BY_TYPE_OUT, index=False)

    escalation_reasons = (
        episodes.assign(
            escalation_reason=episodes["escalation_reason"].replace("", "NONE")
        )
        .groupby(["fault_type", "escalation_reason"])
        .size()
        .reset_index(name="n")
    )

    escalation_reasons.to_csv(
        ESCALATION_OUT,
        index=False,
    )

    print()
    print("=" * 140)
    print("V16 PROGRESS-AWARE NOVELTY / ESCALATION SUMMARY")
    print("=" * 140)
    print(
        f"Local resolution rate: "
        f"{summary.iloc[0]['local_resolution_rate']*100:.2f}%"
    )
    print(
        f"LLM episode rate: "
        f"{summary.iloc[0]['llm_episode_rate']*100:.2f}%"
    )
    print(
        f"Outcome-based escalation: "
        f"{summary.iloc[0]['outcome_escalation_rate']*100:.2f}%"
    )
    print(
        f"Epistemic/router escalation: "
        f"{summary.iloc[0]['epistemic_escalation_rate']*100:.2f}%"
    )
    print(
        f"Mean steps before resolution/escalation: "
        f"{summary.iloc[0]['mean_steps']:.2f}"
    )

    print()
    print("BY PHYSICAL FAILURE MECHANISM")
    print("-" * 140)
    print(by_type.to_string(index=False))

    print()
    print("ESCALATION REASONS")
    print("-" * 140)
    print(escalation_reasons.to_string(index=False))

    if len(steps):
        route_table = (
            steps.groupby(["fault_type", "route"])
            .size()
            .unstack(fill_value=0)
        )

        print()
        print("ROUTING COUNTS")
        print("-" * 140)
        print(route_table.to_string())

    print()
    print("Saved:")
    print(f"  {EPISODES_OUT}")
    print(f"  {STEPS_OUT}")
    print(f"  {SUMMARY_OUT}")
    print(f"  {BY_TYPE_OUT}")
    print(f"  {ESCALATION_OUT}")


if __name__ == "__main__":
    main()

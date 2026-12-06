r"""
experiments/research_v15_physical_open_world.py

V15 RESEARCH: Physically grounded open-world failures in PyBullet.

Why this experiment
-------------------
Earlier open-world studies (V8-V14) demonstrated selective routing, LLM-derived
knowledge transfer, catastrophic-forgetting avoidance, and a stable
Core + Router + Adaptive architecture. However, several "novel" failure states
were created by modifying sensor summaries or history variables directly.

V15 closes that realism gap.

Instead of editing the final feature vector first, V15 changes the PyBullet
world or execution process and then lets failure evidence emerge from sensing.

Four physically grounded mechanisms
------------------------------------
1) LIDAR_CONTAMINATION
   A small physical shroud / near-field clutter is spawned around the LiDAR
   sensing height. Ray interference is measured from PyBullet ray tests and
   converted into a sensor-health confidence.

2) RGBD_PHYSICAL_OCCLUSION
   A real PyBullet box is placed between the RGB-D camera and the target.
   The existing RGB-D ray-casting code measures reduced visibility/depth.

3) CROSS_MODAL_DISAGREEMENT
   A physical visual occluder is placed above the 2-D LiDAR scan plane:
   LiDAR can remain clear while the RGB-D target view is physically blocked.
   The disagreement therefore emerges from sensor geometry.

4) TRANSIENT_ACTUATOR_JAM
   Recovery execution is physically suppressed for repeated attempts.
   "No progress" is derived from unchanged sensed state across time rather than
   inserted directly as a final failure label.

Architecture under test
-----------------------
state -> V12 learned router
      -> CORE: V6 Transition XGB
      -> ADAPTIVE: V13 history-aware Adaptive XGB
      -> LLM reject: counted explicitly (no oracle substitution)

No LLM is called in this first physical-grounding benchmark. Escalation means
"the deployed architecture would ask the LLM here."

Research question
-----------------
Does the architecture learned from the earlier synthetic/open-world phase
generalize when the corresponding failures arise from physical PyBullet
geometry and execution dynamics?

Run
---
py experiments\research_v15_physical_open_world.py --episodes-per-type 40 --seed 17027

Optional GUI sanity check
-------------------------
py experiments\research_v15_physical_open_world.py --episodes-per-type 4 --seed 17027 --gui

Outputs
-------
data/research_v15_physical_open_world_episodes.csv
data/research_v15_physical_open_world_steps.csv
results/research_v15_physical_open_world_summary.csv
results/research_v15_physical_open_world_by_type.csv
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

EPISODES_OUT = DATA / "research_v15_physical_open_world_episodes.csv"
STEPS_OUT = DATA / "research_v15_physical_open_world_steps.csv"
SUMMARY_OUT = RES / "research_v15_physical_open_world_summary.csv"
BY_TYPE_OUT = RES / "research_v15_physical_open_world_by_type.csv"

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
    ap.add_argument("--seed", type=int, default=17027)
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--gui", action="store_true")
    return ap.parse_args()


def load_policy(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Missing model:\n  {path}")
    b = joblib.load(path)
    return (
        b["model"],
        list(b["features"]),
        {int(v): k for k, v in b["action_mapping"].items()},
    )


def predict(model, features, inv, state):
    X = pd.DataFrame(
        [[state[f] for f in features]],
        columns=features,
    ).astype(float)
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

    X = pd.DataFrame(
        [[x[f] for f in rf]],
        columns=rf,
    ).astype(float)

    return float(bundle["model"].predict_proba(X)[0, 1])


def route(bundle, state):
    q = router_probability(bundle, state)
    cthr = float(bundle["core_threshold"])
    athr = float(bundle["adaptive_threshold"])

    if q <= cthr:
        return "CORE", q
    if q >= athr:
        return "ADAPTIVE", q
    return "LLM", q


def create_colored_box(center, half_extents, rgba):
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
    """
    Spawn short physical posts close to the LiDAR scan plane. The posts create
    near-field ray interference. Their fraction is measured with ray tests.
    """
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
            create_colored_box(
                center,
                (0.025, 0.025, 0.12),
                (0.20, 0.20, 0.20, 1.0),
            )
        )

    p.stepSimulation()
    return body_ids


def measure_lidar_interference(env, world, body_ids):
    """
    Measure how many 2-D LiDAR rays hit the newly spawned contaminant geometry
    within 0.30 m. This is the physical basis for the health confidence.
    """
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
    """
    Physical line-of-sight occluder between the RGB-D camera and target.

    elevated=True keeps the box above the 2-D LiDAR z=0.25 plane, creating
    physically grounded cross-modal disagreement.
    """
    cam = np.array(v3.camera_pose(env, world), dtype=float)
    obj, _ = v3.target_geometry(world)
    obj = np.array(obj, dtype=float)

    frac = float(rng.uniform(0.45, 0.62))
    center = cam + frac * (obj - cam)

    if elevated:
        # Visual occluder intersects camera-target line but its bottom is kept
        # above the LiDAR plane where possible.
        half_z = 0.12
        center[2] = max(float(center[2]), 0.48)
        half = (
            float(rng.uniform(0.09, 0.13)),
            float(rng.uniform(0.10, 0.16)),
            half_z,
        )
    else:
        half = (
            float(rng.uniform(0.08, 0.12)),
            float(rng.uniform(0.10, 0.16)),
            float(rng.uniform(0.15, 0.22)),
        )

    return create_colored_box(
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

    else:
        raise ValueError(fault_type)

    p.stepSimulation()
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


def physical_sense(v3, env, world, ctx):
    """
    Start with the corrected V3 physical sensor stack. Then add only
    health/history quantities that are derived from the injected physical
    fault, not from a preassigned symbolic failure label.
    """
    s = dict(v3.sense(env, world))

    if ctx.fault_type == "LIDAR_CONTAMINATION" and ctx.fault_body_ids:
        frac = measure_lidar_interference(
            env,
            world,
            ctx.fault_body_ids,
        )
        ctx.lidar_interference_fraction = frac

        # Sensor-health confidence is computed from actual near-field ray
        # interference. High interference -> low sensor reliability.
        health_conf = max(
            0.02,
            min(1.0, 1.0 - 2.5 * frac),
        )

        s["lidar_confidence"] = min(
            float(s["lidar_confidence"]),
            float(health_conf),
        )

    return s


def state_vector_for_progress(s):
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


def enrich_history(s, previous_action, no_progress_count, changed, delta):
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


def physical_failure_signature(s, ctx):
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


def fault_resolved(s, ctx):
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


def execute_physical_recovery(
    v5,
    v3,
    env,
    world,
    ctx,
    action,
):
    """
    Execute recovery while preserving the physical meaning of each V15 fault.
    """

    # Active sensing can physically clear a camera occluder or near-field
    # contaminant, representing a viewpoint change / sensor cleaning maneuver.
    if action == "SEARCH_AND_REOBSERVE":
        if ctx.fault_type in {
            "LIDAR_CONTAMINATION",
            "RGBD_PHYSICAL_OCCLUSION",
            "CROSS_MODAL_DISAGREEMENT",
        }:
            remove_fault_bodies(ctx)
            return True

        # For a transient actuator jam, re-observation itself does not fake
        # progress. It only gathers information.
        p.stepSimulation()
        return True

    # Transient actuator jam: commanded recovery is issued but the robot does
    # not physically move for the first N attempts.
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
):
    world = clean_world(
        v3,
        env,
        episode,
    )

    ctx = inject_fault(
        v3,
        env,
        world,
        fault_type,
        rng,
    )

    rows = []
    previous_action = ""
    prev_vec = None
    no_progress_count = 0
    escalated = False

    first_raw = physical_sense(
        v3,
        env,
        world,
        ctx,
    )
    first_state = enrich_history(
        first_raw,
        previous_action="",
        no_progress_count=0,
        changed=1,
        delta=1.0,
    )
    initial_signature = physical_failure_signature(
        first_state,
        ctx,
    )

    for step in range(1, max_steps + 1):
        raw = physical_sense(
            v3,
            env,
            world,
            ctx,
        )
        cur_vec = state_vector_for_progress(raw)

        if prev_vec is None:
            changed = 1
            delta = 1.0
        else:
            delta = float(
                np.linalg.norm(cur_vec - prev_vec)
            )
            changed = int(delta > 1e-4)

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

        signature = physical_failure_signature(
            state,
            ctx,
        )

        if fault_resolved(state, ctx):
            return {
                "episode": episode,
                "fault_type": fault_type,
                "initial_signature": initial_signature,
                "task_success": 1,
                "requires_llm": int(escalated),
                "steps": len(rows),
                "final_signature": signature,
                "lidar_interference_fraction": float(
                    ctx.lidar_interference_fraction
                ),
            }, rows

        chosen_route, p_ad = route(
            router_bundle,
            state,
        )

        if chosen_route == "CORE":
            action = predict(
                core_model,
                core_features,
                core_inv,
                state,
            )

        elif chosen_route == "ADAPTIVE":
            action = predict(
                adaptive_model,
                adaptive_features,
                adaptive_inv,
                state,
            )

        else:
            escalated = True
            rows.append({
                "episode": episode,
                "fault_type": fault_type,
                "step": step,
                "signature": signature,
                "route": "LLM",
                "p_adaptive": p_ad,
                "action": "ESCALATE_TO_LLM",
                "execution_ok": 0,
                "no_progress_count": no_progress_count,
                "lidar_confidence": state["lidar_confidence"],
                "perception_confidence": state["perception_confidence"],
                "valid_depth_fraction": state["valid_depth_fraction"],
                "object_detected": state["object_detected"],
                "lidar_est_traversable": state["lidar_est_traversable"],
                "lidar_interference_fraction": ctx.lidar_interference_fraction,
            })
            break

        ok = execute_physical_recovery(
            v5,
            v3,
            env,
            world,
            ctx,
            action,
        )

        rows.append({
            "episode": episode,
            "fault_type": fault_type,
            "step": step,
            "signature": signature,
            "route": chosen_route,
            "p_adaptive": p_ad,
            "action": action,
            "execution_ok": int(ok),
            "no_progress_count": no_progress_count,
            "lidar_confidence": state["lidar_confidence"],
            "perception_confidence": state["perception_confidence"],
            "valid_depth_fraction": state["valid_depth_fraction"],
            "object_detected": state["object_detected"],
            "lidar_est_traversable": state["lidar_est_traversable"],
            "lidar_interference_fraction": ctx.lidar_interference_fraction,
        })

        previous_action = action
        prev_vec = cur_vec

    final_raw = physical_sense(
        v3,
        env,
        world,
        ctx,
    )
    final_state = enrich_history(
        final_raw,
        previous_action,
        no_progress_count,
        1,
        0.0,
    )

    success = int(
        fault_resolved(
            final_state,
            ctx,
        )
    )

    return {
        "episode": episode,
        "fault_type": fault_type,
        "initial_signature": initial_signature,
        "task_success": success,
        "requires_llm": int(escalated),
        "steps": len(rows),
        "final_signature": physical_failure_signature(
            final_state,
            ctx,
        ),
        "lidar_interference_fraction": float(
            ctx.lidar_interference_fraction
        ),
    }, rows


def main():
    args = parse_args()

    for path in [
        V5_PATH,
        CORE_MODEL_PATH,
        ROUTER_MODEL_PATH,
        ADAPTIVE_MODEL_PATH,
    ]:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing required file:\n  {path}"
            )

    v5 = load_module(
        V5_PATH,
        "research_v15_v5",
    )
    v3 = load_module(
        v5.V3_PATH,
        "research_v15_v3",
    )
    env = load_module(
        v3.ENV_PATH,
        "research_v15_env",
    )

    core_model, core_features, core_inv = load_policy(
        CORE_MODEL_PATH
    )
    adaptive_model, adaptive_features, adaptive_inv = load_policy(
        ADAPTIVE_MODEL_PATH
    )
    router_bundle = joblib.load(
        ROUTER_MODEL_PATH
    )

    rng = np.random.default_rng(
        args.seed
    )

    connection = (
        p.GUI
        if args.gui
        else p.DIRECT
    )
    p.connect(connection)

    episode_rows = []
    step_rows = []

    try:
        ep = 0

        for fault_type in FAULT_TYPES:
            for _ in range(
                args.episodes_per_type
            ):
                ep += 1

                summary, steps = run_episode(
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
                )

                episode_rows.append(summary)
                step_rows.extend(steps)

                print(
                    f"[{ep:4d}] "
                    f"{fault_type:<27} | "
                    f"success={summary['task_success']} | "
                    f"LLM={summary['requires_llm']} | "
                    f"steps={summary['steps']} | "
                    f"initial={summary['initial_signature']}"
                )

    finally:
        try:
            p.disconnect()
        except Exception:
            pass

    episodes = pd.DataFrame(
        episode_rows
    )
    steps = pd.DataFrame(
        step_rows
    )

    episodes.to_csv(
        EPISODES_OUT,
        index=False,
    )
    steps.to_csv(
        STEPS_OUT,
        index=False,
    )

    summary = pd.DataFrame([
        {
            "n": len(episodes),
            "success_rate": episodes["task_success"].mean(),
            "llm_episode_rate": episodes["requires_llm"].mean(),
            "mean_steps": episodes["steps"].mean(),
        }
    ])

    summary.to_csv(
        SUMMARY_OUT,
        index=False,
    )

    by_type = (
        episodes.groupby("fault_type")
        .agg(
            n=("episode", "size"),
            success_rate=("task_success", "mean"),
            llm_episode_rate=("requires_llm", "mean"),
            mean_steps=("steps", "mean"),
            mean_lidar_interference=(
                "lidar_interference_fraction",
                "mean",
            ),
        )
        .reset_index()
    )

    by_type.to_csv(
        BY_TYPE_OUT,
        index=False,
    )

    print()
    print("=" * 132)
    print("V15 PHYSICALLY GROUNDED OPEN-WORLD SUMMARY")
    print("=" * 132)
    print(
        f"Overall success: "
        f"{summary.iloc[0]['success_rate']*100:.2f}%"
    )
    print(
        f"LLM episode rate: "
        f"{summary.iloc[0]['llm_episode_rate']*100:.2f}%"
    )
    print(
        f"Mean recovery steps: "
        f"{summary.iloc[0]['mean_steps']:.2f}"
    )

    print()
    print("BY PHYSICAL FAILURE MECHANISM")
    print("-" * 132)
    print(
        by_type.to_string(
            index=False
        )
    )

    if len(steps):
        route_table = (
            steps.groupby(
                ["fault_type", "route"]
            )
            .size()
            .unstack(fill_value=0)
        )

        print()
        print("ROUTING COUNTS")
        print("-" * 132)
        print(route_table.to_string())

    print()
    print("Saved:")
    print(f"  {EPISODES_OUT}")
    print(f"  {STEPS_OUT}")
    print(f"  {SUMMARY_OUT}")
    print(f"  {BY_TYPE_OUT}")


if __name__ == "__main__":
    main()

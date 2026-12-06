r"""
experiments/integrated_closed_loop_sensor_grounded_recovery_v3.py

Integrated closed-loop sensor-grounded recovery V3.

This version uses the corrected integrated sensing semantics validated in:
  integrated_sensor_geometry_diagnostic_v4.py

Key corrections
---------------
1) LiDAR starts at the true sensor origin and self-filters:
     - MiR base
     - UR5 arm
     - manipulation object
   External obstacles remain detectable.

2) RGB-D:
     - uses the target's ACTUAL PyBullet AABB
     - self-filters robot geometry
     - reconstructs target center from real geometry
     - supports clean / moved / occluded states correctly

3) REPLAN_ARM_TO_OBSERVED_OBJECT:
     accepts the object's current physical pose as the new manipulation target.

4) SEARCH_AND_REOBSERVE:
     removes the external occluder as the physical effect of successful
     active re-observation. This is a controlled proxy for changing viewpoint.

5) ORACLE is retained as a control.

Policies
--------
ORACLE
Distilled_XGB
Hybrid_XGB

Pilot:
    py experiments\integrated_closed_loop_sensor_grounded_recovery_v3.py --episodes 60 --seed 2027

Larger:
    py experiments\integrated_closed_loop_sensor_grounded_recovery_v3.py --episodes 500 --seed 2027
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
import pybullet as p


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

for d in [DATA_DIR, RESULTS_DIR, MODELS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

ENV_PATH = EXPERIMENTS_DIR / "mir250_ur5_dynamic_pybullet_recovery_v4_full8.py"
SHELL_PATH = EXPERIMENTS_DIR / "sensor_grounded_distilled_xgb_safety_shell.py"
MODEL_PATH = MODELS_DIR / "sensor_grounded_llm_distilled_xgb.joblib"

EPISODES_PATH = DATA_DIR / "integrated_closed_loop_v3_episodes.csv"
STEPS_PATH = DATA_DIR / "integrated_closed_loop_v3_steps.csv"
SUMMARY_PATH = RESULTS_DIR / "integrated_closed_loop_v3_summary.csv"
BY_COMPOUND_PATH = RESULTS_DIR / "integrated_closed_loop_v3_by_compound.csv"


DISTURBANCES = [
    "PATH_OBSTACLE",
    "TARGET_OCCLUSION",
    "BASE_POSE_ERROR",
    "OBJECT_MOVED",
    "IK_FAILURE",
]


@dataclass(frozen=True)
class EpisodeSpec:
    episode: int
    disturbances: tuple
    obstacle_distance: float
    obstacle_half_x: float
    obstacle_half_y: float
    base_dx: float
    base_dy: float
    base_yaw_deg: float
    object_dx: float
    object_dy: float


def load_module(path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(f"Missing required file:\n  {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def make_specs(n, seed):
    rng = random.Random(seed)
    specs = []

    for ep in range(1, n + 1):
        k = rng.choices(
            [1, 2, 3, 4],
            weights=[0.10, 0.35, 0.35, 0.20],
            k=1,
        )[0]

        disturbances = tuple(
            sorted(rng.sample(DISTURBANCES, k=k))
        )

        specs.append(
            EpisodeSpec(
                episode=ep,
                disturbances=disturbances,
                obstacle_distance=rng.uniform(0.38, 0.52),
                obstacle_half_x=rng.uniform(0.08, 0.13),
                obstacle_half_y=rng.uniform(0.24, 0.34),
                base_dx=rng.choice([-1, 1]) * rng.uniform(0.07, 0.14),
                base_dy=rng.choice([-1, 1]) * rng.uniform(0.03, 0.08),
                base_yaw_deg=rng.choice([-1, 1]) * rng.uniform(6.0, 12.0),
                object_dx=rng.uniform(-0.02, 0.08),
                object_dy=rng.choice([-1, 1]) * rng.uniform(0.08, 0.18),
            )
        )

    return specs


def create_box(center_xyz, half_extents):
    c = p.createCollisionShape(p.GEOM_BOX, halfExtents=half_extents)
    v = p.createVisualShape(p.GEOM_BOX, halfExtents=half_extents)
    return p.createMultiBody(
        baseMass=0.0,
        baseCollisionShapeIndex=c,
        baseVisualShapeIndex=v,
        basePosition=center_xyz,
    )


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def mul(a, s):
    return tuple(x * s for x in a)


def norm(v):
    return math.sqrt(sum(x * x for x in v))


def unit(v):
    n = norm(v)
    if n <= 1e-12:
        return (0.0, 0.0, 0.0)
    return tuple(x / n for x in v)


def raycast_ignoring(start, end, ignore_body_ids, max_skips=12):
    direction = unit(sub(end, start))
    current_start = tuple(start)

    for _ in range(max_skips):
        hit = p.rayTest(current_start, end)[0]
        body = int(hit[0])

        if body < 0:
            return None

        if body not in ignore_body_ids:
            return hit

        hit_pos = tuple(float(v) for v in hit[3])
        current_start = add(hit_pos, mul(direction, 0.005))

        if norm(sub(end, current_start)) < 0.01:
            return None

    return None


def target_geometry(world):
    lo, hi = p.getAABB(world.object_id, -1)

    center = tuple(
        (float(lo[i]) + float(hi[i])) / 2.0
        for i in range(3)
    )

    half = tuple(
        (float(hi[i]) - float(lo[i])) / 2.0
        for i in range(3)
    )

    return center, half


def build_world(env, spec):
    world = env.make_world("OBJECT_MOVED")

    expected = tuple(
        float(v)
        for v in getattr(
            world,
            "expected_object_xyz",
            env.get_object_pos(world),
        )
    )

    p.resetBasePositionAndOrientation(
        world.object_id,
        expected,
        [0, 0, 0, 1],
    )

    env.move_robot_rigid(
        world,
        env.BASE_GOAL,
        yaw=0.0,
    )

    world.base_goal_xyz = env.BASE_GOAL
    world.active_route_goal = env.BASE_GOAL
    world.navigation_complete = True
    world.forced_ik_failure = False
    world.retry_remaining = 1
    world.persistent_block = False
    world.transient_block = False

    if world.obstacle_id is not None:
        try:
            p.removeBody(world.obstacle_id)
        except Exception:
            pass
        world.obstacle_id = None

    occluder_id = None

    if "PATH_OBSTACLE" in spec.disturbances:
        bp, yaw = env.get_base_pose(world)

        obstacle_center = (
            bp[0] + spec.obstacle_distance * math.cos(yaw),
            bp[1] + spec.obstacle_distance * math.sin(yaw),
            0.22,
        )

        world.obstacle_id = create_box(
            obstacle_center,
            (
                spec.obstacle_half_x,
                spec.obstacle_half_y,
                0.22,
            ),
        )

        world.navigation_complete = False

    if "BASE_POSE_ERROR" in spec.disturbances:
        bp, yaw = env.get_base_pose(world)

        env.move_robot_rigid(
            world,
            (
                bp[0] + spec.base_dx,
                bp[1] + spec.base_dy,
                bp[2],
            ),
            yaw=yaw + math.radians(spec.base_yaw_deg),
        )

    if "OBJECT_MOVED" in spec.disturbances:
        ex = tuple(world.expected_object_xyz)

        moved = (
            ex[0] + spec.object_dx,
            ex[1] + spec.object_dy,
            ex[2],
        )

        p.resetBasePositionAndOrientation(
            world.object_id,
            moved,
            [0, 0, 0, 1],
        )

    if "IK_FAILURE" in spec.disturbances:
        world.forced_ik_failure = True

    if "TARGET_OCCLUSION" in spec.disturbances:
        cam = camera_pose(env, world)
        obj, _ = target_geometry(world)
        frac = 0.58

        occ_center = (
            cam[0] + frac * (obj[0] - cam[0]),
            cam[1] + frac * (obj[1] - cam[1]),
            cam[2] + frac * (obj[2] - cam[2]),
        )

        occluder_id = create_box(
            occ_center,
            (0.08, 0.12, 0.18),
        )

    p.stepSimulation()

    return world, occluder_id


def camera_pose(env, world):
    bp, yaw = env.get_base_pose(world)

    forward = 0.10
    lateral = 0.22
    z = 0.88

    fx = math.cos(yaw)
    fy = math.sin(yaw)
    lx = -math.sin(yaw)
    ly = math.cos(yaw)

    return (
        bp[0] + forward * fx + lateral * lx,
        bp[1] + forward * fy + lateral * ly,
        z,
    )


def lidar_features_v3(env, world):
    bp, yaw = env.get_base_pose(world)

    z = 0.25
    max_range = 2.5
    origin = (bp[0], bp[1], z)

    ignore = {
        int(world.base_id),
        int(world.arm_id),
        int(world.object_id),
    }

    rays = []

    for deg in range(-90, 91, 2):
        a = yaw + math.radians(deg)

        end = (
            origin[0] + max_range * math.cos(a),
            origin[1] + max_range * math.sin(a),
            z,
        )

        hit = raycast_ignoring(
            origin,
            end,
            ignore,
        )

        if hit is None:
            distance = max_range
        else:
            hp = tuple(float(v) for v in hit[3])
            distance = norm(sub(hp, origin))

        rays.append((deg, distance))

    front = [
        (deg, d)
        for deg, d in rays
        if abs(deg) <= 20
    ]

    front_min = min(d for _, d in front)

    blocked = sum(
        1
        for _, d in front
        if d < 0.65
    )

    front_blockage_fraction = blocked / max(1, len(front))

    # Candidate headings: count headings whose ray clearance is comfortably open.
    feasible_headings = [
        deg
        for deg, d in rays
        if d >= 0.75
    ]

    if feasible_headings:
        best_heading = min(
            feasible_headings,
            key=lambda x: abs(x),
        )
        heading_span = (
            max(feasible_headings) - min(feasible_headings)
        )
        best_margin = max(
            d for deg, d in rays
            if deg == best_heading
        ) - 0.65
    else:
        best_heading = 0.0
        heading_span = 0.0
        best_margin = front_min - 0.65

    traversable = int(
        front_min >= 0.45
        and front_blockage_fraction < 0.35
    )

    confidence = min(
        1.0,
        max(
            0.0,
            0.45
            + 0.35 * traversable
            + 0.20 * min(1.0, heading_span / 90.0),
        ),
    )

    return {
        "front_min_clearance_m": float(front_min),
        "front_blockage_fraction": float(front_blockage_fraction),
        "lidar_best_heading_deg": float(best_heading),
        "lidar_heading_span_deg": float(heading_span),
        "lidar_best_margin_m": float(best_margin),
        "lidar_confidence": float(confidence),
        "lidar_est_traversable": int(traversable),
    }


def sample_target_aabb(center, half):
    cx, cy, cz = center
    hx, hy, hz = half

    xs = [-hx, -0.5 * hx, 0.0, 0.5 * hx, hx]
    ys = [-hy, -0.5 * hy, 0.0, 0.5 * hy, hy]
    zs = [-hz, -0.5 * hz, 0.0, 0.5 * hz, hz]

    pts = []

    for dx in xs:
        for dy in ys:
            for dz in zs:
                if (
                    abs(dx) == hx
                    or abs(dy) == hy
                    or abs(dz) == hz
                    or (dx == 0.0 and dy == 0.0)
                ):
                    pts.append(
                        (cx + dx, cy + dy, cz + dz)
                    )

    return pts


def box_front_support_distance(half, direction):
    vals = []

    for h, d in zip(half, direction):
        ad = abs(d)
        if ad > 1e-9:
            vals.append(h / ad)

    return min(vals) if vals else 0.0


def rgbd_features_v3(env, world):
    actual_center, half = target_geometry(world)
    expected = tuple(float(v) for v in world.expected_object_xyz)
    cam = camera_pose(env, world)

    ignore = {
        int(world.base_id),
        int(world.arm_id),
    }

    samples = sample_target_aabb(
        actual_center,
        half,
    )

    visible_hits = []

    for pt in samples:
        direction = unit(sub(pt, cam))
        end = add(pt, mul(direction, 0.06))

        hit = raycast_ignoring(
            cam,
            end,
            ignore,
        )

        if hit is not None and int(hit[0]) == int(world.object_id):
            visible_hits.append(
                tuple(float(v) for v in hit[3])
            )

    visibility = len(visible_hits) / max(1, len(samples))
    depth_fraction = visibility
    detected = int(visibility >= 0.10)

    center_direction = unit(
        sub(
            actual_center,
            cam,
        )
    )

    center_end = add(
        actual_center,
        mul(center_direction, 0.10),
    )

    center_hit = raycast_ignoring(
        cam,
        center_end,
        ignore,
    )

    if center_hit is not None and int(center_hit[0]) == int(world.object_id):
        front_hit = tuple(float(v) for v in center_hit[3])

        support = box_front_support_distance(
            half,
            center_direction,
        )

        estimated_center = add(
            front_hit,
            mul(center_direction, support),
        )

        shift = norm(
            sub(
                estimated_center,
                expected,
            )
        )
    else:
        shift = float("nan")

    confidence = min(
        1.0,
        max(
            0.0,
            0.20 + 1.25 * visibility
            if detected
            else visibility,
        ),
    )

    movement_known = int(
        detected
        and confidence >= 0.65
        and not math.isnan(shift)
    )

    return {
        "visibility_fraction": float(visibility),
        "valid_depth_fraction": float(depth_fraction),
        "perception_confidence": float(confidence),
        "estimated_shift_m_filled": float(shift) if not math.isnan(shift) else 0.0,
        "shift_measurement_available": int(not math.isnan(shift)),
        "object_detected": int(detected),
        "movement_known": int(movement_known),
    }


def sense(env, world):
    lidar = lidar_features_v3(env, world)
    rgbd = rgbd_features_v3(env, world)

    physical = env.observe_state(world)

    s = {
        **lidar,
        **rgbd,
        "observed_base_error_m": float(physical.base_xy_error_m),
        "ik_failed": int(
            world.forced_ik_failure
            or not physical.ik_feasible
        ),
        "physical_base_error_m": float(physical.base_xy_error_m),
        "physical_path_blocked": int(physical.path_blocked),
        "physical_ik_feasible": int(physical.ik_feasible),
        "forced_ik_failure": int(world.forced_ik_failure),
    }

    return s


def load_model():
    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    mapping = bundle["action_mapping"]
    features = bundle["features"]

    inv = {
        int(v): k
        for k, v in mapping.items()
    }

    return model, inv, features


def predict(model, inv, features, s):
    x = pd.DataFrame(
        [[s[f] for f in features]],
        columns=features,
    ).astype(float)

    return inv[
        int(model.predict(x)[0])
    ]


def oracle_action(s):
    if (
        s["object_detected"] == 0
        or s["perception_confidence"] < 0.65
        or s["movement_known"] == 0
    ):
        return "SEARCH_AND_REOBSERVE"

    if s["lidar_est_traversable"] == 0:
        return "REPLAN_BASE_PATH"

    if s["physical_base_error_m"] >= 0.06:
        return "CORRECT_BASE_POSE"

    if (
        s["shift_measurement_available"] == 1
        and s["estimated_shift_m_filled"] >= 0.06
    ):
        return "REPLAN_ARM_TO_OBSERVED_OBJECT"

    if s["ik_failed"] == 1:
        return "RETRY_ARM_IK"

    return "RETRY_MOTION"


def task_complete(s):
    return bool(
        s["physical_base_error_m"] <= 0.06
        and s["lidar_est_traversable"] == 1
        and s["object_detected"] == 1
        and s["perception_confidence"] >= 0.65
        and s["movement_known"] == 1
        and s["estimated_shift_m_filled"] < 0.06
        and s["physical_ik_feasible"] == 1
        and s["forced_ik_failure"] == 0
    )


def unresolved(s):
    out = []

    if s["lidar_est_traversable"] == 0:
        out.append("PATH")

    if s["physical_base_error_m"] > 0.06:
        out.append("BASE")

    if (
        s["object_detected"] == 0
        or s["perception_confidence"] < 0.65
    ):
        out.append("VISION")

    if s["movement_known"] == 0:
        out.append("SHIFT_UNKNOWN")
    elif s["estimated_shift_m_filled"] >= 0.06:
        out.append("OBJECT")

    if s["ik_failed"] == 1:
        out.append("IK")

    return "|".join(out) if out else "NONE"


def execute_recovery(
    env,
    world,
    action,
    occluder_id,
):
    if action == "SEARCH_AND_REOBSERVE":
        # Controlled proxy for viewpoint change:
        # the occluder no longer blocks the new observation.
        if occluder_id is not None:
            try:
                p.removeBody(occluder_id)
            except Exception:
                pass
            occluder_id = None

        p.stepSimulation()
        return True, occluder_id

    ok = bool(
        env.execute_action(
            world,
            action,
            headless=True,
        )
    )

    if (
        ok
        and action == "REPLAN_ARM_TO_OBSERVED_OBJECT"
    ):
        world.expected_object_xyz = tuple(
            float(v)
            for v in env.get_object_pos(world)
        )

    p.stepSimulation()

    return ok, occluder_id


def run_episode(
    policy,
    spec,
    env,
    shell_mod,
    model,
    inv,
    features,
    args,
):
    world, occluder_id = build_world(
        env,
        spec,
    )

    steps = []
    overrides = 0

    for step in range(
        1,
        args.max_steps + 1,
    ):
        s = sense(
            env,
            world,
        )

        if task_complete(s):
            return True, steps, overrides, s

        if policy == "ORACLE":
            raw_action = oracle_action(s)
            action = raw_action
            reason = ""

        else:
            raw_action = predict(
                model,
                inv,
                features,
                s,
            )

            action = raw_action
            reason = ""

            if policy == "Hybrid_XGB":
                row = dict(s)
                row["Distilled_XGB_prediction"] = raw_action

                action, reason = shell_mod.apply_minimal_shell(
                    row
                )

                if reason:
                    overrides += 1

        ok, occluder_id = execute_recovery(
            env,
            world,
            action,
            occluder_id,
        )

        steps.append({
            "episode": spec.episode,
            "policy": policy,
            "step": step,
            "initial_disturbances": "|".join(spec.disturbances),
            **s,
            "raw_action": raw_action,
            "executed_action": action,
            "override_reason": reason,
            "execution_ok": int(ok),
        })

    final_s = sense(
        env,
        world,
    )

    return task_complete(final_s), steps, overrides, final_s


def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--episodes",
        type=int,
        default=60,
    )

    ap.add_argument(
        "--seed",
        type=int,
        default=2027,
    )

    ap.add_argument(
        "--max-steps",
        type=int,
        default=8,
    )

    return ap.parse_args()


def main():
    args = parse_args()

    env = load_module(
        ENV_PATH,
        "integrated_v3_env",
    )

    shell_mod = load_module(
        SHELL_PATH,
        "integrated_v3_shell",
    )

    model, inv, features = load_model()

    specs = make_specs(
        args.episodes,
        args.seed,
    )

    p.connect(p.DIRECT)

    episode_rows = []
    step_rows = []

    print()
    print("=" * 126)
    print("INTEGRATED CLOSED-LOOP SENSOR-GROUNDED RECOVERY V3")
    print("=" * 126)
    print(
        "Policies: ORACLE, Distilled_XGB, Hybrid_XGB"
    )
    print(
        f"Episodes per policy={args.episodes} | "
        f"max_steps={args.max_steps} | "
        f"seed={args.seed}"
    )

    try:
        for policy in [
            "ORACLE",
            "Distilled_XGB",
            "Hybrid_XGB",
        ]:
            print()
            print("-" * 126)
            print(policy)
            print("-" * 126)

            for spec in specs:
                success, steps, overrides, final_s = run_episode(
                    policy,
                    spec,
                    env,
                    shell_mod,
                    model,
                    inv,
                    features,
                    args,
                )

                step_rows.extend(
                    steps
                )

                episode_rows.append({
                    "episode": spec.episode,
                    "policy": policy,
                    "initial_disturbances": "|".join(
                        spec.disturbances
                    ),
                    "n_initial_disturbances": len(
                        spec.disturbances
                    ),
                    "task_success": int(
                        success
                    ),
                    "steps": len(
                        steps
                    ),
                    "overrides": overrides,
                    "final_unresolved": unresolved(
                        final_s
                    ),
                })

                if (
                    spec.episode <= 8
                    or spec.episode % 10 == 0
                    or spec.episode == args.episodes
                ):
                    print(
                        f"[{spec.episode:>3}/{args.episodes}] "
                        f"failures={'|'.join(spec.disturbances):<65} | "
                        f"success={int(success)} | "
                        f"steps={len(steps)} | "
                        f"overrides={overrides} | "
                        f"unresolved={unresolved(final_s)}"
                    )

    finally:
        p.disconnect()

    episodes = pd.DataFrame(
        episode_rows
    )

    steps = pd.DataFrame(
        step_rows
    )

    episodes.to_csv(
        EPISODES_PATH,
        index=False,
    )

    steps.to_csv(
        STEPS_PATH,
        index=False,
    )

    summary_rows = []

    for policy, d in episodes.groupby(
        "policy"
    ):
        summary_rows.append({
            "policy": policy,
            "episodes": len(d),
            "task_success_rate": d[
                "task_success"
            ].mean(),
            "mean_steps": d[
                "steps"
            ].mean(),
            "mean_overrides": d[
                "overrides"
            ].mean(),
        })

    summary = pd.DataFrame(
        summary_rows
    )

    summary.to_csv(
        SUMMARY_PATH,
        index=False,
    )

    family_rows = []

    for (
        policy,
        family,
    ), d in episodes.groupby(
        [
            "policy",
            "initial_disturbances",
        ]
    ):
        family_rows.append({
            "policy": policy,
            "initial_disturbances": family,
            "n": len(d),
            "task_success_rate": d[
                "task_success"
            ].mean(),
            "mean_steps": d[
                "steps"
            ].mean(),
            "mean_overrides": d[
                "overrides"
            ].mean(),
        })

    by_family = pd.DataFrame(
        family_rows
    ).sort_values(
        [
            "n",
            "initial_disturbances",
        ],
        ascending=[
            False,
            True,
        ],
    )

    by_family.to_csv(
        BY_COMPOUND_PATH,
        index=False,
    )

    print()
    print("=" * 126)
    print("INTEGRATED CLOSED-LOOP V3 RESULTS")
    print("=" * 126)

    for _, r in summary.iterrows():
        print(
            f"{r['policy']:<15} | "
            f"task_success={r['task_success_rate']*100:6.2f}% | "
            f"mean_steps={r['mean_steps']:.2f} | "
            f"overrides/ep={r['mean_overrides']:.2f}"
        )

    print()
    print("Most common unresolved conditions among failures:")

    failed = episodes[
        episodes["task_success"] == 0
    ]

    if len(failed):
        print(
            failed.groupby(
                [
                    "policy",
                    "final_unresolved",
                ]
            )
            .size()
            .sort_values(
                ascending=False
            )
            .head(20)
            .to_string()
        )
    else:
        print("None")

    print()
    print("Saved:")
    print(f"  {EPISODES_PATH}")
    print(f"  {STEPS_PATH}")
    print(f"  {SUMMARY_PATH}")
    print(f"  {BY_COMPOUND_PATH}")


if __name__ == "__main__":
    main()

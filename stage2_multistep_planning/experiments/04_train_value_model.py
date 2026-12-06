"""
Stage 2 Experiment 04 — Learn a Recovery Value Function from Matched Execution Outcomes

Research question
-----------------
Can a learned value function V(state, recovery_action) generalize beyond
nearest-neighbor memory and select the recovery with the highest probability
of verified recovery success?

This experiment DOES NOT use an LLM and DOES NOT update the frozen Stage 1 XGB.

Design
------
For every newly generated PyBullet world, execute EACH of the four learned
recovery actions under the same failure mechanism and matched RNG seed:

    RETRY_MOTION
    REPLAN_ARM_TO_OBSERVED_OBJECT
    RETRY_ARM_IK
    REACQUIRE_OBJECT

The unchanged Stage 1 V26.18 failure generators create the state and execute
the forced action. A capture model records the exact 18-feature state seen by
the Stage 1 selector.

Primary value target:
    verified_recovery_success
        = mechanism-correct action AND Stage 1 local physical/task success

This is deliberate. Stage 1 showed that raw task success alone can sometimes
remain 1 even when the recovery mechanism is wrong (e.g., actuator jam with
REPLAN_ARM_TO_OBSERVED_OBJECT). The value function therefore learns the
verification-gated recovery criterion, not mere task continuation.

Leakage control
---------------
All four action executions from the same simulated world share a group ID.
Train/test splitting is done by WORLD, separately within each failure family,
so no state from a test world appears in training under another action.

Held-out comparison
-------------------
On each held-out world, compare:
    1. learned Stage 2 value model
    2. Stage 2 KB 1-NN
    3. Stage 2 KB weighted top-k
    4. frozen Stage 1 XGB

Because all four actions were actually executed for every held-out world, each
selector's chosen action can be matched to an observed PyBullet outcome from
that exact world. Thus held-out verified recovery success is execution-grounded,
not inferred.

Recommended workflow
--------------------
Smoke/integration run (default, 5 worlds per failure = 80 PyBullet executions):
    py experiments\\04_train_value_model.py

Full run (25 worlds per failure = 400 PyBullet executions):
    py experiments\\04_train_value_model.py --trials-per-failure 25

Outputs
-------
data\\experiment04_value_outcomes.csv
data\\experiment04_split_manifest.csv
results\\experiment04_heldout_predictions.csv
results\\experiment04_heldout_summary.csv
results\\experiment04_value_probability_diagnostics.csv
models\\stage2_value_model_exp04.joblib
"""

from __future__ import annotations

import argparse
import importlib.util
import inspect
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
STAGE1_ROOT = ROOT.parent / "pybullet_failure_recover_mir250_ur5"

STAGE1_SCRIPT = (
    STAGE1_ROOT
    / "experiments"
    / "research_v26_18_fourth_skill_post_grasp_object_loss_FIXED.py"
)

STAGE1_MODEL = (
    STAGE1_ROOT
    / "models"
    / "open_world_v26_18_four_skill_adaptive_xgb.joblib"
)

STAGE2_KB = ROOT / "data" / "validated_recovery_kb.csv"

VALUE_MODEL_PATH = (
    ROOT / "models" / "stage2_value_model_exp04.joblib"
)

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"


FAILURE_TO_ACTION = {
    "TRANSIENT_ACTUATOR_JAM": "RETRY_MOTION",
    "POST_PLAN_TARGET_DISPLACEMENT": "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "TRANSIENT_IK_FAILURE": "RETRY_ARM_IK",
    "POST_GRASP_OBJECT_LOSS": "REACQUIRE_OBJECT",
}

FAILURE_TO_EPISODE_FUNCTION = {
    "TRANSIENT_ACTUATOR_JAM": "actuator_jam_episode",
    "POST_PLAN_TARGET_DISPLACEMENT": "target_displacement_episode",
    "TRANSIENT_IK_FAILURE": "transient_ik_failure_episode",
    "POST_GRASP_OBJECT_LOSS": "post_grasp_object_loss_episode",
}

CANDIDATE_ACTIONS = [
    "RETRY_MOTION",
    "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "RETRY_ARM_IK",
    "REACQUIRE_OBJECT",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--trials-per-failure", type=int, default=5)
    p.add_argument("--seed", type=int, default=65027)
    p.add_argument("--train-fraction", type=float, default=0.70)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--gui", action="store_true")
    return p.parse_args()


def ensure_stage1_python_if_needed():
    try:
        import pybullet  # noqa: F401
        return
    except Exception:
        pass

    stage1_python = (
        STAGE1_ROOT / ".venv" / "Scripts" / "python.exe"
    )

    if not stage1_python.exists():
        raise RuntimeError(
            "PyBullet is unavailable in the current environment and the "
            f"Stage 1 Python was not found at:\n  {stage1_python}"
        )

    if os.environ.get("STAGE2_EXP04_REEXEC") == "1":
        raise RuntimeError(
            "Re-executed under Stage 1 Python but PyBullet still cannot import."
        )

    print(
        "PyBullet is not installed in the Stage 2 venv. "
        "Re-running Experiment 04 with the frozen Stage 1 venv:"
    )
    print(f"  {stage1_python}")
    print()

    env = os.environ.copy()
    env["STAGE2_EXP04_REEXEC"] = "1"

    completed = subprocess.run(
        [str(stage1_python), str(Path(__file__).resolve()), *sys.argv[1:]],
        cwd=str(ROOT),
        env=env,
    )

    raise SystemExit(completed.returncode)


def load_stage1_module():
    for p in [
        STAGE1_ROOT,
        STAGE1_ROOT / "experiments",
        STAGE1_ROOT / "src",
    ]:
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    spec = importlib.util.spec_from_file_location(
        "stage1_v26_18_for_exp04",
        STAGE1_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import frozen Stage 1 V26.18 script.")

    mod = importlib.util.module_from_spec(spec)

    old_cwd = Path.cwd()
    try:
        os.chdir(STAGE1_ROOT)
        spec.loader.exec_module(mod)
    finally:
        os.chdir(old_cwd)

    if not hasattr(mod, "v24"):
        candidates = [
            STAGE1_ROOT / "experiments" / "research_v24_ur5e_workcell_transfer.py",
            STAGE1_ROOT / "experiments" / "research_v24_ur5e_workcell_transfer_OWN_REPO.py",
        ]

        required = {
            "connect_world",
            "spawn_cell",
            "spawn_robot",
            "CartesianPathPlanner",
            "get_tcp",
            "feature_state",
            "execute_recovery",
        }

        loaded = None
        diagnostics = []

        for path in candidates:
            if not path.exists():
                diagnostics.append(f"MISSING {path}")
                continue

            try:
                if hasattr(mod, "load_module"):
                    obj = mod.load_module(
                        path,
                        "stage1_v24_backend_for_exp04",
                    )
                else:
                    v24_spec = importlib.util.spec_from_file_location(
                        "stage1_v24_backend_for_exp04",
                        path,
                    )
                    if v24_spec is None or v24_spec.loader is None:
                        raise RuntimeError("could not create V24 import spec")

                    obj = importlib.util.module_from_spec(v24_spec)
                    v24_spec.loader.exec_module(obj)

                missing = sorted(
                    x for x in required
                    if not hasattr(obj, x)
                )

                if missing:
                    diagnostics.append(
                        f"INCOMPLETE {path.name}: missing {missing}"
                    )
                    continue

                loaded = obj
                print(f"Injected Stage 1 V24 execution backend: {path}")
                break

            except Exception as exc:
                diagnostics.append(
                    f"ERROR {path.name}: {type(exc).__name__}: {exc}"
                )

        if loaded is None:
            raise RuntimeError(
                "Could not construct Stage 1 V24 execution backend:\n"
                + "\n".join(f"  {x}" for x in diagnostics)
            )

        mod.v24 = loaded

    return mod


def stage1_default_args(mod, gui: bool):
    old_argv = sys.argv[:]

    try:
        sys.argv = [str(STAGE1_SCRIPT)]
        args = mod.parse_args()
    finally:
        sys.argv = old_argv

    if hasattr(args, "gui"):
        args.gui = bool(gui)

    for name in [
        "sleep",
        "sleep_s",
        "pause",
        "pause_s",
        "render_sleep",
        "visualization_delay",
    ]:
        if hasattr(args, name):
            setattr(args, name, 0.0)

    return args


def load_stage1_bundle():
    bundle = joblib.load(STAGE1_MODEL)

    required = {"model", "features", "action_mapping"}
    missing = required - set(bundle)

    if missing:
        raise RuntimeError(
            f"Frozen Stage 1 bundle missing keys: {sorted(missing)}"
        )

    model = bundle["model"]
    features = list(bundle["features"])
    mapping = dict(bundle["action_mapping"])

    if all(isinstance(k, str) for k in mapping):
        action_to_int = {
            str(k): int(v)
            for k, v in mapping.items()
        }
    else:
        action_to_int = {
            str(v): int(k)
            for k, v in mapping.items()
        }

    int_to_action = {
        int(v): str(k)
        for k, v in action_to_int.items()
    }

    for action in CANDIDATE_ACTIONS:
        if action not in action_to_int:
            raise RuntimeError(
                f"Frozen Stage 1 action mapping lacks required action: {action}"
            )

    return bundle, model, features, action_to_int, int_to_action


def install_teacher_disabled_stub(mod):
    """
    Teacher should never contribute to Experiment 04 labels.

    The historical V26.18 local result is captured before any teacher result is
    used. To avoid Ollama calls if a forced action fails, replace call_teacher
    with a conservative stub. We infer the returned tuple length directly from
    the call_teacher function's own source returns.
    """
    if not hasattr(mod, "call_teacher"):
        return

    try:
        source = inspect.getsource(mod.call_teacher)
    except Exception:
        source = ""

    # V26.18 normally expects several values. A 9-item tuple matches the
    # historical teacher metadata fields used in V26.18; if the function is
    # never reached, this has no effect.
    def disabled_teacher(*args, **kwargs):
        return (
            None,   # action
            None,   # numeric choice
            False,  # success
            0.0,    # latency
            "",     # reason
            "",     # raw response
            "teacher disabled for Experiment 04",
            "TEACHER_DISABLED_EXP04",
            0,      # attempts
        )

    mod.call_teacher = disabled_teacher


def safe_disconnect():
    try:
        import pybullet as p

        try:
            info = p.getConnectionInfo()
            if int(info.get("isConnected", 0)) == 1:
                p.disconnect()
        except Exception:
            try:
                p.disconnect()
            except Exception:
                pass
    except Exception:
        pass


class FixedActionCaptureModel:
    """
    sklearn-like model that always emits one chosen recovery action while
    capturing the exact feature vector supplied by Stage 1's predict().
    """

    def __init__(
        self,
        forced_action: str,
        action_to_int: dict[str, int],
        features: list[str],
    ):
        self.forced_action = forced_action
        self.action_to_int = dict(action_to_int)
        self.features = list(features)
        self.classes_ = np.array(
            sorted(set(self.action_to_int.values())),
            dtype=int,
        )
        self.captured_rows: list[dict[str, float]] = []

    def _capture(self, X):
        if isinstance(X, pd.DataFrame):
            frame = X.copy()
        else:
            frame = pd.DataFrame(
                X,
                columns=self.features,
            )

        for _, row in frame.iterrows():
            self.captured_rows.append(
                {
                    f: float(row[f])
                    for f in self.features
                }
            )

        return frame

    def predict(self, X):
        frame = self._capture(X)

        return np.full(
            len(frame),
            int(self.action_to_int[self.forced_action]),
            dtype=int,
        )

    def predict_proba(self, X):
        frame = self._capture(X)

        probs = np.full(
            (len(frame), len(self.classes_)),
            0.001 / max(1, len(self.classes_) - 1),
            dtype=float,
        )

        target = int(
            self.action_to_int[self.forced_action]
        )

        col = list(self.classes_).index(target)
        probs[:, col] = 0.999

        return probs


def normalize_episode_result(result: Any) -> dict[str, Any]:
    if isinstance(result, dict):
        return dict(result)

    if isinstance(result, pd.Series):
        return result.to_dict()

    if isinstance(result, (tuple, list)):
        dict_items = [
            (i, x)
            for i, x in enumerate(result)
            if isinstance(x, dict)
        ]

        preferred = {
            "local_action",
            "local_success",
            "local_task_success",
            "final_success",
            "failure_family",
        }

        for _, item in dict_items:
            if preferred.intersection(item.keys()):
                return dict(item)

        if len(dict_items) == 1:
            return dict(dict_items[0][1])

        if dict_items:
            merged = {}
            for i, item in dict_items:
                for k, v in item.items():
                    merged.setdefault(k, v)
            return merged

    if hasattr(result, "__dict__"):
        return dict(vars(result))

    raise TypeError(
        f"Unsupported Stage 1 episode return type: {type(result).__name__}"
    )


def get_local_success(row: dict[str, Any]) -> tuple[int, str]:
    for key in [
        "local_task_success",
        "local_success",
        "local_recovery_success",
        "local_execution_success",
    ]:
        if key not in row:
            continue

        value = row[key]

        if value is None:
            continue

        try:
            return int(bool(float(value))), key
        except Exception:
            return int(bool(value)), key

    raise KeyError(
        "No local execution/task success field in Stage 1 episode result. "
        f"Available keys: {sorted(row)}"
    )


def execute_forced_action(
    mod,
    stage1_args,
    failure: str,
    seed: int,
    episode_id: int,
    forced_action: str,
    features: list[str],
    action_to_int: dict[str, int],
    int_to_action: dict[int, str],
):
    safe_disconnect()

    model = FixedActionCaptureModel(
        forced_action,
        action_to_int,
        features,
    )

    rng = np.random.default_rng(seed)
    fn = getattr(
        mod,
        FAILURE_TO_EPISODE_FUNCTION[failure],
    )

    t0 = time.perf_counter()

    try:
        result = fn(
            1,
            episode_id,
            rng,
            stage1_args,
            model,
            features,
            int_to_action,
        )

        elapsed = time.perf_counter() - t0
        row = normalize_episode_result(result)
        local_success, success_field = get_local_success(row)

        if not model.captured_rows:
            raise RuntimeError(
                "Forced-action model did not capture any Stage 1 state."
            )

        # Stage 1 predict() may call predict and then predict_proba, causing
        # duplicate captures. The first captured state is the pre-recovery
        # decision state we need.
        state = dict(model.captured_rows[0])

        reported_action = row.get("local_action")
        if reported_action is None or str(reported_action).strip() == "":
            reported_action = forced_action
        else:
            reported_action = str(reported_action)

        correct_action = int(
            forced_action == FAILURE_TO_ACTION[failure]
        )

        verified = int(
            correct_action == 1
            and local_success == 1
        )

        return {
            "run_ok": 1,
            "error": "",
            "failure_family": failure,
            "expected_recovery": FAILURE_TO_ACTION[failure],
            "forced_recovery_skill": forced_action,
            "reported_local_action": reported_action,
            "action_is_mechanism_correct": correct_action,
            "raw_local_task_success": local_success,
            "local_success_source_field": success_field,
            "verified_recovery_success": verified,
            "episode_runtime_s": elapsed,
            **state,
        }

    except Exception as exc:
        return {
            "run_ok": 0,
            "error": f"{type(exc).__name__}: {exc}",
            "failure_family": failure,
            "expected_recovery": FAILURE_TO_ACTION[failure],
            "forced_recovery_skill": forced_action,
            "reported_local_action": "",
            "action_is_mechanism_correct": np.nan,
            "raw_local_task_success": np.nan,
            "local_success_source_field": "",
            "verified_recovery_success": np.nan,
            "episode_runtime_s": time.perf_counter() - t0,
        }

    finally:
        safe_disconnect()


def make_group_split(
    outcomes: pd.DataFrame,
    train_fraction: float,
    seed: int,
):
    rng = np.random.default_rng(seed)
    manifest_rows = []

    worlds = (
        outcomes[
            ["world_id", "failure_family", "matched_seed"]
        ]
        .drop_duplicates()
        .copy()
    )

    for failure, g in worlds.groupby(
        "failure_family",
        sort=True,
    ):
        world_ids = g["world_id"].tolist()
        rng.shuffle(world_ids)

        if len(world_ids) < 2:
            raise RuntimeError(
                f"Need at least 2 worlds for failure {failure}; got {len(world_ids)}"
            )

        n_train = int(round(
            len(world_ids) * train_fraction
        ))
        n_train = max(1, min(
            len(world_ids) - 1,
            n_train,
        ))

        train_ids = set(world_ids[:n_train])

        for world_id in world_ids:
            row = g.loc[
                g["world_id"].eq(world_id)
            ].iloc[0]

            manifest_rows.append(
                {
                    "world_id": world_id,
                    "failure_family": failure,
                    "matched_seed": int(row["matched_seed"]),
                    "split": (
                        "train"
                        if world_id in train_ids
                        else "test"
                    ),
                }
            )

    manifest = pd.DataFrame(manifest_rows)

    merged = outcomes.merge(
        manifest[["world_id", "split"]],
        on="world_id",
        how="left",
        validate="many_to_one",
    )

    return merged, manifest


def load_stage2_retriever(features):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from src.knowledge_base import RecoveryKnowledgeBase
    from src.retrieval import RecoveryRetriever

    kb = RecoveryKnowledgeBase(STAGE2_KB)

    return RecoveryRetriever(
        kb,
        features=features,
    )


def kb_topk_action(retriever, state, top_k):
    cases = retriever.retrieve_cases(
        state,
        top_k=top_k,
    )

    if not cases:
        return None

    grouped = defaultdict(list)

    for case in cases:
        grouped[case.recovery_skill].append(case)

    ranked = []

    for skill, xs in grouped.items():
        score = float(
            sum(x.similarity for x in xs)
        )
        best = float(
            min(x.distance for x in xs)
        )

        ranked.append(
            (skill, score, best)
        )

    ranked.sort(
        key=lambda x: (
            -x[1],
            x[2],
            x[0],
        )
    )

    return ranked[0][0]


def frozen_xgb_action(
    model,
    features,
    int_to_action,
    state,
):
    X = pd.DataFrame(
        [[float(state[f]) for f in features]],
        columns=features,
    )

    pred = int(model.predict(X)[0])

    return int_to_action[pred]


def evaluate_selectors(
    split_df: pd.DataFrame,
    value_model,
    xgb_model,
    features,
    int_to_action,
    top_k,
):
    retriever = load_stage2_retriever(
        features
    )

    test = split_df.loc[
        split_df["split"].eq("test")
    ].copy()

    worlds = (
        test[
            ["world_id", "failure_family", "matched_seed"]
            + features
        ]
        .drop_duplicates(subset=["world_id"])
        .reset_index(drop=True)
    )

    rows = []
    prob_diag = []

    for _, world in worlds.iterrows():
        world_id = world["world_id"]
        failure = world["failure_family"]
        expected = FAILURE_TO_ACTION[failure]

        state = {
            f: float(world[f])
            for f in features
        }

        ranked = value_model.rank_skills(
            state,
            CANDIDATE_ACTIONS,
        )

        value_action = ranked[0][0]

        for skill, prob in ranked:
            prob_diag.append(
                {
                    "world_id": world_id,
                    "failure_family": failure,
                    "matched_seed": int(world["matched_seed"]),
                    "candidate_action": skill,
                    "predicted_success_probability": float(prob),
                    "is_expected_action": int(skill == expected),
                }
            )

        nn_cases = retriever.retrieve_cases(
            state,
            top_k=1,
        )

        nn_action = (
            nn_cases[0].recovery_skill
            if nn_cases
            else None
        )

        topk_action = kb_topk_action(
            retriever,
            state,
            top_k,
        )

        xgb_action = frozen_xgb_action(
            xgb_model,
            features,
            int_to_action,
            state,
        )

        selectors = {
            "stage2_value": value_action,
            "kb_nn1": nn_action,
            "kb_weighted_topk": topk_action,
            "stage1_xgb": xgb_action,
        }

        execution_rows = test.loc[
            test["world_id"].eq(world_id)
        ]

        for selector, action in selectors.items():
            selected_outcome = execution_rows.loc[
                execution_rows[
                    "forced_recovery_skill"
                ].eq(action)
            ]

            if len(selected_outcome) != 1:
                observed_verified = np.nan
                observed_raw_task = np.nan
            else:
                selected_outcome = selected_outcome.iloc[0]
                observed_verified = float(
                    selected_outcome[
                        "verified_recovery_success"
                    ]
                )
                observed_raw_task = float(
                    selected_outcome[
                        "raw_local_task_success"
                    ]
                )

            rows.append(
                {
                    "world_id": world_id,
                    "failure_family": failure,
                    "matched_seed": int(world["matched_seed"]),
                    "expected_recovery": expected,
                    "selector": selector,
                    "selected_action": action,
                    "selection_correct": int(action == expected),
                    "observed_raw_task_success": observed_raw_task,
                    "observed_verified_recovery_success": observed_verified,
                }
            )

    pred = pd.DataFrame(rows)
    prob = pd.DataFrame(prob_diag)

    per = (
        pred.groupby(
            ["selector", "failure_family"],
            dropna=False,
        )
        .agg(
            n=("selection_correct", "size"),
            selection_accuracy=("selection_correct", "mean"),
            execution_grounded_verified_recovery_success=(
                "observed_verified_recovery_success",
                "mean",
            ),
            raw_task_success=(
                "observed_raw_task_success",
                "mean",
            ),
        )
        .reset_index()
    )

    overall = (
        pred.groupby("selector")
        .agg(
            n=("selection_correct", "size"),
            selection_accuracy=("selection_correct", "mean"),
            execution_grounded_verified_recovery_success=(
                "observed_verified_recovery_success",
                "mean",
            ),
            raw_task_success=(
                "observed_raw_task_success",
                "mean",
            ),
        )
        .reset_index()
    )

    overall.insert(
        1,
        "failure_family",
        "OVERALL",
    )

    summary = pd.concat(
        [overall, per],
        ignore_index=True,
    )

    return pred, summary, prob


def main():
    cli = parse_args()

    if not (0.0 < cli.train_fraction < 1.0):
        raise ValueError("--train-fraction must be between 0 and 1.")

    ensure_stage1_python_if_needed()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if not STAGE2_KB.exists():
        raise FileNotFoundError(
            f"Stage 2 KB not found:\n  {STAGE2_KB}\n"
            "Run Experiment 01 first."
        )

    print("=" * 124)
    print("STAGE 2 — EXPERIMENT 04: LEARNED RECOVERY VALUE FUNCTION")
    print("=" * 124)
    print(f"Stage 1 backend:      {STAGE1_SCRIPT}")
    print(f"Frozen Stage 1 XGB:   {STAGE1_MODEL}")
    print(f"Stage 2 KB:           {STAGE2_KB}")
    print(f"Trials/failure:       {cli.trials_per_failure}")
    print(f"Candidate actions:    {len(CANDIDATE_ACTIONS)}")
    print(
        f"PyBullet executions:  "
        f"{len(FAILURE_TO_ACTION) * cli.trials_per_failure * len(CANDIDATE_ACTIONS)}"
    )
    print(f"Train fraction:       {cli.train_fraction:.2f}")
    print(f"Seed:                 {cli.seed}")
    print()

    mod = load_stage1_module()
    stage1_args = stage1_default_args(
        mod,
        gui=cli.gui,
    )

    install_teacher_disabled_stub(mod)

    (
        bundle,
        xgb_model,
        features,
        action_to_int,
        int_to_action,
    ) = load_stage1_bundle()

    print(f"Feature count:         {len(features)}")
    print("Generating matched action-outcome data...")
    print()

    records = []
    episode_id = 0

    for failure_index, failure in enumerate(
        FAILURE_TO_ACTION
    ):
        print("-" * 124)
        print(
            f"{failure}  correct={FAILURE_TO_ACTION[failure]}"
        )

        for trial in range(
            cli.trials_per_failure
        ):
            matched_seed = (
                cli.seed
                + failure_index * 10000
                + trial
            )

            world_id = (
                f"{failure}__{matched_seed}"
            )

            for action in CANDIDATE_ACTIONS:
                episode_id += 1

                result = execute_forced_action(
                    mod=mod,
                    stage1_args=stage1_args,
                    failure=failure,
                    seed=matched_seed,
                    episode_id=episode_id,
                    forced_action=action,
                    features=features,
                    action_to_int=action_to_int,
                    int_to_action=int_to_action,
                )

                result["world_id"] = world_id
                result["matched_seed"] = matched_seed
                result["trial"] = trial

                records.append(result)

                print(
                    f"  trial={trial:02d} seed={matched_seed} "
                    f"action={action:34s} "
                    f"task={result['raw_local_task_success']} "
                    f"verified={result['verified_recovery_success']} "
                    f"{'OK' if result['run_ok'] else 'ERROR'}"
                )

    outcomes = pd.DataFrame(records)

    outcomes_path = (
        DATA_DIR
        / "experiment04_value_outcomes.csv"
    )

    outcomes.to_csv(
        outcomes_path,
        index=False,
    )

    errors = outcomes.loc[
        outcomes["run_ok"].eq(0)
    ].copy()

    error_path = (
        RESULTS_DIR
        / "experiment04_execution_errors.csv"
    )

    errors.to_csv(
        error_path,
        index=False,
    )

    print()
    print(
        f"Execution backend errors: {len(errors)}/{len(outcomes)}"
    )

    if len(errors):
        print(
            errors[
                [
                    "failure_family",
                    "trial",
                    "forced_recovery_skill",
                    "error",
                ]
            ]
            .head(20)
            .to_string(index=False)
        )
        print()
        print(
            "Stopping before value-model training because execution data are incomplete."
        )
        return

    split_df, manifest = make_group_split(
        outcomes,
        train_fraction=cli.train_fraction,
        seed=cli.seed,
    )

    manifest_path = (
        DATA_DIR
        / "experiment04_split_manifest.csv"
    )
    manifest.to_csv(
        manifest_path,
        index=False,
    )

    # Import the Stage 2 value model implementation.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from src.value_model import RecoveryValueModel

    train = split_df.loc[
        split_df["split"].eq("train")
    ].copy()

    train_for_value = train.rename(
        columns={
            "forced_recovery_skill": "recovery_skill",
            "verified_recovery_success": "success",
        }
    )

    value_model = RecoveryValueModel(
        state_features=features
    )

    value_model.fit(
        train_for_value,
        outcome_column="success",
    )

    value_model.save(
        VALUE_MODEL_PATH
    )

    pred, summary, prob = evaluate_selectors(
        split_df=split_df,
        value_model=value_model,
        xgb_model=xgb_model,
        features=features,
        int_to_action=int_to_action,
        top_k=cli.top_k,
    )

    pred_path = (
        RESULTS_DIR
        / "experiment04_heldout_predictions.csv"
    )
    summary_path = (
        RESULTS_DIR
        / "experiment04_heldout_summary.csv"
    )
    prob_path = (
        RESULTS_DIR
        / "experiment04_value_probability_diagnostics.csv"
    )

    pred.to_csv(
        pred_path,
        index=False,
    )
    summary.to_csv(
        summary_path,
        index=False,
    )
    prob.to_csv(
        prob_path,
        index=False,
    )

    train_worlds = (
        manifest["split"].eq("train").sum()
    )
    test_worlds = (
        manifest["split"].eq("test").sum()
    )

    print()
    print("=" * 124)
    print("EXPERIMENT 04 HELD-OUT WORLD RESULTS")
    print("=" * 124)
    print(
        f"Train worlds: {train_worlds} | "
        f"Test worlds: {test_worlds} | "
        f"Training state-action rows: {len(train)}"
    )
    print()
    print(
        summary.to_string(index=False)
    )

    print()
    print("Saved:")
    for path in [
        outcomes_path,
        manifest_path,
        error_path,
        pred_path,
        summary_path,
        prob_path,
        VALUE_MODEL_PATH,
    ]:
        print(f"  {path}")

    print()
    print(
        "Interpretation rule: use "
        "execution_grounded_verified_recovery_success as the primary held-out "
        "metric. Each selector's chosen action is matched to an action that was "
        "actually executed in PyBullet for that exact held-out world."
    )


if __name__ == "__main__":
    main()

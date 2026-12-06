"""
Stage 2 Experiment 03 — LIVE Matched New PyBullet Execution Baseline

This script reuses the frozen Stage 1 V26.18 failure generators and recovery
executors directly. It does NOT train a Stage 2 value model.

Matched comparison:
    1. frozen Stage 1 XGB
    2. Stage 2 KB 1-NN
    3. Stage 2 KB weighted top-k

Failures:
    TRANSIENT_ACTUATOR_JAM
    POST_PLAN_TARGET_DISPLACEMENT
    TRANSIENT_IK_FAILURE
    POST_GRASP_OBJECT_LOSS

Key design:
For each failure/trial, every selector receives a fresh episode initialized
from the SAME RNG seed. The Stage 1 episode function performs the actual
PyBullet fault injection and recovery execution. We report the Stage 1
episode's LOCAL execution-success field, not any later teacher/forced-correct
success.

To keep this benchmark teacher-free, call_teacher is replaced with a
deterministic no-network stub AFTER the local recovery attempt. This prevents
Ollama calls from contaminating latency or runtime. The primary outcome is VERIFIED JOINT RECOVERY SUCCESS = correct recovery action AND
local_task_success/local_success produced before teacher fallback. Raw task success is
retained only as a secondary diagnostic.

Default is a 5-trial-per-failure integration run. After it succeeds, run the
paper-quality version with --trials-per-failure 25.

Commands:
    py experiments\\03_matched_new_execution_baseline.py
    py experiments\\03_matched_new_execution_baseline.py --trials-per-failure 25
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import inspect
import json
import os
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
RESULTS = ROOT / "results"

FEATURES = [
    "front_min_clearance_m",
    "front_blockage_fraction",
    "lidar_best_heading_deg",
    "lidar_heading_span_deg",
    "lidar_best_margin_m",
    "lidar_confidence",
    "visibility_fraction",
    "valid_depth_fraction",
    "perception_confidence",
    "estimated_shift_m_filled",
    "shift_measurement_available",
    "observed_base_error_m",
    "ik_failed",
    "no_progress_count",
    "same_action_count",
    "last_action_changed_state",
    "state_change_magnitude",
    "repeated_no_progress_flag",
]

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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--trials-per-failure", type=int, default=5)
    p.add_argument("--seed", type=int, default=64027)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--gui", action="store_true")
    return p.parse_args()


def ensure_stage1_python_if_needed():
    """
    Stage 2's clean venv may not contain PyBullet. If so, automatically rerun
    this script with the frozen Stage 1 venv, which is the safest environment
    for the Stage 1 simulation backend.
    """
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

    if os.environ.get("STAGE2_EXP03_REEXEC") == "1":
        raise RuntimeError(
            "Re-executed under Stage 1 Python but PyBullet still cannot import."
        )

    print(
        "PyBullet is not installed in the Stage 2 venv. "
        "Re-running Experiment 03 with the frozen Stage 1 venv:"
    )
    print(f"  {stage1_python}")
    print()

    env = os.environ.copy()
    env["STAGE2_EXP03_REEXEC"] = "1"

    import subprocess

    completed = subprocess.run(
        [str(stage1_python), str(Path(__file__).resolve()), *sys.argv[1:]],
        cwd=str(ROOT),
        env=env,
    )
    raise SystemExit(completed.returncode)


def load_stage1_module():
    if not STAGE1_SCRIPT.exists():
        raise FileNotFoundError(
            f"Frozen V26.18 script not found:\n  {STAGE1_SCRIPT}"
        )

    for p in [
        STAGE1_ROOT,
        STAGE1_ROOT / "experiments",
        STAGE1_ROOT / "src",
    ]:
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    spec = importlib.util.spec_from_file_location(
        "stage1_v26_18_frozen",
        STAGE1_SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError("Could not create import spec for V26.18.")

    module = importlib.util.module_from_spec(spec)

    old_cwd = Path.cwd()
    try:
        os.chdir(STAGE1_ROOT)
        spec.loader.exec_module(module)
    finally:
        os.chdir(old_cwd)

    # V26.18 historically loads its V24 execution backend inside main().
    # Because Experiment 03 imports V26.18 as a module instead of running main(),
    # that global may never be created. Inject the same backend explicitly.
    if not hasattr(module, "v24"):
        candidate_paths = [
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

        loaded_v24 = None
        diagnostics = []

        for candidate in candidate_paths:
            if not candidate.exists():
                diagnostics.append(f"MISSING {candidate}")
                continue

            try:
                # Prefer V26.18's own loader because it preserves its historical
                # import behavior.
                if hasattr(module, "load_module"):
                    obj = module.load_module(
                        candidate,
                        "stage1_v24_backend_for_exp03",
                    )
                else:
                    v24_spec = importlib.util.spec_from_file_location(
                        "stage1_v24_backend_for_exp03",
                        candidate,
                    )
                    if v24_spec is None or v24_spec.loader is None:
                        raise RuntimeError("could not create import spec")
                    obj = importlib.util.module_from_spec(v24_spec)
                    v24_spec.loader.exec_module(obj)

                missing = sorted(
                    name for name in required
                    if not hasattr(obj, name)
                )

                if missing:
                    diagnostics.append(
                        f"INCOMPLETE {candidate.name}: missing {missing}"
                    )
                    continue

                loaded_v24 = obj
                print(f"Injected Stage 1 V24 execution backend: {candidate}")
                break

            except Exception as exc:
                diagnostics.append(
                    f"ERROR {candidate.name}: {type(exc).__name__}: {exc}"
                )

        if loaded_v24 is None:
            raise RuntimeError(
                "V26.18 was imported without its global 'v24' backend, and "
                "Experiment 03 could not load a compatible V24 backend.\n"
                + "\n".join(f"  {x}" for x in diagnostics)
            )

        module.v24 = loaded_v24

    return module

def stage1_default_args(mod, gui: bool):
    """
    Obtain V26.18's own defaults without exposing this Stage 2 script's CLI
    arguments to its argparse parser.
    """
    old_argv = sys.argv[:]
    try:
        sys.argv = [str(STAGE1_SCRIPT)]
        args = mod.parse_args()
    finally:
        sys.argv = old_argv

    if hasattr(args, "gui"):
        args.gui = bool(gui)

    # We do not want deliberate sleep/visualization delays in a benchmark.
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
            f"Frozen Stage 1 bundle missing expected keys: {sorted(missing)}"
        )

    model = bundle["model"]
    features = list(bundle["features"])
    action_mapping = dict(bundle["action_mapping"])

    # Stage 1 bundle mapping may be action->int or int->action.
    if all(str(k) in set(FAILURE_TO_ACTION.values()) or isinstance(k, str)
           for k in action_mapping.keys()):
        action_to_int = {
            str(k): int(v)
            for k, v in action_mapping.items()
        }
    else:
        action_to_int = {
            str(v): int(k)
            for k, v in action_mapping.items()
        }

    int_to_action = {
        int(v): str(k)
        for k, v in action_to_int.items()
    }

    return bundle, model, features, action_to_int, int_to_action


class KBSelectorModel:
    """
    sklearn-like adapter so the unchanged Stage 1 episode code can call
    model.predict(X) and model.predict_proba(X).

    The model is NOT trained. It performs retrieval from the explicit Stage 2 KB.
    """

    def __init__(
        self,
        kb_path: Path,
        features: list[str],
        action_to_int: dict[str, int],
        mode: str,
        top_k: int,
    ):
        if mode not in {"nn1", "weighted_topk"}:
            raise ValueError(mode)

        self.mode = mode
        self.features = list(features)
        self.action_to_int = dict(action_to_int)
        self.top_k = int(top_k)

        # Import Stage 2 retrieval under whichever Python (Stage 1 or Stage 2)
        # is executing this script.
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))

        from src.knowledge_base import RecoveryKnowledgeBase
        from src.retrieval import RecoveryRetriever

        self.kb = RecoveryKnowledgeBase(kb_path)
        self.retriever = RecoveryRetriever(
            self.kb,
            features=self.features,
        )

        self.classes_ = np.array(
            sorted(set(self.action_to_int.values())),
            dtype=int,
        )

        self._last_actions = []
        self._last_confidences = []

    def _choose(self, state: dict[str, float]) -> tuple[str, float]:
        if self.mode == "nn1":
            cases = self.retriever.retrieve_cases(
                state,
                top_k=1,
            )
            if not cases:
                raise RuntimeError("KB 1-NN found no recovery case.")

            return (
                cases[0].recovery_skill,
                float(cases[0].similarity),
            )

        cases = self.retriever.retrieve_cases(
            state,
            top_k=self.top_k,
        )

        if not cases:
            raise RuntimeError("KB weighted top-k found no recovery case.")

        grouped = defaultdict(list)

        for case in cases:
            grouped[case.recovery_skill].append(case)

        ranked = []

        for skill, xs in grouped.items():
            score = float(
                sum(x.similarity for x in xs)
            )
            best_distance = float(
                min(x.distance for x in xs)
            )
            ranked.append(
                (
                    skill,
                    score,
                    best_distance,
                )
            )

        ranked.sort(
            key=lambda z: (
                -z[1],
                z[2],
                z[0],
            )
        )

        raw_score = ranked[0][1]
        # Convert unbounded sum to a bounded confidence used only to prevent
        # confidence-triggered teacher escalation. Task success still comes
        # from physical execution.
        confidence = raw_score / (
            raw_score + 1.0
        )

        return ranked[0][0], float(confidence)

    def predict(self, X):
        if isinstance(X, pd.DataFrame):
            rows = X
        else:
            rows = pd.DataFrame(
                X,
                columns=self.features,
            )

        actions = []
        confs = []
        ints = []

        for _, row in rows.iterrows():
            state = {
                f: float(row[f])
                for f in self.features
            }

            action, conf = self._choose(state)

            if action not in self.action_to_int:
                raise RuntimeError(
                    f"KB selected action absent from Stage 1 mapping: {action}"
                )

            actions.append(action)
            confs.append(conf)
            ints.append(
                int(self.action_to_int[action])
            )

        self._last_actions = actions
        self._last_confidences = confs

        return np.asarray(ints, dtype=int)

    def predict_proba(self, X):
        # Stage 1's predict() uses this only for confidence reporting/gating.
        # Give the selected retrieval action high confidence so that Experiment
        # 03 measures execution of the selected action rather than routing.
        preds = self.predict(X)

        probs = np.zeros(
            (len(preds), len(self.classes_)),
            dtype=float,
        )

        class_to_col = {
            int(c): i
            for i, c in enumerate(self.classes_)
        }

        for i, pred in enumerate(preds):
            probs[i, class_to_col[int(pred)]] = 0.999

            if len(self.classes_) > 1:
                remainder = 0.001 / (
                    len(self.classes_) - 1
                )
                for j in range(len(self.classes_)):
                    if j != class_to_col[int(pred)]:
                        probs[i, j] = remainder

        return probs


def infer_call_teacher_unpack(mod):
    """
    Inspect V26.18 call sites so our offline teacher stub returns the exact
    tuple shape expected by the historical script.
    """
    target_names = []

    for fn_name in FAILURE_TO_EPISODE_FUNCTION.values():
        fn = getattr(mod, fn_name)
        source = inspect.getsource(fn)
        tree = ast.parse(source)

        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue

            call = node.value
            if not (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == "call_teacher"
            ):
                continue

            if len(node.targets) != 1:
                continue

            target = node.targets[0]

            if isinstance(target, (ast.Tuple, ast.List)):
                names = []
                for elt in target.elts:
                    if isinstance(elt, ast.Name):
                        names.append(elt.id)
                    else:
                        names.append("unknown")

                if names:
                    target_names.append(tuple(names))

    unique = sorted(set(target_names))

    if not unique:
        return None

    if len(unique) > 1:
        raise RuntimeError(
            "V26.18 episode functions use inconsistent call_teacher "
            f"unpacking signatures: {unique}"
        )

    return unique[0]


def install_offline_teacher_stub(
    mod,
    unpack_names,
    action_to_int,
):
    """
    Disable actual LLM calls after local failure.

    We return a deliberately NON-successful teacher result. This experiment
    reports local execution success only; no teacher result is used as the
    primary outcome.
    """
    if not unpack_names:
        return False

    def stub(*args, **kwargs):
        values = []

        for name in unpack_names:
            lower = name.lower()

            if "action" in lower:
                values.append(None)
            elif "numeric" in lower or "choice" in lower:
                values.append(None)
            elif "success" in lower:
                values.append(False)
            elif "latency" in lower or "time" in lower:
                values.append(0.0)
            elif "attempt" in lower:
                values.append(0)
            elif "error_type" in lower:
                values.append("TEACHER_DISABLED_FOR_EXP03")
            elif "error" in lower:
                values.append(
                    "teacher disabled for matched execution benchmark"
                )
            elif "reason" in lower:
                values.append(
                    "teacher disabled for matched execution benchmark"
                )
            elif "raw" in lower or "response" in lower:
                values.append("")
            else:
                values.append(None)

        return tuple(values)

    mod.call_teacher = stub
    return True


def safe_disconnect():
    try:
        import pybullet as p

        # getConnectionInfo() itself can fail when no connection exists.
        try:
            info = p.getConnectionInfo()
            if info and int(info.get("isConnected", 0)) == 1:
                p.disconnect()
        except Exception:
            try:
                p.disconnect()
            except Exception:
                pass
    except Exception:
        pass


def _infer_tuple_return_names(fn) -> list[str] | None:
    """
    Infer names from simple historical returns such as:
        return episode_row, validated_memory
    or
        return record, teacher_case

    This is only used to label tuple elements; it does not change Stage 1
    execution semantics.
    """
    try:
        source = inspect.getsource(fn)
        tree = ast.parse(source)
    except Exception:
        return None

    candidates = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Return):
            continue

        value = node.value
        if not isinstance(value, (ast.Tuple, ast.List)):
            continue

        names = []

        for elt in value.elts:
            if isinstance(elt, ast.Name):
                names.append(elt.id)
            elif isinstance(elt, ast.Constant):
                names.append("constant")
            elif isinstance(elt, ast.Dict):
                names.append("dict")
            else:
                try:
                    names.append(ast.unparse(elt))
                except Exception:
                    names.append("value")

        candidates.append(names)

    if not candidates:
        return None

    # Prefer the longest tuple shape because episode functions sometimes have
    # early short returns for errors.
    candidates.sort(key=len, reverse=True)
    return candidates[0]


def result_to_dict(result: Any, fn=None) -> dict[str, Any]:
    """
    Normalize historical Stage 1 episode outputs.

    V26.18 episode functions return tuples. In most cases one tuple element is
    the episode record dictionary and another element is optional teaching
    memory. We preserve the episode record and attach auxiliary tuple elements
    only for audit/debugging.
    """
    if isinstance(result, dict):
        return dict(result)

    if isinstance(result, pd.Series):
        return result.to_dict()

    if hasattr(result, "__dict__") and not isinstance(
        result, (tuple, list)
    ):
        return dict(vars(result))

    if isinstance(result, (tuple, list)):
        # Best case: identify the dict that actually contains the local
        # selector/execution fields.
        dict_items = [
            (i, x)
            for i, x in enumerate(result)
            if isinstance(x, dict)
        ]

        preferred_keys = {
            "local_action",
            "local_task_success",
            "local_success",
            "local_recovery_success",
            "local_execution_success",
            "final_success",
            "failure_family",
            "episode",
        }

        for i, item in dict_items:
            if preferred_keys.intersection(item.keys()):
                out = dict(item)
                out["_stage1_tuple_len"] = len(result)
                out["_stage1_episode_dict_index"] = i
                return out

        # If there is exactly one dictionary, it is almost certainly the
        # episode record.
        if len(dict_items) == 1:
            i, item = dict_items[0]
            out = dict(item)
            out["_stage1_tuple_len"] = len(result)
            out["_stage1_episode_dict_index"] = i
            return out

        # If there are multiple dictionaries but none exposes familiar keys,
        # merge them conservatively while retaining their tuple positions.
        if dict_items:
            out = {}
            for i, item in dict_items:
                for k, v in item.items():
                    if k not in out:
                        out[k] = v
                    else:
                        out[f"_tuple{i}_{k}"] = v
            out["_stage1_tuple_len"] = len(result)
            out["_stage1_episode_dict_index"] = -1
            return out

        # Scalar tuple fallback: infer names directly from the Stage 1 return
        # statement so we do not invent a schema.
        names = _infer_tuple_return_names(fn) if fn is not None else None

        if names and len(names) == len(result):
            out = {
                str(name): value
                for name, value in zip(names, result)
            }
            out["_stage1_tuple_len"] = len(result)
            return out

        # Final audit-friendly fallback. This allows the caller to emit the
        # exact tuple content and a useful error showing why no success field
        # could be identified.
        out = {
            f"_tuple_{i}": value
            for i, value in enumerate(result)
        }
        out["_stage1_tuple_len"] = len(result)
        return out

    raise TypeError(
        "Stage 1 episode function returned unsupported result type: "
        f"{type(result).__name__}"
    )

def pick_local_success(row: dict[str, Any]) -> tuple[int, str]:
    """
    Prefer the most explicitly execution-grounded LOCAL outcome field.
    Never use final_success as the primary metric because teacher/forced
    correction may occur after the selector's own recovery attempt.
    """
    candidates = [
        "local_task_success",
        "local_success",
        "local_recovery_success",
        "local_execution_success",
    ]

    for key in candidates:
        if key in row and row[key] is not None:
            try:
                return int(bool(float(row[key]))), key
            except Exception:
                return int(bool(row[key])), key

    raise KeyError(
        "Could not find a local execution-success field in Stage 1 episode "
        f"result. Available keys: {sorted(row)}"
    )


def pick_local_action(row: dict[str, Any]) -> str | None:
    for key in [
        "local_action",
        "selected_action",
        "recovery_action",
        "action",
    ]:
        value = row.get(key)

        if value is not None and not pd.isna(value):
            return str(value)

    return None


def run_one(
    mod,
    stage1_args,
    failure: str,
    episode_seed: int,
    episode_id: int,
    model,
    features: list[str],
    int_to_action: dict[int, str],
):
    safe_disconnect()

    rng = np.random.default_rng(
        episode_seed
    )

    fn_name = FAILURE_TO_EPISODE_FUNCTION[
        failure
    ]
    fn = getattr(mod, fn_name)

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
        elapsed_s = (
            time.perf_counter()
            - t0
        )

        row = result_to_dict(result, fn=fn)
        local_success, success_field = (
            pick_local_success(row)
        )
        local_action = pick_local_action(row)

        return {
            "run_ok": 1,
            "error": "",
            "elapsed_s": elapsed_s,
            "local_execution_success": local_success,
            "local_success_source_field": success_field,
            "local_action_reported": local_action,
            "raw_result_json": json.dumps(
                row,
                default=str,
                sort_keys=True,
            ),
        }

    except Exception as exc:
        elapsed_s = (
            time.perf_counter()
            - t0
        )

        return {
            "run_ok": 0,
            "error": (
                f"{type(exc).__name__}: {exc}"
            ),
            "elapsed_s": elapsed_s,
            "local_execution_success": np.nan,
            "local_success_source_field": "",
            "local_action_reported": None,
            "raw_result_json": "",
        }

    finally:
        safe_disconnect()


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    valid = df.loc[
        df["run_ok"].eq(1)
    ].copy()

    if len(valid) == 0:
        return pd.DataFrame()

    per = (
        valid.groupby(
            ["selector", "failure_family"],
            dropna=False,
        )
        .agg(
            n=("local_execution_success", "size"),
            selection_accuracy=("selection_correct", "mean"),
            raw_local_task_success=(
                "local_execution_success",
                "mean",
            ),
            verified_joint_recovery_success=(
                "verified_joint_recovery_success",
                "mean",
            ),
            mean_episode_runtime_s=(
                "elapsed_s",
                "mean",
            ),
        )
        .reset_index()
    )

    overall = (
        valid.groupby(
            "selector",
            dropna=False,
        )
        .agg(
            n=("local_execution_success", "size"),
            selection_accuracy=("selection_correct", "mean"),
            raw_local_task_success=(
                "local_execution_success",
                "mean",
            ),
            verified_joint_recovery_success=(
                "verified_joint_recovery_success",
                "mean",
            ),
            mean_episode_runtime_s=(
                "elapsed_s",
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

    return pd.concat(
        [overall, per],
        ignore_index=True,
    )


def main():
    cli = parse_args()

    ensure_stage1_python_if_needed()

    RESULTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not STAGE2_KB.exists():
        raise FileNotFoundError(
            f"Stage 2 KB not found:\n  {STAGE2_KB}\n"
            "Run Experiment 01 first."
        )

    print("=" * 120)
    print("EXP03 BRIDGE VERSION: V5-JOINT-RECOVERY")
    print(
        "STAGE 2 — EXPERIMENT 03: LIVE MATCHED NEW PYBULLET EXECUTION"
    )
    print("=" * 120)
    print(f"Stage 1 backend: {STAGE1_SCRIPT}")
    print(f"Stage 1 model:   {STAGE1_MODEL}")
    print(f"Stage 2 KB:      {STAGE2_KB}")
    print(f"Trials/failure:  {cli.trials_per_failure}")
    print(f"Base seed:       {cli.seed}")
    print(f"Top-k:           {cli.top_k}")
    print()

    mod = load_stage1_module()
    if not hasattr(mod, "v24"):
        raise RuntimeError("EXP03 V3 bridge assertion failed: V26.18 has no injected v24 backend.")
    print(f"Confirmed injected v24 backend module: {getattr(mod.v24, '__file__', 'unknown')}")
    stage1_args = stage1_default_args(
        mod,
        gui=cli.gui,
    )

    (
        bundle,
        xgb_model,
        features,
        action_to_int,
        int_to_action,
    ) = load_stage1_bundle()

    missing = [
        f
        for f in features
        if f not in FEATURES
    ]

    if missing:
        raise RuntimeError(
            "Frozen Stage 1 model expects unexpected features: "
            f"{missing}"
        )

    nn_model = KBSelectorModel(
        STAGE2_KB,
        features,
        action_to_int,
        mode="nn1",
        top_k=1,
    )

    topk_model = KBSelectorModel(
        STAGE2_KB,
        features,
        action_to_int,
        mode="weighted_topk",
        top_k=cli.top_k,
    )

    unpack_names = infer_call_teacher_unpack(
        mod
    )

    stub_installed = install_offline_teacher_stub(
        mod,
        unpack_names,
        action_to_int,
    )

    print(
        "Teacher disabled for benchmark: "
        + (
            f"YES, call_teacher tuple={unpack_names}"
            if stub_installed
            else "NO call_teacher unpacking detected"
        )
    )
    print()

    selectors = [
        ("stage1_xgb", xgb_model),
        ("kb_nn1", nn_model),
        ("kb_weighted_topk", topk_model),
    ]

    rows = []
    episode_counter = 0

    for failure_idx, failure in enumerate(
        FAILURE_TO_ACTION
    ):
        expected_action = (
            FAILURE_TO_ACTION[failure]
        )

        print("-" * 120)
        print(
            f"{failure} -> {expected_action}"
        )

        for trial in range(
            cli.trials_per_failure
        ):
            # Unique new seed for this failure/trial; exactly reused by all
            # three selectors.
            episode_seed = (
                cli.seed
                + failure_idx * 10000
                + trial
            )

            matched_results = []

            for selector_name, selector_model in selectors:
                episode_counter += 1

                outcome = run_one(
                    mod,
                    stage1_args,
                    failure,
                    episode_seed,
                    episode_counter,
                    selector_model,
                    features,
                    int_to_action,
                )

                local_action = outcome[
                    "local_action_reported"
                ]

                # If historical episode output omits local_action, recover the
                # selection from the KB adapter's latest prediction. Stage 1 XGB
                # episodes are expected to report local_action.
                if (
                    local_action is None
                    and selector_name == "kb_nn1"
                    and nn_model._last_actions
                ):
                    local_action = nn_model._last_actions[-1]

                if (
                    local_action is None
                    and selector_name == "kb_weighted_topk"
                    and topk_model._last_actions
                ):
                    local_action = topk_model._last_actions[-1]

                selection_correct = (
                    int(
                        local_action
                        == expected_action
                    )
                    if local_action is not None
                    else np.nan
                )

                local_exec = outcome["local_execution_success"]

                # Stage 1 V26.10+ established that task/execution success alone
                # is insufficient for recovery-skill retention: an incorrect
                # action can sometimes still complete the physical task.
                # Therefore the scientifically relevant recovery criterion is
                # JOINT success = correct recovery action AND local execution
                # success.
                if (
                    outcome["run_ok"] == 1
                    and not pd.isna(selection_correct)
                    and not pd.isna(local_exec)
                ):
                    verified_joint_recovery_success = int(
                        int(selection_correct) == 1
                        and int(local_exec) == 1
                    )
                else:
                    verified_joint_recovery_success = np.nan

                record = {
                    "failure_family": failure,
                    "expected_recovery": expected_action,
                    "trial": trial,
                    "matched_seed": episode_seed,
                    "selector": selector_name,
                    "selected_action": local_action,
                    "selection_correct": selection_correct,
                    "verified_joint_recovery_success": verified_joint_recovery_success,
                    **outcome,
                }

                rows.append(record)
                matched_results.append(record)

                status = (
                    "OK"
                    if outcome["run_ok"]
                    else "ERROR"
                )

                print(
                    f"  trial={trial:02d} seed={episode_seed} "
                    f"{selector_name:18s} "
                    f"action={str(local_action):34s} "
                    f"correct={selection_correct} "
                    f"exec_success={outcome['local_execution_success']} "
                    f"{status}"
                )

            # Matched-world integrity audit: all three runs must have used the
            # exact same seed by construction.
            if len(
                {
                    r["matched_seed"]
                    for r in matched_results
                }
            ) != 1:
                raise AssertionError(
                    "Matched-seed integrity failure."
                )

    df = pd.DataFrame(rows)

    raw_path = (
        RESULTS
        / "experiment03_live_matched_episodes.csv"
    )
    df.to_csv(
        raw_path,
        index=False,
    )

    errors = df.loc[
        df["run_ok"].eq(0)
    ].copy()

    error_path = (
        RESULTS
        / "experiment03_live_errors.csv"
    )
    errors.to_csv(
        error_path,
        index=False,
    )

    summary = summarize(df)

    summary_path = (
        RESULTS
        / "experiment03_live_summary.csv"
    )
    summary.to_csv(
        summary_path,
        index=False,
    )

    overall_path = (
        RESULTS
        / "experiment03_live_final_summary.csv"
    )

    if len(summary):
        summary.loc[
            summary["failure_family"].eq(
                "OVERALL"
            )
        ].to_csv(
            overall_path,
            index=False,
        )
    else:
        pd.DataFrame().to_csv(
            overall_path,
            index=False,
        )

    print()
    print("=" * 120)
    print(
        "EXPERIMENT 03 LIVE SUMMARY"
    )
    print("=" * 120)

    if len(summary):
        print(
            summary.to_string(
                index=False
            )
        )
    else:
        print(
            "No successful episode calls were available to summarize."
        )

    print()
    print(
        f"Backend call errors: {len(errors)}/{len(df)}"
    )

    if len(errors):
        print()
        print(
            errors[
                [
                    "failure_family",
                    "trial",
                    "selector",
                    "error",
                ]
            ]
            .head(20)
            .to_string(
                index=False
            )
        )

    print()
    print("Saved:")
    for path in [
        raw_path,
        error_path,
        summary_path,
        overall_path,
    ]:
        print(f"  {path}")

    print()
    if len(errors):
        print(
            "Do not interpret scientific performance yet: one or more Stage 1 "
            "backend calls failed. Fix the bridge first."
        )
    else:
        print(
            "All calls completed through the frozen Stage 1 PyBullet episode "
            "functions. raw_local_task_success is the physical/task-level "
            "outcome, while verified_joint_recovery_success additionally "
            "requires the selector to choose the mechanism-correct recovery "
            "action. Use the JOINT metric as the primary recovery result."
        )


if __name__ == "__main__":
    main()

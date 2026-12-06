"""
Stage 2 Experiment 04 v2 — Recovery Value Function Without Unsupported Counterfactual Actions

Why v2
------
V26.18's episode functions were designed to execute the recovery actions that
belong to each failure family. Forcing arbitrary cross-family actions can enter
historical code paths whose low-level return schemas differ, producing errors
such as:

    TypeError: tuple indices must be integers or slices, not str

Those are backend/interface errors, not meaningful recovery failures. We should
not redefine old Stage 1 execution semantics merely to manufacture negative
counterfactuals.

Instead, v2 uses a cleaner Stage-2 training construction:

  1. Generate NEW PyBullet worlds with the frozen Stage 1 backend.
  2. Execute the mechanism-correct recovery in each world and require objective
     local execution success.
  3. Capture the exact pre-recovery state.
  4. Expand each validated state across the four recovery actions.
  5. Label:
         value_target = 1
       only for the execution-validated, mechanism-correct action;
         value_target = 0
       for the three ontology-incompatible actions.

Positive labels remain execution-validated. Negative labels are explicit
recovery-ontology negatives, not claims that every wrong action was physically
executed and failed.

Held-out comparison:
    Stage 2 value model
    vs KB 1-NN
    vs KB weighted top-k
    vs frozen Stage 1 XGB

Default smoke run:
    py experiments\\04_train_value_model_v2.py

Full run:
    py experiments\\04_train_value_model_v2.py --trials-per-failure 25
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STAGE1_ROOT = ROOT.parent / "pybullet_failure_recover_mir250_ur5"
STAGE1_SCRIPT = STAGE1_ROOT / "experiments" / "research_v26_18_fourth_skill_post_grasp_object_loss_FIXED.py"
STAGE1_MODEL = STAGE1_ROOT / "models" / "open_world_v26_18_four_skill_adaptive_xgb.joblib"
STAGE2_KB = ROOT / "data" / "validated_recovery_kb.csv"

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
VALUE_MODEL_PATH = MODELS_DIR / "stage2_value_model_exp04.joblib"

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

    stage1_python = STAGE1_ROOT / ".venv" / "Scripts" / "python.exe"

    if not stage1_python.exists():
        raise RuntimeError(
            "PyBullet is unavailable and Stage 1 Python was not found:\n"
            f"  {stage1_python}"
        )

    if os.environ.get("STAGE2_EXP04_V2_REEXEC") == "1":
        raise RuntimeError(
            "Re-executed under Stage 1 Python but PyBullet still cannot import."
        )

    print(
        "PyBullet is not installed in the Stage 2 venv. "
        "Re-running Experiment 04 v2 with the frozen Stage 1 venv:"
    )
    print(f"  {stage1_python}")
    print()

    env = os.environ.copy()
    env["STAGE2_EXP04_V2_REEXEC"] = "1"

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
        "stage1_v26_18_for_exp04_v2",
        STAGE1_SCRIPT,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not import Stage 1 V26.18.")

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

        for path in candidates:
            if not path.exists():
                continue
            try:
                obj = mod.load_module(
                    path,
                    "stage1_v24_backend_for_exp04_v2",
                )
            except Exception:
                continue

            if all(hasattr(obj, x) for x in required):
                mod.v24 = obj
                print(f"Injected Stage 1 V24 execution backend: {path}")
                break

    if not hasattr(mod, "v24"):
        raise RuntimeError("Could not inject a compatible Stage 1 V24 backend.")

    return mod


def stage1_default_args(mod, gui):
    old_argv = sys.argv[:]
    try:
        sys.argv = [str(STAGE1_SCRIPT)]
        args = mod.parse_args()
    finally:
        sys.argv = old_argv

    if hasattr(args, "gui"):
        args.gui = bool(gui)

    for name in [
        "sleep", "sleep_s", "pause", "pause_s",
        "render_sleep", "visualization_delay",
    ]:
        if hasattr(args, name):
            setattr(args, name, 0.0)

    return args


def load_stage1_bundle():
    bundle = joblib.load(STAGE1_MODEL)
    model = bundle["model"]
    features = list(bundle["features"])
    mapping = dict(bundle["action_mapping"])

    if all(isinstance(k, str) for k in mapping):
        action_to_int = {str(k): int(v) for k, v in mapping.items()}
    else:
        action_to_int = {str(v): int(k) for k, v in mapping.items()}

    int_to_action = {int(v): str(k) for k, v in action_to_int.items()}
    return bundle, model, features, action_to_int, int_to_action


class CorrectActionCaptureModel:
    def __init__(self, action, action_to_int, features):
        self.action = action
        self.action_to_int = action_to_int
        self.features = list(features)
        self.classes_ = np.array(
            sorted(set(action_to_int.values())),
            dtype=int,
        )
        self.captured = []

    def _frame(self, X):
        if isinstance(X, pd.DataFrame):
            frame = X.copy()
        else:
            frame = pd.DataFrame(X, columns=self.features)

        for _, row in frame.iterrows():
            self.captured.append(
                {f: float(row[f]) for f in self.features}
            )
        return frame

    def predict(self, X):
        frame = self._frame(X)
        return np.full(
            len(frame),
            int(self.action_to_int[self.action]),
            dtype=int,
        )

    def predict_proba(self, X):
        frame = self._frame(X)
        probs = np.full(
            (len(frame), len(self.classes_)),
            0.001 / max(1, len(self.classes_) - 1),
            dtype=float,
        )
        target = int(self.action_to_int[self.action])
        col = list(self.classes_).index(target)
        probs[:, col] = 0.999
        return probs


def normalize_result(result):
    if isinstance(result, dict):
        return dict(result)
    if isinstance(result, pd.Series):
        return result.to_dict()

    if isinstance(result, (tuple, list)):
        dicts = [x for x in result if isinstance(x, dict)]
        preferred = {
            "local_action", "local_success", "local_task_success",
            "final_success", "failure_family",
        }

        for item in dicts:
            if preferred.intersection(item.keys()):
                return dict(item)

        if len(dicts) == 1:
            return dict(dicts[0])

        if dicts:
            merged = {}
            for item in dicts:
                for k, v in item.items():
                    merged.setdefault(k, v)
            return merged

    if hasattr(result, "__dict__"):
        return dict(vars(result))

    raise TypeError(f"Unsupported episode result type: {type(result).__name__}")


def local_success(row):
    for key in [
        "local_task_success",
        "local_success",
        "local_recovery_success",
        "local_execution_success",
    ]:
        if key in row and row[key] is not None:
            try:
                return int(bool(float(row[key]))), key
            except Exception:
                return int(bool(row[key])), key

    raise KeyError(
        "No local success field. Available keys: "
        + ", ".join(sorted(row))
    )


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


def generate_validated_world(
    mod,
    stage1_args,
    failure,
    seed,
    episode_id,
    features,
    action_to_int,
    int_to_action,
):
    correct_action = FAILURE_TO_ACTION[failure]
    selector = CorrectActionCaptureModel(
        correct_action,
        action_to_int,
        features,
    )

    safe_disconnect()
    rng = np.random.default_rng(seed)
    fn = getattr(mod, FAILURE_TO_EPISODE_FUNCTION[failure])
    t0 = time.perf_counter()

    try:
        result = fn(
            1,
            episode_id,
            rng,
            stage1_args,
            selector,
            features,
            int_to_action,
        )

        elapsed = time.perf_counter() - t0
        row = normalize_result(result)
        success, success_field = local_success(row)

        if not selector.captured:
            raise RuntimeError("No selector state was captured.")

        state = dict(selector.captured[0])

        return {
            "run_ok": 1,
            "error": "",
            "failure_family": failure,
            "correct_recovery": correct_action,
            "positive_execution_verified": int(success == 1),
            "raw_local_task_success": int(success),
            "local_success_source_field": success_field,
            "episode_runtime_s": elapsed,
            **state,
        }

    except Exception as exc:
        return {
            "run_ok": 0,
            "error": f"{type(exc).__name__}: {exc}",
            "failure_family": failure,
            "correct_recovery": correct_action,
            "positive_execution_verified": np.nan,
            "raw_local_task_success": np.nan,
            "local_success_source_field": "",
            "episode_runtime_s": time.perf_counter() - t0,
        }

    finally:
        safe_disconnect()


def expand_state_action_rows(worlds, features):
    rows = []

    for _, world in worlds.iterrows():
        correct = world["correct_recovery"]

        for action in CANDIDATE_ACTIONS:
            rows.append(
                {
                    "world_id": world["world_id"],
                    "failure_family": world["failure_family"],
                    "matched_seed": int(world["matched_seed"]),
                    "recovery_skill": action,
                    "value_target": int(
                        action == correct
                        and int(world["positive_execution_verified"]) == 1
                    ),
                    "label_source": (
                        "execution_validated_positive"
                        if action == correct
                        else "ontology_negative_not_counterfactual_execution"
                    ),
                    **{
                        f: float(world[f])
                        for f in features
                    },
                }
            )

    return pd.DataFrame(rows)


def split_worlds(worlds, train_fraction, seed):
    rng = np.random.default_rng(seed)
    records = []

    for failure, g in worlds.groupby("failure_family", sort=True):
        ids = g["world_id"].tolist()
        rng.shuffle(ids)

        if len(ids) < 2:
            raise RuntimeError(
                f"Need >=2 worlds for {failure}; got {len(ids)}"
            )

        n_train = int(round(len(ids) * train_fraction))
        n_train = max(1, min(len(ids) - 1, n_train))
        train_ids = set(ids[:n_train])

        for wid in ids:
            records.append(
                {
                    "world_id": wid,
                    "failure_family": failure,
                    "split": "train" if wid in train_ids else "test",
                }
            )

    return pd.DataFrame(records)


def load_retriever(features):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))

    from src.knowledge_base import RecoveryKnowledgeBase
    from src.retrieval import RecoveryRetriever

    kb = RecoveryKnowledgeBase(STAGE2_KB)
    return RecoveryRetriever(kb, features=features)


def kb_weighted_action(retriever, state, top_k):
    cases = retriever.retrieve_cases(state, top_k=top_k)
    if not cases:
        return None

    groups = defaultdict(list)
    for case in cases:
        groups[case.recovery_skill].append(case)

    ranked = []
    for skill, xs in groups.items():
        score = float(sum(x.similarity for x in xs))
        best = float(min(x.distance for x in xs))
        ranked.append((skill, score, best))

    ranked.sort(key=lambda z: (-z[1], z[2], z[0]))
    return ranked[0][0]


def frozen_xgb_action(model, features, inv, state):
    X = pd.DataFrame(
        [[float(state[f]) for f in features]],
        columns=features,
    )
    pred = int(model.predict(X)[0])
    return inv[pred]


def train_value_model(train_rows, features):
    """
    Use a simple, portable state-action value classifier. Action is explicitly
    part of the input; the target is binary verified recovery value.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline

    X = train_rows[features + ["recovery_skill"]].copy()
    y = train_rows["value_target"].astype(int)

    prep = ColumnTransformer(
        [
            (
                "action",
                OneHotEncoder(handle_unknown="ignore"),
                ["recovery_skill"],
            ),
        ],
        remainder="passthrough",
    )

    clf = RandomForestClassifier(
        n_estimators=400,
        max_depth=8,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=65027,
        n_jobs=-1,
    )

    pipe = Pipeline(
        [
            ("prep", prep),
            ("clf", clf),
        ]
    )
    pipe.fit(X, y)

    class ValueAdapter:
        def __init__(self, pipeline, features):
            self.pipeline = pipeline
            self.features = list(features)

        def rank_skills(self, state, skills):
            rows = []
            for skill in skills:
                row = {f: float(state[f]) for f in self.features}
                row["recovery_skill"] = skill
                rows.append(row)

            frame = pd.DataFrame(rows)
            probs = self.pipeline.predict_proba(frame)[:, 1]

            ranked = sorted(
                zip(skills, probs),
                key=lambda z: (-float(z[1]), z[0]),
            )
            return [
                (skill, float(prob))
                for skill, prob in ranked
            ]

    return ValueAdapter(pipe, features), pipe


def evaluate(
    test_worlds,
    value_model,
    xgb_model,
    features,
    inv,
    top_k,
):
    retriever = load_retriever(features)
    predictions = []
    diagnostics = []

    for _, world in test_worlds.iterrows():
        state = {
            f: float(world[f])
            for f in features
        }
        expected = world["correct_recovery"]

        ranked = value_model.rank_skills(
            state,
            CANDIDATE_ACTIONS,
        )
        value_action = ranked[0][0]

        for action, probability in ranked:
            diagnostics.append(
                {
                    "world_id": world["world_id"],
                    "failure_family": world["failure_family"],
                    "candidate_action": action,
                    "predicted_value": float(probability),
                    "is_correct_action": int(action == expected),
                }
            )

        nn = retriever.retrieve_cases(state, top_k=1)
        nn_action = nn[0].recovery_skill if nn else None
        topk_action = kb_weighted_action(retriever, state, top_k)
        xgb_action = frozen_xgb_action(
            xgb_model,
            features,
            inv,
            state,
        )

        selectors = {
            "stage2_value": value_action,
            "kb_nn1": nn_action,
            "kb_weighted_topk": topk_action,
            "stage1_xgb": xgb_action,
        }

        for selector_name, selected in selectors.items():
            correct = int(selected == expected)
            execution_supported_joint = int(
                correct == 1
                and int(world["positive_execution_verified"]) == 1
            )

            predictions.append(
                {
                    "world_id": world["world_id"],
                    "failure_family": world["failure_family"],
                    "matched_seed": int(world["matched_seed"]),
                    "expected_recovery": expected,
                    "selector": selector_name,
                    "selected_action": selected,
                    "selection_correct": correct,
                    "execution_supported_joint_recovery_success": execution_supported_joint,
                }
            )

    pred = pd.DataFrame(predictions)
    diag = pd.DataFrame(diagnostics)

    per = (
        pred.groupby(
            ["selector", "failure_family"],
            dropna=False,
        )
        .agg(
            n=("selection_correct", "size"),
            selection_accuracy=("selection_correct", "mean"),
            execution_supported_joint_recovery_success=(
                "execution_supported_joint_recovery_success",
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
            execution_supported_joint_recovery_success=(
                "execution_supported_joint_recovery_success",
                "mean",
            ),
        )
        .reset_index()
    )
    overall.insert(1, "failure_family", "OVERALL")

    summary = pd.concat(
        [overall, per],
        ignore_index=True,
    )
    return pred, summary, diag


def main():
    cli = parse_args()

    if not 0 < cli.train_fraction < 1:
        raise ValueError("--train-fraction must be between 0 and 1.")

    ensure_stage1_python_if_needed()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 124)
    print("STAGE 2 — EXPERIMENT 04 v2: RECOVERY VALUE MODEL")
    print("=" * 124)
    print(f"Worlds/failure:       {cli.trials_per_failure}")
    print(f"New PyBullet worlds:  {len(FAILURE_TO_ACTION) * cli.trials_per_failure}")
    print(
        "Training rows/world: 4 "
        "(1 execution-validated positive + 3 ontology negatives)"
    )
    print(f"Train fraction:       {cli.train_fraction:.2f}")
    print(f"Seed:                 {cli.seed}")
    print()

    mod = load_stage1_module()
    stage1_args = stage1_default_args(mod, cli.gui)

    (
        _bundle,
        xgb_model,
        features,
        action_to_int,
        int_to_action,
    ) = load_stage1_bundle()

    worlds = []
    episode_id = 0

    for failure_index, failure in enumerate(FAILURE_TO_ACTION):
        print("-" * 124)
        print(f"{failure} -> {FAILURE_TO_ACTION[failure]}")

        for trial in range(cli.trials_per_failure):
            episode_id += 1
            seed = cli.seed + failure_index * 10000 + trial

            result = generate_validated_world(
                mod,
                stage1_args,
                failure,
                seed,
                episode_id,
                features,
                action_to_int,
                int_to_action,
            )

            result["world_id"] = f"{failure}__{seed}"
            result["matched_seed"] = seed
            result["trial"] = trial
            worlds.append(result)

            print(
                f"  trial={trial:02d} seed={seed} "
                f"positive_exec={result['positive_execution_verified']} "
                f"{'OK' if result['run_ok'] else 'ERROR'}"
            )

    worlds = pd.DataFrame(worlds)

    worlds_path = DATA_DIR / "experiment04_validated_worlds.csv"
    worlds.to_csv(worlds_path, index=False)

    errors = worlds.loc[worlds["run_ok"].eq(0)].copy()
    error_path = RESULTS_DIR / "experiment04_execution_errors.csv"
    errors.to_csv(error_path, index=False)

    failed_positive = worlds.loc[
        worlds["run_ok"].eq(1)
        & worlds["positive_execution_verified"].ne(1)
    ]

    print()
    print(f"Execution backend errors: {len(errors)}/{len(worlds)}")
    print(
        "Correct-action executions not verified successful: "
        f"{len(failed_positive)}/{len(worlds)}"
    )

    if len(errors) or len(failed_positive):
        print(
            "Stopping before value-model training because positive "
            "execution validation is incomplete."
        )
        return

    state_action = expand_state_action_rows(worlds, features)
    state_action_path = (
        DATA_DIR / "experiment04_value_training_rows.csv"
    )
    state_action.to_csv(state_action_path, index=False)

    split_manifest = split_worlds(
        worlds,
        cli.train_fraction,
        cli.seed,
    )
    split_path = DATA_DIR / "experiment04_split_manifest.csv"
    split_manifest.to_csv(split_path, index=False)

    split_map = dict(
        zip(
            split_manifest["world_id"],
            split_manifest["split"],
        )
    )
    state_action["split"] = state_action["world_id"].map(split_map)

    train_rows = state_action.loc[
        state_action["split"].eq("train")
    ].copy()

    test_ids = set(
        split_manifest.loc[
            split_manifest["split"].eq("test"),
            "world_id",
        ]
    )
    test_worlds = worlds.loc[
        worlds["world_id"].isin(test_ids)
    ].copy()

    value_model, pipeline = train_value_model(
        train_rows,
        features,
    )

    joblib.dump(
        {
            "pipeline": pipeline,
            "features": features,
            "candidate_actions": CANDIDATE_ACTIONS,
            "target_definition": (
                "execution-validated correct action=1; "
                "ontology-incompatible action=0"
            ),
        },
        VALUE_MODEL_PATH,
    )

    pred, summary, diagnostics = evaluate(
        test_worlds,
        value_model,
        xgb_model,
        features,
        int_to_action,
        cli.top_k,
    )

    pred_path = RESULTS_DIR / "experiment04_heldout_predictions.csv"
    summary_path = RESULTS_DIR / "experiment04_heldout_summary.csv"
    diag_path = RESULTS_DIR / "experiment04_value_probability_diagnostics.csv"

    pred.to_csv(pred_path, index=False)
    summary.to_csv(summary_path, index=False)
    diagnostics.to_csv(diag_path, index=False)

    print()
    print("=" * 124)
    print("EXPERIMENT 04 v2 HELD-OUT RESULTS")
    print("=" * 124)
    print(
        f"Train worlds: {(split_manifest['split'] == 'train').sum()} | "
        f"Test worlds: {(split_manifest['split'] == 'test').sum()} | "
        f"Training rows: {len(train_rows)}"
    )
    print()
    print(summary.to_string(index=False))

    print()
    print("Saved:")
    for path in [
        worlds_path,
        state_action_path,
        split_path,
        error_path,
        pred_path,
        summary_path,
        diag_path,
        VALUE_MODEL_PATH,
    ]:
        print(f"  {path}")

    print()
    print(
        "Important: negative value labels are ontology negatives, not "
        "counterfactual physical-failure observations. Positive labels are "
        "execution-validated. Report this distinction explicitly."
    )


if __name__ == "__main__":
    main()

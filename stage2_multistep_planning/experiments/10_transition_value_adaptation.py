"""
Stage 2 Experiment 10 — Transition-State Value Adaptation with Retention Gate

Motivation
----------
Experiment 09 solved first-step ordering (60/60 held-out episodes) but final
success remained 80%. Experiment 09b showed all 12 failures were the same
second-stage confusion:

    expected: REPLAN_ARM_TO_OBSERVED_OBJECT
    selected: REACQUIRE_OBJECT

after:
    TRANSIENT_ACTUATOR_JAM -> POST_PLAN_TARGET_DISPLACEMENT
    TRANSIENT_IK_FAILURE   -> POST_PLAN_TARGET_DISPLACEMENT

Experiment 10 tests whether value adaptation on VERIFIED POST-RECOVERY STATES
repairs this transition-state distribution shift without damaging primitive
recovery retention.

Design
------
1. Reconstruct the Experiment 09 train/test split from the saved history dataset.
2. On TRAIN rows only:
   - recreate the live compound PyBullet episode,
   - execute the known-correct first recovery,
   - require low-level execution verification,
   - observe the actual post-transition state,
   - create four state-action rows:
         correct second recovery -> 1
         other three actions     -> 0
     As in Experiment 04, negatives are ontology-derived, not physically
     executed counterfactual failures.
3. Append these transition rows to the original Experiment 04 value-training
   rows and train a new RandomForest value/compatibility model.
4. Apply a retention gate on previously validated primitive states.
5. On Experiment 09 HELD-OUT matched seeds only, compare:
       history_aware_original_value
       history_aware_adapted_value
       oracle_order_search
       observation_only_search
       myopic_value_greedy

Primary questions
-----------------
A. Does adapted value repair the 80% -> near-100% history-aware live success?
B. Does primitive action-selection retention remain intact?

Run:
    py experiments\\10_transition_value_adaptation.py
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

EXP07_PATH = ROOT / "experiments" / "07_live_compound_execution.py"
EXP08_PATH = ROOT / "experiments" / "08_oracle_order_ablation.py"
EXP09_PATH = ROOT / "experiments" / "09_history_aware_search.py"

HISTORY_CSV = RESULTS / "experiment09_history_dataset.csv"
HISTORY_MODEL_PATH = MODELS / "stage2_history_order_model_exp09.joblib"

EXP04_TRAIN = DATA / "experiment04_value_training_rows.csv"
EXP04_WORLDS = DATA / "experiment04_validated_worlds.csv"
EXP04_SPLIT = DATA / "experiment04_split_manifest.csv"

ADAPTED_MODEL_PATH = MODELS / "stage2_transition_adapted_value_exp10.joblib"

STAGE1_ROOT = ROOT.parent / "pybullet_failure_recover_mir250_ur5"

CANDIDATE_ACTIONS = [
    "RETRY_MOTION",
    "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "RETRY_ARM_IK",
    "REACQUIRE_OBJECT",
]

FAILURE_TO_ACTION = {
    "TRANSIENT_ACTUATOR_JAM": "RETRY_MOTION",
    "POST_PLAN_TARGET_DISPLACEMENT": "REPLAN_ARM_TO_OBSERVED_OBJECT",
    "TRANSIENT_IK_FAILURE": "RETRY_ARM_IK",
    "POST_GRASP_OBJECT_LOSS": "REACQUIRE_OBJECT",
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train-fraction", type=float, default=0.70)
    p.add_argument("--seed", type=int, default=109027)
    p.add_argument("--gui", action="store_true")
    p.add_argument(
        "--retention-threshold",
        type=float,
        default=1.0,
        help="Required adapted-model primitive replay accuracy.",
    )
    return p.parse_args()


def ensure_stage1_python():
    try:
        import pybullet  # noqa: F401
        return
    except Exception:
        pass

    py = STAGE1_ROOT / ".venv" / "Scripts" / "python.exe"

    if not py.exists():
        raise RuntimeError(
            "PyBullet unavailable and Stage 1 Python not found:\n"
            f"  {py}"
        )

    if os.environ.get("STAGE2_EXP10_REEXEC") == "1":
        raise RuntimeError(
            "Re-executed under Stage 1 Python but PyBullet still cannot import."
        )

    print(
        "PyBullet is not installed in the Stage 2 venv. "
        "Re-running Experiment 10 with the frozen Stage 1 venv:"
    )
    print(f"  {py}")
    print()

    env = os.environ.copy()
    env["STAGE2_EXP10_REEXEC"] = "1"

    completed = subprocess.run(
        [str(py), str(Path(__file__).resolve()), *sys.argv[1:]],
        cwd=str(ROOT),
        env=env,
    )

    raise SystemExit(completed.returncode)


def load_script(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def detect_action_col(df):
    for c in [
        "recovery_skill",
        "action",
        "candidate_action",
        "validated_action",
    ]:
        if c in df.columns:
            return c
    raise RuntimeError(
        "Could not detect action column in Experiment 04 training rows.\n"
        f"Columns: {list(df.columns)}"
    )


def detect_target_col(df, action_col, features):
    preferred = [
        "target",
        "label",
        "value_target",
        "success",
        "y",
        "is_correct",
        "compatible",
    ]

    for c in preferred:
        if c in df.columns:
            vals = set(
                pd.to_numeric(
                    df[c],
                    errors="coerce",
                )
                .dropna()
                .astype(int)
                .unique()
                .tolist()
            )
            if vals.issubset({0, 1}) and vals:
                return c

    for c in df.columns:
        if c == action_col or c in features:
            continue
        vals = set(
            pd.to_numeric(
                df[c],
                errors="coerce",
            )
            .dropna()
            .astype(int)
            .unique()
            .tolist()
        )
        if vals and vals.issubset({0, 1}):
            return c

    raise RuntimeError(
        "Could not detect binary target column in Experiment 04 training rows.\n"
        f"Columns: {list(df.columns)}"
    )


def normalize_exp04_training(df, features):
    action_col = detect_action_col(df)
    target_col = detect_target_col(
        df,
        action_col,
        features,
    )

    required = set(features)
    missing = sorted(required - set(df.columns))
    if missing:
        raise RuntimeError(
            "Experiment 04 training rows are missing value features:\n"
            + "\n".join(missing)
        )

    out = df[
        features + [action_col, target_col]
    ].copy()

    out = out.rename(
        columns={
            action_col: "recovery_skill",
            target_col: "target",
        }
    )

    out["recovery_skill"] = (
        out["recovery_skill"].astype(str)
    )
    out["target"] = pd.to_numeric(
        out["target"],
        errors="raise",
    ).astype(int)

    return out, action_col, target_col


def train_value_model(rows, features, seed):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    X = rows[
        features + ["recovery_skill"]
    ].copy()
    y = rows["target"].astype(int)

    pre = ColumnTransformer(
        transformers=[
            (
                "action",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                ["recovery_skill"],
            ),
            (
                "numeric",
                "passthrough",
                features,
            ),
        ]
    )

    clf = RandomForestClassifier(
        n_estimators=500,
        max_depth=10,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )

    pipe = Pipeline(
        [
            ("preprocess", pre),
            ("classifier", clf),
        ]
    )

    pipe.fit(X, y)
    return pipe


def collect_transition_state(
    exp07,
    exp09,
    mod,
    args,
    features,
    pair,
    seed,
):
    """
    One live training transition:
      baseline -> first cue -> compound state -> execute correct action 1 ->
      verify -> observe residual second-failure state.
    """
    exp07.safe_disconnect()

    rng = np.random.default_rng(seed)

    try:
        ctx = mod.setup_episode(args)

        _h0 = exp09.observe_baseline(
            exp07,
            mod,
            ctx,
            features,
            args,
        )

        first_state = exp09.inject_single_cue(
            exp07,
            mod,
            ctx,
            pair[0],
            rng,
            args,
        )

        _h1 = exp07.observe_state(
            mod,
            ctx,
            first_state,
            features,
            args,
        )

        episode_state = exp09.extend_to_compound(
            exp07,
            mod,
            ctx,
            first_state,
            pair[1],
            rng,
            args,
        )

        _h2 = exp07.observe_state(
            mod,
            ctx,
            episode_state,
            features,
            args,
        )

        correct_first = FAILURE_TO_ACTION[
            pair[0]
        ]

        result = exp07.execute_credited_action(
            mod,
            ctx,
            episode_state,
            correct_first,
            args,
        )

        if int(result["fault_cleared"]) != 1:
            raise RuntimeError(
                "Correct first recovery did not clear the first fault."
            )

        residual_state = exp07.observe_state(
            mod,
            ctx,
            episode_state,
            features,
            args,
        )

        return {
            "run_ok": 1,
            "error": "",
            "failure1": pair[0],
            "failure2": pair[1],
            "first_action": correct_first,
            "expected_second_action": FAILURE_TO_ACTION[
                pair[1]
            ],
            "matched_seed": seed,
            **{
                f: float(residual_state[f])
                for f in features
            },
        }

    except Exception as exc:
        return {
            "run_ok": 0,
            "error": f"{type(exc).__name__}: {exc}",
            "failure1": pair[0],
            "failure2": pair[1],
            "first_action": FAILURE_TO_ACTION[
                pair[0]
            ],
            "expected_second_action": FAILURE_TO_ACTION[
                pair[1]
            ],
            "matched_seed": seed,
        }

    finally:
        exp07.safe_disconnect()


def expand_transition_rows(states, features):
    rows = []

    for _, r in states.iterrows():
        correct = str(
            r["expected_second_action"]
        )

        for action in CANDIDATE_ACTIONS:
            out = {
                f: float(r[f])
                for f in features
            }

            out.update(
                {
                    "recovery_skill": action,
                    "target": int(
                        action == correct
                    ),
                    "source": "verified_post_transition",
                    "failure1": r["failure1"],
                    "failure2": r["failure2"],
                    "matched_seed": int(
                        r["matched_seed"]
                    ),
                }
            )

            rows.append(out)

    return pd.DataFrame(rows)


def predict_action(pipeline, state, features):
    frame = pd.DataFrame(
        [
            {
                **{
                    f: float(state[f])
                    for f in features
                },
                "recovery_skill": action,
            }
            for action in CANDIDATE_ACTIONS
        ]
    )

    probs = pipeline.predict_proba(frame)
    classes = list(pipeline.classes_)
    pos = classes.index(1)

    scores = {
        action: float(prob)
        for action, prob in zip(
            CANDIDATE_ACTIONS,
            probs[:, pos],
        )
    }

    return max(
        CANDIDATE_ACTIONS,
        key=lambda a: (
            scores[a],
            a,
        ),
    ), scores


def expected_action_from_world_row(row):
    if "failure_family" in row:
        ff = str(row["failure_family"])
        if ff in FAILURE_TO_ACTION:
            return FAILURE_TO_ACTION[ff]

    for c in [
        "validated_action",
        "expected_action",
        "correct_action",
        "target_action",
    ]:
        if c in row and pd.notna(row[c]):
            a = str(row[c])
            if a in CANDIDATE_ACTIONS:
                return a

    return None


def load_primitive_replay(features):
    if not EXP04_WORLDS.exists():
        raise FileNotFoundError(EXP04_WORLDS)

    worlds = pd.read_csv(EXP04_WORLDS)

    missing = sorted(
        set(features) - set(worlds.columns)
    )
    if missing:
        raise RuntimeError(
            "Validated-world replay file missing features:\n"
            + "\n".join(missing)
        )

    worlds["expected_action_exp10"] = [
        expected_action_from_world_row(r)
        for _, r in worlds.iterrows()
    ]

    worlds = worlds.loc[
        worlds[
            "expected_action_exp10"
        ].isin(CANDIDATE_ACTIONS)
    ].copy()

    # If an explicit split is already present, prefer held-out/test worlds.
    if "split" in worlds.columns:
        test = worlds.loc[
            worlds["split"]
            .astype(str)
            .str.lower()
            .isin(
                [
                    "test",
                    "heldout",
                    "held_out",
                    "validation",
                ]
            )
        ].copy()
        if len(test):
            return test, "explicit_test_split"

    # Try a split manifest if it can be joined unambiguously.
    if EXP04_SPLIT.exists():
        split = pd.read_csv(EXP04_SPLIT)

        common = [
            c
            for c in [
                "world_id",
                "episode_id",
                "episode",
                "case_id",
                "seed",
                "matched_seed",
            ]
            if c in worlds.columns
            and c in split.columns
        ]

        split_col = next(
            (
                c
                for c in [
                    "split",
                    "set",
                    "partition",
                ]
                if c in split.columns
            ),
            None,
        )

        if common and split_col:
            key = common[0]
            merged = worlds.merge(
                split[
                    [key, split_col]
                ].drop_duplicates(),
                on=key,
                how="left",
            )

            test = merged.loc[
                merged[split_col]
                .astype(str)
                .str.lower()
                .isin(
                    [
                        "test",
                        "heldout",
                        "held_out",
                        "validation",
                    ]
                )
            ].copy()

            if len(test):
                return test, (
                    f"manifest_test_split_on_{key}"
                )

    # Fallback: all previously validated primitive worlds.
    return worlds, "all_validated_primitive_worlds"


def evaluate_replay(
    original_pipeline,
    adapted_pipeline,
    replay,
    features,
):
    rows = []

    for _, r in replay.iterrows():
        state = {
            f: float(r[f])
            for f in features
        }

        expected = str(
            r["expected_action_exp10"]
        )

        orig, _ = predict_action(
            original_pipeline,
            state,
            features,
        )
        adapt, _ = predict_action(
            adapted_pipeline,
            state,
            features,
        )

        rows.append(
            {
                "expected_action": expected,
                "original_action": orig,
                "adapted_action": adapt,
                "original_correct": int(
                    orig == expected
                ),
                "adapted_correct": int(
                    adapt == expected
                ),
            }
        )

    out = pd.DataFrame(rows)
    return out


def run_live_test(
    exp07,
    exp08,
    exp09,
    mod,
    args,
    pair,
    seed,
    selector,
    history_model,
    hist_features,
    original_value,
    adapted_value,
    features,
):
    exp07.safe_disconnect()
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    try:
        ctx = mod.setup_episode(args)

        h0 = exp09.observe_baseline(
            exp07,
            mod,
            ctx,
            features,
            args,
        )

        first_state = exp09.inject_single_cue(
            exp07,
            mod,
            ctx,
            pair[0],
            rng,
            args,
        )

        h1 = exp07.observe_state(
            mod,
            ctx,
            first_state,
            features,
            args,
        )

        episode_state = exp09.extend_to_compound(
            exp07,
            mod,
            ctx,
            first_state,
            pair[1],
            rng,
            args,
        )

        h2 = exp07.observe_state(
            mod,
            ctx,
            episode_state,
            features,
            args,
        )

        hv = exp09.history_vector(
            h0,
            h1,
            h2,
            features,
        )

        Xh = pd.DataFrame(
            [[hv[c] for c in hist_features]],
            columns=hist_features,
        )

        history_first = str(
            history_model.predict(Xh)[0]
        )

        if selector == "oracle_order_search":
            planned = exp07.search_depth2(
                mod,
                original_value,
                episode_state,
                h2,
                features,
                args,
            )

        elif selector == "observation_only_search":
            planned, _ = (
                exp08.observation_only_plan(
                    exp07,
                    original_value,
                    h2,
                    features,
                )
            )

        else:
            planned = None

        actions = []
        clears = []

        for step in [1, 2]:
            state = exp07.observe_state(
                mod,
                ctx,
                episode_state,
                features,
                args,
            )

            if selector == "history_aware_original_value":
                if step == 1:
                    action = history_first
                else:
                    action, _ = predict_action(
                        original_value,
                        state,
                        features,
                    )

            elif selector == "history_aware_adapted_value":
                if step == 1:
                    action = history_first
                else:
                    action, _ = predict_action(
                        adapted_value,
                        state,
                        features,
                    )

            elif selector == "oracle_order_search":
                action = planned[step - 1]

            elif selector == "observation_only_search":
                action = planned[step - 1]

            elif selector == "myopic_value_greedy":
                action, _ = predict_action(
                    original_value,
                    state,
                    features,
                )

            else:
                raise RuntimeError(
                    f"Unknown selector {selector}"
                )

            result = exp07.execute_credited_action(
                mod,
                ctx,
                episode_state,
                action,
                args,
            )

            actions.append(action)
            clears.append(
                int(result["fault_cleared"])
            )

        return {
            "run_ok": 1,
            "error": "",
            "selector": selector,
            "failure1": pair[0],
            "failure2": pair[1],
            "expected_action1": FAILURE_TO_ACTION[
                pair[0]
            ],
            "expected_action2": FAILURE_TO_ACTION[
                pair[1]
            ],
            "selected_action1": actions[0],
            "selected_action2": actions[1],
            "step1_clear": clears[0],
            "step2_clear": clears[1],
            "live_compound_success": int(
                len(
                    episode_state[
                        "active_failures"
                    ]
                ) == 0
            ),
            "runtime_s": (
                time.perf_counter() - t0
            ),
        }

    except Exception as exc:
        return {
            "run_ok": 0,
            "error": f"{type(exc).__name__}: {exc}",
            "selector": selector,
            "failure1": pair[0],
            "failure2": pair[1],
            "expected_action1": FAILURE_TO_ACTION[
                pair[0]
            ],
            "expected_action2": FAILURE_TO_ACTION[
                pair[1]
            ],
            "selected_action1": "",
            "selected_action2": "",
            "step1_clear": np.nan,
            "step2_clear": np.nan,
            "live_compound_success": np.nan,
            "runtime_s": (
                time.perf_counter() - t0
            ),
        }

    finally:
        exp07.safe_disconnect()


def summarize_live(df):
    good = df.loc[
        df["run_ok"].eq(1)
    ].copy()

    overall = (
        good.groupby("selector")
        .agg(
            n=("live_compound_success", "size"),
            live_compound_success=(
                "live_compound_success",
                "mean",
            ),
            step1_clear_rate=(
                "step1_clear",
                "mean",
            ),
            step2_clear_rate=(
                "step2_clear",
                "mean",
            ),
            mean_runtime_s=(
                "runtime_s",
                "mean",
            ),
        )
        .reset_index()
    )

    overall.insert(
        1,
        "ordered_pair",
        "OVERALL",
    )

    good["ordered_pair"] = (
        good["failure1"]
        + " -> "
        + good["failure2"]
    )

    pair = (
        good.groupby(
            ["selector", "ordered_pair"],
            sort=True,
        )
        .agg(
            n=("live_compound_success", "size"),
            live_compound_success=(
                "live_compound_success",
                "mean",
            ),
            step1_clear_rate=(
                "step1_clear",
                "mean",
            ),
            step2_clear_rate=(
                "step2_clear",
                "mean",
            ),
            mean_runtime_s=(
                "runtime_s",
                "mean",
            ),
        )
        .reset_index()
    )

    return pd.concat(
        [overall, pair],
        ignore_index=True,
    )


def main():
    cli = parse_args()

    ensure_stage1_python()

    RESULTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    exp07 = load_script(
        EXP07_PATH,
        "exp07_for_exp10",
    )
    exp08 = load_script(
        EXP08_PATH,
        "exp08_for_exp10",
    )
    exp09 = load_script(
        EXP09_PATH,
        "exp09_for_exp10",
    )

    mod = exp07.load_stage1_module()
    args = exp07.stage1_args(
        mod,
        cli.gui,
    )

    (
        original_value,
        features,
        _xgb,
        _inv,
    ) = exp07.load_models()

    if not HISTORY_CSV.exists():
        raise FileNotFoundError(HISTORY_CSV)

    history = pd.read_csv(HISTORY_CSV)

    if "split" not in history.columns:
        history = exp09.split_history(
            history,
            cli.train_fraction,
            cli.seed,
        )

    train_hist = history.loc[
        history["split"].eq("train")
        & history["run_ok"].eq(1)
    ].copy()

    test_hist = history.loc[
        history["split"].eq("test")
        & history["run_ok"].eq(1)
    ].copy()

    if not HISTORY_MODEL_PATH.exists():
        raise FileNotFoundError(
            HISTORY_MODEL_PATH
        )

    history_bundle = joblib.load(
        HISTORY_MODEL_PATH
    )
    history_model = history_bundle["model"]
    hist_features = list(
        history_bundle["history_features"]
    )

    print("=" * 144)
    print("STAGE 2 — EXPERIMENT 10: TRANSITION-STATE VALUE ADAPTATION WITH RETENTION GATE")
    print("=" * 144)
    print(f"History train rows: {len(train_hist)}")
    print(f"History test rows:  {len(test_hist)}")
    print()

    transition_records = []

    for i, r in train_hist.iterrows():
        pair = (
            str(r["failure1"]),
            str(r["failure2"]),
        )

        seed = int(r["matched_seed"])

        rec = collect_transition_state(
            exp07=exp07,
            exp09=exp09,
            mod=mod,
            args=args,
            features=features,
            pair=pair,
            seed=seed,
        )

        rec["trial"] = int(r["trial"])
        transition_records.append(rec)

        if len(transition_records) % 20 == 0:
            print(
                f"Collected transition states: "
                f"{len(transition_records)}/{len(train_hist)}"
            )

    transition_states = pd.DataFrame(
        transition_records
    )

    transition_states_path = (
        RESULTS
        / "experiment10_verified_transition_states.csv"
    )
    transition_states.to_csv(
        transition_states_path,
        index=False,
    )

    trans_errors = transition_states.loc[
        transition_states["run_ok"].eq(0)
    ].copy()

    print(
        f"Transition collection errors: "
        f"{len(trans_errors)}/{len(transition_states)}"
    )

    if len(trans_errors):
        print(
            trans_errors[
                [
                    "failure1",
                    "failure2",
                    "matched_seed",
                    "error",
                ]
            ]
            .head(20)
            .to_string(index=False)
        )
        raise RuntimeError(
            "Transition collection incomplete; "
            "not training adapted value model."
        )

    transition_rows = expand_transition_rows(
        transition_states,
        features,
    )

    if not EXP04_TRAIN.exists():
        raise FileNotFoundError(EXP04_TRAIN)

    exp04_raw = pd.read_csv(EXP04_TRAIN)

    exp04_rows, detected_action, detected_target = (
        normalize_exp04_training(
            exp04_raw,
            features,
        )
    )

    exp04_rows["source"] = "experiment04_primitive"

    combined = pd.concat(
        [
            exp04_rows,
            transition_rows[
                features
                + [
                    "recovery_skill",
                    "target",
                    "source",
                ]
            ],
        ],
        ignore_index=True,
    )

    combined_path = (
        DATA
        / "experiment10_combined_value_training_rows.csv"
    )
    combined.to_csv(
        combined_path,
        index=False,
    )

    adapted_value = train_value_model(
        combined,
        features,
        cli.seed,
    )

    joblib.dump(
        {
            "pipeline": adapted_value,
            "features": features,
            "candidate_actions": CANDIDATE_ACTIONS,
            "source": "Experiment 04 primitive + Experiment 10 verified transition states",
            "negative_definition": "ontology-derived counterfactual negatives",
            "exp04_action_col_detected": detected_action,
            "exp04_target_col_detected": detected_target,
        },
        ADAPTED_MODEL_PATH,
    )

    # ---------------------------
    # Primitive retention gate
    # ---------------------------
    replay, replay_scope = load_primitive_replay(
        features
    )

    replay_eval = evaluate_replay(
        original_pipeline=original_value,
        adapted_pipeline=adapted_value,
        replay=replay,
        features=features,
    )

    replay_path = (
        RESULTS
        / "experiment10_primitive_retention_replay.csv"
    )
    replay_eval.to_csv(
        replay_path,
        index=False,
    )

    original_retention = float(
        replay_eval["original_correct"].mean()
    )
    adapted_retention = float(
        replay_eval["adapted_correct"].mean()
    )

    retention_pass = int(
        adapted_retention
        >= cli.retention_threshold
    )

    print()
    print("PRIMITIVE RETENTION GATE")
    print(
        f"Replay scope:              {replay_scope}"
    )
    print(
        f"Replay states:             {len(replay_eval)}"
    )
    print(
        f"Original value accuracy:   {original_retention:.3f}"
    )
    print(
        f"Adapted value accuracy:    {adapted_retention:.3f}"
    )
    print(
        f"Required threshold:        {cli.retention_threshold:.3f}"
    )
    print(
        f"Retention gate:            "
        f"{'PASS' if retention_pass else 'FAIL'}"
    )

    if not retention_pass:
        print()
        print(
            "STOPPING: adapted model failed the primitive retention gate. "
            "The candidate is NOT promoted and held-out live comparison is "
            "not run."
        )
        return

    # ---------------------------
    # Held-out live comparison
    # ---------------------------
    selectors = [
        "oracle_order_search",
        "history_aware_original_value",
        "history_aware_adapted_value",
        "observation_only_search",
        "myopic_value_greedy",
    ]

    live_records = []

    for _, r in test_hist.iterrows():
        pair = (
            str(r["failure1"]),
            str(r["failure2"]),
        )
        seed = int(r["matched_seed"])

        for selector in selectors:
            result = run_live_test(
                exp07=exp07,
                exp08=exp08,
                exp09=exp09,
                mod=mod,
                args=args,
                pair=pair,
                seed=seed,
                selector=selector,
                history_model=history_model,
                hist_features=hist_features,
                original_value=original_value,
                adapted_value=adapted_value,
                features=features,
            )

            result["trial"] = int(
                r["trial"]
            )
            result["matched_seed"] = seed
            live_records.append(result)

    live = pd.DataFrame(live_records)
    live_summary = summarize_live(live)

    live_path = (
        RESULTS
        / "experiment10_live_adaptation_episodes.csv"
    )
    live_errors_path = (
        RESULTS
        / "experiment10_live_adaptation_errors.csv"
    )
    summary_path = (
        RESULTS
        / "experiment10_live_adaptation_summary.csv"
    )

    live.to_csv(
        live_path,
        index=False,
    )

    live_errors = live.loc[
        live["run_ok"].eq(0)
    ].copy()

    live_errors.to_csv(
        live_errors_path,
        index=False,
    )

    live_summary.to_csv(
        summary_path,
        index=False,
    )

    print()
    print("=" * 144)
    print("EXPERIMENT 10 LIVE TRANSITION-ADAPTATION SUMMARY")
    print("=" * 144)

    overall = live_summary.loc[
        live_summary["ordered_pair"].eq(
            "OVERALL"
        )
    ].copy()

    order = {
        name: i
        for i, name in enumerate(selectors)
    }

    overall["_order"] = overall[
        "selector"
    ].map(order)

    overall = (
        overall.sort_values(
            ["_order", "selector"]
        )
        .drop(columns="_order")
    )

    print(overall.to_string(index=False))

    print()
    print(
        f"Live backend errors: "
        f"{len(live_errors)}/{len(live)}"
    )

    print()
    print("HISTORY-AWARE ADAPTED VALUE BY ORDERED PAIR")

    hp = live_summary.loc[
        live_summary["selector"].eq(
            "history_aware_adapted_value"
        )
        & live_summary["ordered_pair"].ne(
            "OVERALL"
        )
    ]

    print(
        hp[
            [
                "ordered_pair",
                "n",
                "live_compound_success",
                "step1_clear_rate",
                "step2_clear_rate",
            ]
        ].to_string(index=False)
    )

    print()
    print("Saved:")
    for p in [
        transition_states_path,
        combined_path,
        ADAPTED_MODEL_PATH,
        replay_path,
        live_path,
        live_errors_path,
        summary_path,
    ]:
        print(f"  {p}")

    print()
    print(
        "Interpretation boundary: transition positives are execution-verified. "
        "Alternative-action negatives remain ontology-derived, as in "
        "Experiment 04. The adapted model should therefore be described as a "
        "learned recovery-value/compatibility model, not a fully empirical "
        "P(success | state, action)."
    )


if __name__ == "__main__":
    main()

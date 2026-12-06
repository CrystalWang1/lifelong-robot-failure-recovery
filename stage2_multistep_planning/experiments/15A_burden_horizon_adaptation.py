"""
Stage 2 Experiment 15A — Burden-Only Horizon Adaptation

Uses the successfully validated Experiment 14 v4 infrastructure.

Question:
Does fixing only the residual-burden model's inability to represent
3 remaining faults improve depth-3 learned-model search?

Frozen:
- transition model (Exp12)
- value model (Exp10)
- history representation
- search algorithm

Adapted:
- residual-burden model only

Run:
    py experiments\15A_burden_horizon_adaptation.py
"""

from __future__ import annotations
import argparse, importlib.util, os, subprocess, sys, time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"

EXP07_PATH = ROOT / "experiments" / "07_live_compound_execution.py"
EXP09_PATH = ROOT / "experiments" / "09_history_aware_search.py"
EXP14_PATH = ROOT / "experiments" / "14_horizon_failure_diagnostic_v4.py"

STAGE1_ROOT = ROOT.parent / "pybullet_failure_recover_mir250_ur5"

EXP12_TRANSITIONS = DATA / "experiment12_verified_transition_tuples.csv"
OUT_MODEL = MODELS / "stage2_residual_burden_model_exp15A.joblib"


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--train-trials-per-triple", type=int, default=5)
    p.add_argument("--test-trials-per-triple", type=int, default=5)
    p.add_argument("--train-seed", type=int, default=350027)
    p.add_argument("--test-seed", type=int, default=130027)
    p.add_argument("--model-seed", type=int, default=150027)
    p.add_argument("--gui", action="store_true")
    return p.parse_args()


def ensure_pybullet():
    try:
        import pybullet  # noqa
        return
    except Exception:
        pass
    py = STAGE1_ROOT / ".venv" / "Scripts" / "python.exe"
    if os.environ.get("EXP15A_REEXEC") == "1":
        raise RuntimeError("PyBullet unavailable after re-exec.")
    env = os.environ.copy()
    env["EXP15A_REEXEC"] = "1"
    print(f"Re-running under Stage1 Python:\n  {py}\n")
    r = subprocess.run(
        [str(py), str(Path(__file__).resolve()), *sys.argv[1:]],
        cwd=str(ROOT), env=env
    )
    raise SystemExit(r.returncode)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def reconstruct_exp12_burden_rows(M):
    if not EXP12_TRANSITIONS.exists():
        raise FileNotFoundError(EXP12_TRANSITIONS)

    df = pd.read_csv(EXP12_TRANSITIONS)
    if "run_ok" in df.columns:
        df = df[df["run_ok"].eq(1)].copy()

    rows = []
    for _, r in df.iterrows():
        ctx = {c: float(r[c]) for c in M["burden_ctx_cols"]}

        cur = {"source": "exp12_current", "remaining": int(r["remaining_before"]), **ctx}
        nxt = {"source": "exp12_next", "remaining": int(r["remaining_after"]), **ctx}

        for c in M["burden_state_cols"]:
            f = c[3:] if c.startswith("s__") else c
            cur[c] = float(r[f"s__{f}"])
            nxt[c] = float(r[f"sp__{f}"])

        rows += [cur, nxt]

    return pd.DataFrame(rows)


def collect_triple_burden_rows(e07, e09, e14, mod, stage1_args, M, triples, ntrials, base_seed):
    rows, errors = [], []

    for ti, triple in enumerate(triples):
        for trial in range(ntrials):
            seed = base_seed + ti * 10000 + trial
            e07.safe_disconnect()
            try:
                ep = e14.build_triple_episode(
                    e07, e09, mod, stage1_args, M["features"], triple, seed
                )
                ctx = ep["ctx"]
                estate = ep["episode_state"]
                history = ep["context"]

                states = [(3, ep["h3"])]

                for step, failure in enumerate(triple, start=1):
                    action = e07.FAILURE_TO_ACTION[failure]
                    result = e07.execute_credited_action(
                        mod, ctx, estate, action, stage1_args
                    )
                    if int(result["fault_cleared"]) != 1:
                        raise RuntimeError(f"Oracle training action failed: {action}")

                    obs = e07.observe_state(
                        mod, ctx, estate, M["features"], stage1_args
                    )
                    states.append((3-step, obs))

                for remaining, state in states:
                    row = {
                        "source": "verified_triple_train",
                        "failure1": triple[0],
                        "failure2": triple[1],
                        "failure3": triple[2],
                        "matched_seed": seed,
                        "trial": trial,
                        "remaining": remaining,
                    }
                    for c in M["burden_ctx_cols"]:
                        key = c[5:] if c.startswith("ctx__") else c
                        row[c] = float(history[key])
                    for c in M["burden_state_cols"]:
                        key = c[3:] if c.startswith("s__") else c
                        row[c] = float(state[key])
                    rows.append(row)

            except Exception as ex:
                errors.append({
                    "failure1": triple[0], "failure2": triple[1], "failure3": triple[2],
                    "matched_seed": seed, "trial": trial,
                    "error": f"{type(ex).__name__}: {ex}"
                })
            finally:
                e07.safe_disconnect()

    return pd.DataFrame(rows), pd.DataFrame(errors)


def train_burden(M, old_rows, new_rows, seed):
    from sklearn.ensemble import RandomForestRegressor

    train = pd.concat([old_rows, new_rows], ignore_index=True, sort=False)
    cols = M["burden_ctx_cols"] + M["burden_state_cols"]

    model = RandomForestRegressor(
        n_estimators=600,
        max_depth=12,
        min_samples_leaf=1,
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(train[cols], train["remaining"].astype(float))
    return model, train


def retention(M, original_model, adapted_model, old_rows):
    cols = M["burden_ctx_cols"] + M["burden_state_cols"]
    X = old_rows[cols]
    y = old_rows["remaining"].to_numpy(float)

    out = []
    for name, model in [("original_burden", original_model), ("adapted_burden", adapted_model)]:
        p = model.predict(X)
        out.append({
            "model": name,
            "n": len(y),
            "mae": float(np.mean(np.abs(p-y))),
            "rounded_accuracy": float(np.mean(np.rint(p).astype(int) == y.astype(int))),
        })
    return pd.DataFrame(out)


def heldout_burden_eval(e07, e09, e14, mod, stage1_args, M, adapted, triples, ntrials, base_seed):
    rows, errors = [], []

    for ti, triple in enumerate(triples):
        for trial in range(ntrials):
            seed = base_seed + ti*10000 + trial
            e07.safe_disconnect()
            try:
                ep = e14.build_triple_episode(
                    e07, e09, mod, stage1_args, M["features"], triple, seed
                )
                ctx, estate, history = ep["ctx"], ep["episode_state"], ep["context"]
                states = [(3, ep["h3"])]

                for step, failure in enumerate(triple, start=1):
                    action = e07.FAILURE_TO_ACTION[failure]
                    result = e07.execute_credited_action(
                        mod, ctx, estate, action, stage1_args
                    )
                    if int(result["fault_cleared"]) != 1:
                        raise RuntimeError(f"Oracle heldout action failed: {action}")
                    states.append((
                        3-step,
                        e07.observe_state(mod, ctx, estate, M["features"], stage1_args)
                    ))

                for remaining, state in states:
                    for name, bm in [("original_burden", M["burden"]), ("adapted_burden", adapted)]:
                        pb = e14.predict_burden(M, history, state) if name == "original_burden" else _predict_burden(M, bm, history, state)
                        rows.append({
                            "model": name,
                            "failure1": triple[0], "failure2": triple[1], "failure3": triple[2],
                            "matched_seed": seed, "trial": trial,
                            "true_remaining": remaining,
                            "predicted_burden": float(pb),
                            "abs_error": abs(float(pb)-remaining),
                        })
            except Exception as ex:
                errors.append({
                    "failure1": triple[0], "failure2": triple[1], "failure3": triple[2],
                    "matched_seed": seed, "trial": trial,
                    "error": f"{type(ex).__name__}: {ex}"
                })
            finally:
                e07.safe_disconnect()

    return pd.DataFrame(rows), pd.DataFrame(errors)


def _predict_burden(M, model, context, state):
    row = {}
    for c in M["burden_ctx_cols"]:
        key = c[5:] if c.startswith("ctx__") else c
        row[c] = float(context[key])
    for c in M["burden_state_cols"]:
        key = c[3:] if c.startswith("s__") else c
        row[c] = float(state[key])
    X = pd.DataFrame([row], columns=M["burden_ctx_cols"] + M["burden_state_cols"])
    return float(model.predict(X)[0])


def run_live(e07, e09, e14, mod, stage1_args, M, triple, seed, selector, burden_model):
    e07.safe_disconnect()
    t0 = time.perf_counter()
    try:
        ep = e14.build_triple_episode(
            e07, e09, mod, stage1_args, M["features"], triple, seed
        )

        if selector == "oracle_engineered_depth3":
            plan = [e07.FAILURE_TO_ACTION[f] for f in triple]
        else:
            M2 = dict(M)
            M2["burden"] = burden_model
            plan, _ = e14.learned_depth3_search(M2, ep["context"], ep["h3"])

        clears, selected = [], []
        for action in plan:
            res = e07.execute_credited_action(
                mod, ep["ctx"], ep["episode_state"], action, stage1_args
            )
            clears.append(int(res["fault_cleared"]))
            selected.append(action)

        return {
            "run_ok": 1, "error": "", "selector": selector,
            "failure1": triple[0], "failure2": triple[1], "failure3": triple[2],
            "selected_action1": selected[0], "selected_action2": selected[1], "selected_action3": selected[2],
            "step1_clear": clears[0], "step2_clear": clears[1], "step3_clear": clears[2],
            "live_triple_success": int(len(ep["episode_state"]["active_failures"]) == 0),
            "runtime_s": time.perf_counter()-t0,
        }
    except Exception as ex:
        return {
            "run_ok": 0, "error": f"{type(ex).__name__}: {ex}", "selector": selector,
            "failure1": triple[0], "failure2": triple[1], "failure3": triple[2],
            "step1_clear": np.nan, "step2_clear": np.nan, "step3_clear": np.nan,
            "live_triple_success": np.nan, "runtime_s": time.perf_counter()-t0,
        }
    finally:
        e07.safe_disconnect()


def summarize_live(df):
    good = df[df["run_ok"].eq(1)].copy()
    overall = good.groupby("selector").agg(
        n=("live_triple_success","size"),
        live_triple_success=("live_triple_success","mean"),
        step1_clear_rate=("step1_clear","mean"),
        step2_clear_rate=("step2_clear","mean"),
        step3_clear_rate=("step3_clear","mean"),
        mean_runtime_s=("runtime_s","mean"),
    ).reset_index()
    overall.insert(1, "ordered_triple", "OVERALL")

    good["ordered_triple"] = good["failure1"]+" -> "+good["failure2"]+" -> "+good["failure3"]
    pair = good.groupby(["selector","ordered_triple"]).agg(
        n=("live_triple_success","size"),
        live_triple_success=("live_triple_success","mean"),
        step1_clear_rate=("step1_clear","mean"),
        step2_clear_rate=("step2_clear","mean"),
        step3_clear_rate=("step3_clear","mean"),
        mean_runtime_s=("runtime_s","mean"),
    ).reset_index()
    return pd.concat([overall,pair], ignore_index=True)


def main():
    cli = args()
    ensure_pybullet()
    DATA.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    e07 = load(EXP07_PATH, "e07_exp15A")
    e09 = load(EXP09_PATH, "e09_exp15A")
    e14 = load(EXP14_PATH, "e14_exp15A")

    mod = e07.load_stage1_module()
    stage1_args = e07.stage1_args(mod, cli.gui)
    M = e14.load_models()
    triples = e14.triple_families()

    print("="*132)
    print("STAGE 2 — EXPERIMENT 15A: BURDEN-ONLY HORIZON ADAPTATION")
    print("="*132)
    print(f"Ordered triples: {len(triples)}")
    print(f"Training trials/triple: {cli.train_trials_per_triple}")
    print(f"Held-out trials/triple: {cli.test_trials_per_triple}")
    print("Only the burden model is retrained.\n")

    old_rows = reconstruct_exp12_burden_rows(M)
    new_rows, train_errors = collect_triple_burden_rows(
        e07,e09,e14,mod,stage1_args,M,triples,
        cli.train_trials_per_triple,cli.train_seed
    )

    if len(train_errors):
        print(train_errors.to_string(index=False))
        raise RuntimeError("Training collection errors occurred.")

    adapted, combined = train_burden(
        M, old_rows, new_rows, cli.model_seed
    )

    joblib.dump({
        "model": adapted,
        "features": M["features"],
        "context_columns": M["burden_ctx_cols"],
        "state_columns": M["burden_state_cols"],
        "target": "remaining_fault_count",
        "adaptation": "Exp12 burden rows + verified triple burden states",
    }, OUT_MODEL)

    new_rows.to_csv(DATA/"experiment15A_verified_triple_burden_states.csv", index=False)
    combined.to_csv(DATA/"experiment15A_combined_burden_training_rows.csv", index=False)

    ret = retention(M, M["burden"], adapted, old_rows)
    ret.to_csv(RESULTS/"experiment15A_burden_retention_summary.csv", index=False)

    hb, hb_err = heldout_burden_eval(
        e07,e09,e14,mod,stage1_args,M,adapted,triples,
        cli.test_trials_per_triple,cli.test_seed
    )
    if len(hb_err):
        print(hb_err.to_string(index=False))
        raise RuntimeError("Held-out burden diagnostic errors occurred.")

    hb.to_csv(RESULTS/"experiment15A_heldout_burden_predictions.csv", index=False)
    hbs = hb.groupby(["model","true_remaining"]).agg(
        n=("predicted_burden","size"),
        mean_predicted_burden=("predicted_burden","mean"),
        mean_abs_error=("abs_error","mean"),
    ).reset_index()
    hbs.to_csv(RESULTS/"experiment15A_heldout_burden_summary.csv", index=False)

    selectors = [
        ("oracle_engineered_depth3", None),
        ("learned_depth3_original_burden", M["burden"]),
        ("learned_depth3_adapted_burden", adapted),
    ]

    live = []
    total = len(triples)*cli.test_trials_per_triple*len(selectors)
    done = 0

    for ti,triple in enumerate(triples):
        for trial in range(cli.test_trials_per_triple):
            seed = cli.test_seed + ti*10000 + trial
            for selector,bm in selectors:
                row = run_live(
                    e07,e09,e14,mod,stage1_args,M,triple,seed,selector,bm
                )
                row["trial"] = trial
                row["matched_seed"] = seed
                live.append(row)
                done += 1
                if done % 30 == 0 or done == total:
                    print(f"Live held-out evaluation: {done}/{total}")

    live = pd.DataFrame(live)
    summary = summarize_live(live)

    live.to_csv(RESULTS/"experiment15A_live_depth3_episodes.csv", index=False)
    summary.to_csv(RESULTS/"experiment15A_live_depth3_summary.csv", index=False)
    errors = live[live["run_ok"].eq(0)].copy()
    errors.to_csv(RESULTS/"experiment15A_live_depth3_errors.csv", index=False)

    print("\n"+"="*132)
    print("EXPERIMENT 15A BURDEN-ONLY ADAPTATION SUMMARY")
    print("="*132)

    print("\n1) ORIGINAL-DISTRIBUTION BURDEN RETENTION")
    print(ret.to_string(index=False))

    print("\n2) HELD-OUT TRUE-STATE BURDEN PREDICTIONS")
    print(hbs.to_string(index=False))

    print("\n3) LIVE DEPTH-3 RECOVERY")
    overall = summary[summary["ordered_triple"].eq("OVERALL")].copy()
    order = {name:i for i,(name,_) in enumerate(selectors)}
    overall["_order"] = overall["selector"].map(order)
    overall = overall.sort_values("_order").drop(columns="_order")
    print(overall.to_string(index=False))

    print(f"\nLive backend errors: {len(errors)}/{len(live)}")

    print("\nADAPTED-BURDEN SEARCH BY ORDERED TRIPLE")
    x = summary[
        summary["selector"].eq("learned_depth3_adapted_burden")
        & summary["ordered_triple"].ne("OVERALL")
    ]
    print(x[[
        "ordered_triple","n","live_triple_success",
        "step1_clear_rate","step2_clear_rate","step3_clear_rate"
    ]].to_string(index=False))

    print("\nSaved model:")
    print(f"  {OUT_MODEL}")
    print("\nInterpretation boundary: only the residual-burden model changed. "
          "Any improvement over original-burden depth-3 search is therefore a "
          "targeted burden-horizon adaptation effect within the same controlled ontology.")


if __name__ == "__main__":
    main()

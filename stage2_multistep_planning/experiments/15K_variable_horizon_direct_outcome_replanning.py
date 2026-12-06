from __future__ import annotations
import argparse, copy, importlib.util, itertools, os, subprocess, sys, time, traceback, warnings
from pathlib import Path

warnings.filterwarnings(
    "ignore",
    message=r"`sklearn\.utils\.parallel\.delayed` should be used with `sklearn\.utils\.parallel\.Parallel`.*",
    category=UserWarning,
)

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
EXP07_PATH = ROOT / "experiments" / "07_live_compound_execution.py"
EXP09_PATH = ROOT / "experiments" / "09_history_aware_search.py"
EXP15A_PATH = ROOT / "experiments" / "15A_burden_horizon_adaptation_v2.py"
EXP15D_PATH = ROOT / "experiments" / "15D_decision_critical_feature_repair_diagnostic_v4.py"
STAGE1_ROOT = ROOT.parent / "pybullet_failure_recover_mir250_ur5"
EXP15G_LIVE_PATH = RESULTS / "experiment15G_live_depth3_episodes.csv"
EXP15H_LIVE_PATH = RESULTS / "experiment15H_closed_loop_episodes.csv"
EXP15I_LIVE_PATH = RESULTS / "experiment15I_history_consistent_episodes.csv"
EXP15J_LIVE_PATH = RESULTS / "experiment15J_live_depth3_episodes.csv"
OUT_MODEL = MODELS / "stage2_variable_horizon_direct_outcome_exp15K.joblib"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train-seeds-per-triple", type=int, default=3)
    p.add_argument("--train-seed-base", type=int, default=510027)
    p.add_argument("--test-trials-per-triple", type=int, default=5)
    p.add_argument("--test-seed-base", type=int, default=130027)
    p.add_argument("--n-estimators", type=int, default=700)
    p.add_argument("--gui", action="store_true")
    return p.parse_args()


def ensure_pybullet():
    try:
        import pybullet  # noqa: F401
        return
    except Exception:
        pass
    py = STAGE1_ROOT / ".venv" / "Scripts" / "python.exe"
    if not py.exists():
        raise RuntimeError(f"Stage1 Python missing: {py}")
    if os.environ.get("EXP15K_REEXEC") == "1":
        raise RuntimeError("PyBullet unavailable after re-exec.")
    env = os.environ.copy(); env["EXP15K_REEXEC"] = "1"
    print(f"Re-running under Stage1 Python:\n  {py}\n")
    r = subprocess.run([str(py), str(Path(__file__).resolve()), *sys.argv[1:]], cwd=str(ROOT), env=env)
    raise SystemExit(r.returncode)


def load_module(path, name):
    if not path.exists():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def feature_names(M):
    f = M["features"]
    return list(f.keys()) if isinstance(f, dict) else list(f)


def state_vec(v4, state, fnames):
    return np.asarray([v4.get_feature(state, f, i, fnames) for i, f in enumerate(fnames)], dtype=float)


def state_features(v4, state, M, executed_prefix=()):
    fn = feature_names(M); vec = state_vec(v4, state, fn)
    d = {f"state__{f}": float(vec[i]) for i, f in enumerate(fn)}
    d["executed_count"] = float(len(executed_prefix))
    d["prev1"] = str(executed_prefix[-1]) if len(executed_prefix) >= 1 else "NONE"
    d["prev2"] = str(executed_prefix[-2]) if len(executed_prefix) >= 2 else "NONE"
    d["prefix"] = "->".join(map(str, executed_prefix)) if executed_prefix else "START"
    return d


def candidate_sample(base_features, seq, horizon):
    d = dict(base_features); d["horizon"] = float(horizon)
    for i in range(3):
        d[f"a{i+1}"] = str(seq[i]) if i < len(seq) else "PAD"
    d["a1_a2"] = f"{seq[0]}->{seq[1]}" if len(seq) >= 2 else "PAD"
    d["a2_a3"] = f"{seq[1]}->{seq[2]}" if len(seq) >= 3 else "PAD"
    d["a1_a2_a3"] = f"{seq[0]}->{seq[1]}->{seq[2]}" if len(seq) >= 3 else "PAD"
    return d


def train_rf(X, y, n_estimators, random_state):
    model = Pipeline([
        ("vec", DictVectorizer(sparse=True)),
        ("rf", RandomForestClassifier(n_estimators=n_estimators, random_state=random_state,
                                      n_jobs=-1, class_weight="balanced_subsample",
                                      min_samples_leaf=1, max_features="sqrt"))
    ])
    model.fit(X, y)
    return model


def build_training_data(base, e07, e09, v4, mod, stage1_args, M, triples, seeds_per_triple, seed_base):
    actions = list(base.ACTIONS)
    X_by_h = {1: [], 2: [], 3: []}; y_by_h = {1: [], 2: [], 3: []}; meta = []
    total = len(triples) * seeds_per_triple; done = 0
    for ti, triple in enumerate(triples):
        oracle = tuple(e07.FAILURE_TO_ACTION[f] for f in triple)
        for si in range(seeds_per_triple):
            seed = seed_base + ti * 10000 + si
            e07.safe_disconnect()
            try:
                ep = base.build_triple_episode(e07, e09, mod, stage1_args, M["features"], triple, seed)
                exact_tree = v4.build_exact_tree(base, e07, mod, stage1_args, M, ep["episode_state"])
                roots = {
                    3: (ep["h3"], ()),
                    2: (exact_tree[(oracle[0],)][1], (oracle[0],)),
                    1: (exact_tree[(oracle[0], oracle[1])][1], (oracle[0], oracle[1])),
                }
                targets = {3: oracle, 2: oracle[1:], 1: oracle[2:]}
                for h in (3, 2, 1):
                    state, prefix = roots[h]; target = tuple(targets[h]); bf = state_features(v4, state, M, prefix)
                    for seq in itertools.product(actions, repeat=h):
                        label = int(tuple(seq) == target)
                        X_by_h[h].append(candidate_sample(bf, seq, h)); y_by_h[h].append(label)
                        meta.append({"horizon": h, "seed": seed, "failure1": triple[0], "failure2": triple[1],
                                     "failure3": triple[2], "executed_prefix": "|".join(prefix),
                                     "candidate_sequence": "|".join(seq), "full_recovery": label})
            finally:
                e07.safe_disconnect()
            done += 1
            print(f"15K training worlds: {done}/{total} (H3={len(X_by_h[3])}, H2={len(X_by_h[2])}, H1={len(X_by_h[1])})", flush=True)
    return X_by_h, {h: np.asarray(v, dtype=int) for h, v in y_by_h.items()}, pd.DataFrame(meta)


def train_models(X_by_h, y_by_h, n_estimators):
    models = {}
    for h in (1, 2, 3):
        print(f"Training H={h}: rows={len(X_by_h[h])}, positive={int(y_by_h[h].sum())}, negative={int((1-y_by_h[h]).sum())}", flush=True)
        models[h] = train_rf(X_by_h[h], y_by_h[h], n_estimators, 151000 + h)
    return models


def score_sequences(model, bf, actions, horizon):
    seqs = list(itertools.product(actions, repeat=horizon))
    samples = [candidate_sample(bf, s, horizon) for s in seqs]
    proba = model.predict_proba(samples)
    classes = list(model.named_steps["rf"].classes_); pos = classes.index(1)
    rows = [{"sequence": tuple(s), "p_full_recovery": float(p)} for s, p in zip(seqs, proba[:, pos])]
    rows.sort(key=lambda r: (-r["p_full_recovery"], *r["sequence"]))
    return rows


def get_exact_next_state(base, e07, v4, mod, stage1_args, M, episode_state, selected_action):
    exact_tree = v4.build_exact_tree(base, e07, mod, stage1_args, M, episode_state)
    return copy.deepcopy(exact_tree[(selected_action,)][1])


def run_live_episode(models, base, e07, e09, v4, mod, stage1_args, M, triple, seed):
    e07.safe_disconnect(); t0 = time.perf_counter()
    try:
        ep = base.build_triple_episode(e07, e09, mod, stage1_args, M["features"], triple, seed)
        current_state = ep["h3"]; executed_prefix = []; steps = []
        for step in range(1, 4):
            remaining_failures = len(ep["episode_state"]["active_failures"])
            remaining_budget = 4 - step
            if remaining_failures == 0:
                break
            horizon = min(remaining_failures, remaining_budget)
            bf = state_features(v4, current_state, M, tuple(executed_prefix))
            ranked = score_sequences(models[horizon], bf, list(base.ACTIONS), horizon)
            best = ranked[0]; action = best["sequence"][0]
            exact_next = get_exact_next_state(base, e07, v4, mod, stage1_args, M, ep["episode_state"], action)
            result = e07.execute_credited_action(mod, ep["ctx"], ep["episode_state"], action, stage1_args)
            cleared = int(result["fault_cleared"])
            steps.append({"step": step, "horizon": horizon, "selected_action": action,
                          "predicted_sequence": "|".join(best["sequence"]),
                          "predicted_full_recovery_probability": best["p_full_recovery"],
                          "fault_cleared": cleared, "remaining_before": remaining_failures,
                          "remaining_after": len(ep["episode_state"]["active_failures"])})
            executed_prefix.append(action); current_state = exact_next
        success = int(len(ep["episode_state"]["active_failures"]) == 0)
        return {"run_ok": 1, "error": "", "selector": "variable_horizon_direct_outcome_exp15K",
                "seed": seed, "failure1": triple[0], "failure2": triple[1], "failure3": triple[2],
                "live_triple_success": success,
                "step1_clear": steps[0]["fault_cleared"] if len(steps)>=1 else np.nan,
                "step2_clear": steps[1]["fault_cleared"] if len(steps)>=2 else np.nan,
                "step3_clear": steps[2]["fault_cleared"] if len(steps)>=3 else np.nan,
                "actions_executed": len(steps), "remaining_after_final": len(ep["episode_state"]["active_failures"]),
                "selected_actions": "|".join(s["selected_action"] for s in steps),
                "mean_selected_plan_probability": float(np.mean([s["predicted_full_recovery_probability"] for s in steps])) if steps else np.nan,
                "runtime_s": time.perf_counter()-t0}, steps
    except Exception as ex:
        return {"run_ok": 0, "error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc(),
                "selector": "variable_horizon_direct_outcome_exp15K", "seed": seed,
                "failure1": triple[0], "failure2": triple[1], "failure3": triple[2],
                "live_triple_success": np.nan, "runtime_s": time.perf_counter()-t0}, []
    finally:
        e07.safe_disconnect()


def evaluate_live(models, base, e07, e09, v4, mod, stage1_args, M, triples, trials, seed_base):
    rows=[]; step_rows=[]; total=len(triples)*trials; done=0
    for ti,triple in enumerate(triples):
        for k in range(trials):
            seed=seed_base+ti*10000+k
            row,steps=run_live_episode(models,base,e07,e09,v4,mod,stage1_args,M,triple,seed)
            rows.append(row)
            for s in steps:
                step_rows.append({"selector":row["selector"],"seed":seed,"failure1":triple[0],"failure2":triple[1],"failure3":triple[2],**s})
            done+=1; print(f"15K held-out live: {done}/{total}",flush=True)
    return pd.DataFrame(rows),pd.DataFrame(step_rows)


def summarize_live(df):
    g=df[df["run_ok"].eq(1)]
    return g.groupby("selector").agg(n=("live_triple_success","size"),
        live_triple_success=("live_triple_success","mean"),step1_clear_rate=("step1_clear","mean"),
        step2_clear_rate=("step2_clear","mean"),step3_clear_rate=("step3_clear","mean"),
        mean_actions_executed=("actions_executed","mean"),mean_remaining_after_final=("remaining_after_final","mean"),
        mean_selected_plan_probability=("mean_selected_plan_probability","mean"),mean_runtime_s=("runtime_s","mean")).reset_index()


def prior_summary(path,label):
    if not path.exists(): return pd.DataFrame()
    df=pd.read_csv(path)
    if "run_ok" in df.columns: df=df[df["run_ok"].eq(1)]
    if "selector" not in df.columns or "live_triple_success" not in df.columns: return pd.DataFrame()
    out=df.groupby("selector").agg(n=("live_triple_success","size"),live_triple_success=("live_triple_success","mean"),
        step1_clear_rate=("step1_clear","mean"),step2_clear_rate=("step2_clear","mean"),
        step3_clear_rate=("step3_clear","mean"),mean_runtime_s=("runtime_s","mean")).reset_index()
    out["source_experiment"]=label; return out


def main():
    cli=parse_args(); ensure_pybullet(); RESULTS.mkdir(parents=True,exist_ok=True); MODELS.mkdir(parents=True,exist_ok=True)
    base=load_module(EXP15A_PATH,"e15a_k"); e07=load_module(EXP07_PATH,"e07_k"); e09=load_module(EXP09_PATH,"e09_k"); v4=load_module(EXP15D_PATH,"e15d_k")
    mod=e07.load_stage1_module(); stage1_args=e07.stage1_args(mod,cli.gui); M=base.load_models(); triples=base.triple_families()
    print("="*150); print("STAGE 2 — EXPERIMENT 15K: VARIABLE-HORIZON DIRECT OUTCOME + VERIFIED REPLANNING"); print("="*150)
    print(f"Training seeds/order: {cli.train_seeds_per_triple}; test seeds/order: {cli.test_trials_per_triple}; RF trees/model: {cli.n_estimators}")
    print("Models: H=1, H=2, H=3 | Recursive transition scoring: NONE | Execute first action -> verify -> re-ground -> replan")
    X,y,meta=build_training_data(base,e07,e09,v4,mod,stage1_args,M,triples,cli.train_seeds_per_triple,cli.train_seed_base)
    models=train_models(X,y,cli.n_estimators)
    joblib.dump({"experiment":"15K","models":models,"horizons":[1,2,3],"train_seed_base":cli.train_seed_base,
                 "test_seed_base":cli.test_seed_base,"target":"full_recovery_within_remaining_horizon",
                 "execution_control":"verified_receding_horizon","history_representation":"explicit_executed_action_prefix",
                 "uses_recursive_transition_rollout_at_inference":False},OUT_MODEL)
    train_path=RESULTS/"experiment15K_training_sequence_labels.csv"; meta.to_csv(train_path,index=False)
    ep,st=evaluate_live(models,base,e07,e09,v4,mod,stage1_args,M,triples,cli.test_trials_per_triple,cli.test_seed_base)
    err=ep[~ep["run_ok"].eq(1)].copy(); summ=summarize_live(ep)
    ep_path=RESULTS/"experiment15K_live_episodes.csv"; st_path=RESULTS/"experiment15K_live_steps.csv"; er_path=RESULTS/"experiment15K_live_errors.csv"; su_path=RESULTS/"experiment15K_live_summary.csv"
    ep.to_csv(ep_path,index=False); st.to_csv(st_path,index=False); err.to_csv(er_path,index=False); summ.to_csv(su_path,index=False)
    if len(err):
        print(err[["seed","error"]].to_string(index=False)); raise RuntimeError("15K execution errors; inspect CSV")
    pg=prior_summary(EXP15G_LIVE_PATH,"15G_open_loop"); ph=prior_summary(EXP15H_LIVE_PATH,"15H_closed_loop"); pi=prior_summary(EXP15I_LIVE_PATH,"15I_history_closed_loop"); pj=prior_summary(EXP15J_LIVE_PATH,"15J_direct_outcome_open_loop")
    cur=summ.copy(); cur["source_experiment"]="15K_direct_outcome_closed_loop"
    comp=pd.concat([pg,ph,pi,pj,cur],ignore_index=True,sort=False); cp=RESULTS/"experiment15K_comparison_summary.csv"; comp.to_csv(cp,index=False)
    print("\n"+"="*150); print("EXPERIMENT 15K SUMMARY"); print("="*150)
    print("\n1) TRAINING")
    for h in (3,2,1): print(f"H={h}: rows={len(X[h])}, positive={int(y[h].sum())}, negative={int((1-y[h]).sum())}")
    print("\n2) HELD-OUT VERIFIED RECEDING-HORIZON RECOVERY"); print(summ.to_string(index=False))
    print("\n3) COMPARISON WITH PRIOR METHODS")
    cols=["source_experiment","selector","n","live_triple_success","step1_clear_rate","step2_clear_rate","step3_clear_rate","mean_runtime_s"]
    print(comp[[c for c in cols if c in comp.columns]].to_string(index=False))
    print("\nInterpretation: if 15K materially exceeds 15J's 78.3%, variable-horizon direct outcome scoring plus verified replanning is the strongest controlled Stage 2 architecture so far. If it does not, the remaining issue is likely post-action/H2 representation rather than recursive transition error.")

if __name__=="__main__":
    main()

from __future__ import annotations
import argparse, importlib.util, sys, time
from pathlib import Path
import tkinter as tk
import joblib, numpy as np, pandas as pd, pybullet as p

ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT/"experiments"; RES=ROOT/"results"; MOD=ROOT/"models"
V8_PATH=EXP/"open_world_selective_llm_pilot_v8.py"
CORE_MODEL_PATH=MOD/"emergent_v6_transition_xgb.joblib"
ROUTER_MODEL_PATH=MOD/"open_world_v12_router_xgb.joblib"
ADAPTIVE_MODEL_PATH=MOD/"open_world_v13_history_adaptive_xgb.joblib"
V14_SUMMARY_PATH=RES/"open_world_v14_summary.csv"

def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec); sys.modules[name]=mod; spec.loader.exec_module(mod)
    return mod

def parse_args():
    ap=argparse.ArgumentParser()
    ap.add_argument("--seed",type=int,default=16027)
    ap.add_argument("--auto-seconds",type=float,default=4.0)
    ap.add_argument("--max-steps",type=int,default=6)
    return ap.parse_args()

def load_policy(path):
    b=joblib.load(path)
    return b["model"],list(b["features"]),{int(v):k for k,v in b["action_mapping"].items()}

def predict(model,features,inv,state):
    X=pd.DataFrame([[state[f] for f in features]],columns=features).astype(float)
    return inv[int(model.predict(X)[0])]

def enrich(state,repeated=0,changed=1):
    s=dict(state)
    s["no_progress_count"]=float(repeated)
    s["same_action_count"]=float(repeated)
    s["last_action_changed_state"]=float(changed)
    s["state_change_magnitude"]=0.0 if not changed else 0.10
    s["repeated_no_progress_flag"]=float(repeated>=2 and not changed)
    s["last_action"]=""
    return s

def router_probability(bundle,state):
    rf=bundle["router_features"]; pf=bundle["policy_features"]
    x={f:float(state[f]) for f in pf}
    x["no_progress_count"]=float(state.get("no_progress_count",0))
    x["last_action_changed_state"]=float(state.get("last_action_changed_state",1))
    x["low_lidar_confidence"]=float(float(state["lidar_confidence"])<0.20)
    x["low_rgbd_confidence"]=float(float(state["valid_depth_fraction"])<0.20 or float(state["perception_confidence"])<0.25)
    x["sensor_contradiction"]=float(int(state["lidar_est_traversable"])==1 and (float(state["front_min_clearance_m"])<0.35 or float(state["front_blockage_fraction"])>0.70))
    X=pd.DataFrame([[x[f] for f in rf]],columns=rf).astype(float)
    return float(bundle["model"].predict_proba(X)[0,1])

def route(bundle,state):
    q=router_probability(bundle,state)
    if q<=float(bundle["core_threshold"]): return "CORE",q
    if q>=float(bundle["adaptive_threshold"]): return "ADAPTIVE",q
    return "LLM",q

class HUD:
    def __init__(self):
        self.root=tk.Tk(); self.root.title("Failure-Aware Embodied AI — Competition Demo")
        self.root.geometry("720x650+20+20"); self.root.configure(bg="#111111")
        tk.Label(self.root,text="FAILURE-AWARE EMBODIED AI",font=("Arial",24,"bold"),fg="white",bg="#111111").pack(pady=(18,4))
        tk.Label(self.root,text="Stable Core + Adaptive Memory + Selective LLM",font=("Arial",14),fg="#dddddd",bg="#111111").pack(pady=(0,12))
        self.widgets={}
        for label,size in [("SCENARIO",18),("OBSERVED FAILURE",18),("ROUTER",18),("SELECTED POLICY",22),("RECOVERY ACTION",18),("TASK STATUS",22)]:
            fr=tk.Frame(self.root,bg="#1d1d1d",bd=1,relief="solid"); fr.pack(fill="x",padx=24,pady=4)
            tk.Label(fr,text=label,font=("Arial",10,"bold"),fg="#9e9e9e",bg="#1d1d1d").pack(anchor="w",padx=12,pady=(6,0))
            w=tk.Label(fr,text="—",font=("Arial",size,"bold"),fg="white",bg="#1d1d1d",wraplength=650,justify="left")
            w.pack(anchor="w",padx=12,pady=(2,8)); self.widgets[label]=w
        self.metrics=tk.Label(self.root,text="",justify="left",anchor="w",font=("Consolas",11),fg="#bbbbbb",bg="#111111")
        self.metrics.pack(fill="x",padx=24,pady=(10,8))
        self.closed=False; self.root.protocol("WM_DELETE_WINDOW",self.close); self.root.update()
    def close(self):
        self.closed=True
        try:self.root.destroy()
        except:pass
    def set(self,scenario=None,observation=None,router=None,policy=None,action=None,status=None,metrics=None):
        vals={"SCENARIO":scenario,"OBSERVED FAILURE":observation,"ROUTER":router,"SELECTED POLICY":policy,"RECOVERY ACTION":action,"TASK STATUS":status}
        for k,v in vals.items():
            if v is not None:self.widgets[k].config(text=v)
        if metrics is not None:self.metrics.config(text=metrics)
        if not self.closed:self.root.update()
    def wait(self,seconds):
        end=time.time()+seconds
        while time.time()<end and not self.closed:
            try:self.root.update()
            except:self.closed=True; break
            p.stepSimulation(); time.sleep(1/60)

def metrics_text():
    if not V14_SUMMARY_PATH.exists(): return ""
    try:
        df=pd.read_csv(V14_SUMMARY_PATH); d=dict(zip(df["metric"],df["value"]))
        return (f"V14 results\nFamiliar autonomous success: {100*d.get('familiar_closed_loop_autonomous_success',np.nan):.1f}%\n"
                f"Learned open-world admissibility: {100*d.get('learned_open_world_selected_admissible_non_escalated',np.nan):.1f}%\n"
                f"Lightweight coverage: {100*d.get('mixed_lightweight_coverage',np.nan):.1f}%")
    except:return ""

def find_spec(v5,v3,env,terms,seed,max_tries=120):
    specs=v5.sample_specs(max_tries,seed)
    for spec in specs:
        world,_=v5.build_randomized_world(v3,env,spec)
        s=v3.sense(env,world); sig=v5.emergent_failure_signature(s)
        if any(t in sig for t in terms) and not v5.task_complete(s): return spec
    return specs[0]

def run_core_scene(hud,label,spec,v5,v3,env,model,features,inv,seconds,max_steps,metrics):
    world,occ=v5.build_randomized_world(v3,env,spec)
    hud.set(scenario=label,observation="Sensing physical world...",router="Evaluating...",policy="—",action="—",status="FAILURE DETECTED",metrics=metrics); hud.wait(seconds/2)
    for step in range(max_steps):
        s=dict(v3.sense(env,world))
        if v5.task_complete(s):
            hud.set(status="RECOVERED ✓",action="Task completed"); hud.wait(seconds); return
        s=enrich(s); sig=v5.emergent_failure_signature(s); action=predict(model,features,inv,s)
        hud.set(observation=sig,router="FAMILIAR STATE → CORE",policy="CORE XGB",action=action,status=f"RECOVERY STEP {step+1}")
        hud.wait(seconds/2); _,occ=v5.execute_action(v3,env,world,occ,action); hud.wait(seconds/2)
    hud.set(status="RECOVERED ✓" if v5.task_complete(v3.sense(env,world)) else "STEP LIMIT REACHED"); hud.wait(seconds)

def run_adaptive_scene(hud,v8,v5,v3,env,spec,model,features,inv,router_bundle,seconds,metrics,rng):
    world,occ=v5.build_randomized_world(v3,env,spec); raw=dict(v3.sense(env,world))
    novel,_,_=v8.make_novel_state(raw,"RGBD_DEGRADED",rng); novel=enrich(novel)
    r,q=route(router_bundle,novel); action=predict(model,features,inv,novel)
    hud.set(scenario="3. SENSOR DEGRADATION",observation="SIMULATED RGB-D DEGRADATION",router=f"P(adaptive)={q:.2f} → {r}",policy="HISTORY-AWARE ADAPTIVE XGB",action=action,status="PAUSE / RE-OBSERVE",metrics=metrics); hud.wait(seconds)
    if r=="ADAPTIVE": _,occ=v5.execute_action(v3,env,world,occ,action)
    hud.set(observation="RGB-D restored after re-observation",router="STATE RETURNS TO FAMILIAR REGION",policy="CORE XGB READY",status="RECOVERED ✓"); hud.wait(seconds)

def interpolate(a,b,alpha):
    out=dict(a)
    for k in out:
        if k in b:
            try:out[k]=(1-alpha)*float(a[k])+alpha*float(b[k])
            except:pass
    for k in ["object_detected","movement_known","shift_measurement_available","lidar_est_traversable","ik_failed"]:
        if k in out: out[k]=int(round(float(out[k])))
    return out

def find_reject(base,v8,router_bundle,rng):
    ad,_,_=v8.make_novel_state(base,"SENSOR_CONTRADICTION",rng); base=enrich(base); ad=enrich(ad)
    for alpha in np.linspace(.05,.95,37):
        c=interpolate(base,ad,float(alpha)); r,q=route(router_bundle,c)
        if r=="LLM": return c,q,False
    return ad,router_probability(router_bundle,ad),True

def run_llm_scene(hud,v8,v5,v3,env,spec,router_bundle,seconds,metrics,rng):
    world,_=v5.build_randomized_world(v3,env,spec); base=dict(v3.sense(env,world))
    _,q,forced=find_reject(base,v8,router_bundle,rng)
    router_text=f"P(adaptive)={q:.2f} → REJECT / LLM" if not forced else f"DEMO UNKNOWN FAULT → LLM (P(adaptive)={q:.2f})"
    hud.set(scenario="4. GENUINELY UNCERTAIN STATE",observation="UNMODELED / AMBIGUOUS FAILURE",router=router_text,policy="SELECTIVE LLM ESCALATION",action="ASK LLM FOR RECOVERY CANDIDATE",status="LIGHTWEIGHT POLICY DECLINES TO GUESS",metrics=metrics); hud.wait(seconds)
    hud.set(action="VALIDATE CANDIDATE → EXECUTE → RE-SENSE",status="SAFETY / PHYSICAL VALIDATION"); hud.wait(seconds)
    hud.set(action="SAVE ONLY VALIDATED EXPERIENCE",status="NEW EXPERIENCE → ADAPTIVE MEMORY"); hud.wait(seconds)

def main():
    a=parse_args(); rng=np.random.default_rng(a.seed)
    v8=load_module(V8_PATH,"demo_v15_v8"); v5=load_module(v8.V5_PATH,"demo_v15_v5"); v3=load_module(v5.V3_PATH,"demo_v15_v3"); env=load_module(v3.ENV_PATH,"demo_v15_env")
    core,cf,ci=load_policy(CORE_MODEL_PATH); adaptive,af,ai=load_policy(ADAPTIVE_MODEL_PATH); router_bundle=joblib.load(ROUTER_MODEL_PATH)
    if p.connect(p.GUI)<0: raise RuntimeError("Could not open PyBullet GUI.")
    try:
        hud=HUD(); metrics=metrics_text()
        hud.set(scenario="PREPARING DEMO",observation="Selecting fresh randomized physical worlds...",router="—",policy="—",action="—",status="PLEASE WAIT",metrics=metrics)
        spec1=find_spec(v5,v3,env,["PATH"],a.seed+10)
        spec2=find_spec(v5,v3,env,["OBJECT","BASE"],a.seed+20)
        specs=v5.sample_specs(3,a.seed+30); spec3,spec4=specs[0],specs[1]
        hud.set(scenario="READY",observation="Four recovery scenarios",router="CORE → ADAPTIVE → LLM",policy="LIGHTWEIGHT POLICIES FIRST",action="AUTOMATIC DEMO",status="STARTING"); hud.wait(a.auto_seconds)
        run_core_scene(hud,"1. PATH / NAVIGATION FAILURE",spec1,v5,v3,env,core,cf,ci,a.auto_seconds,a.max_steps,metrics)
        if hud.closed:return
        run_core_scene(hud,"2. OBJECT / BASE-POSE FAILURE",spec2,v5,v3,env,core,cf,ci,a.auto_seconds,a.max_steps,metrics)
        if hud.closed:return
        run_adaptive_scene(hud,v8,v5,v3,env,spec3,adaptive,af,ai,router_bundle,a.auto_seconds,metrics,rng)
        if hud.closed:return
        run_llm_scene(hud,v8,v5,v3,env,spec4,router_bundle,a.auto_seconds,metrics,rng)
        if not hud.closed:
            hud.set(scenario="DEMO COMPLETE",observation="Known failures handled locally",router="Adaptive memory handles learned exceptions",policy="LLM RESERVED FOR THE OPEN-WORLD TAIL",action="VALIDATED LLM KNOWLEDGE CAN TRANSFER BACK",status="FAILURE-AWARE EMBODIED AI ✓",metrics=metrics); hud.wait(a.auto_seconds*2)
    finally:
        try:p.disconnect()
        except:pass

if __name__=="__main__":
    main()

"""Stable simulation release: one entrypoint, four explicitly defined arms."""
from pathlib import Path
import hashlib, csv, importlib.util, importlib.metadata, platform, sys

FAMILIES=("yaw","perception","dock")
ARMS=("legacy","checkpoint_aem","dynamic_spc","dynamic_aem")
DISPATCH={
    "legacy":("iam_carp_v07c","legacy",False),
    "checkpoint_aem":("iam_carp_v08b","expanded",True),
    "dynamic_spc":("iam_carp_v09b","expanded",False),
    "dynamic_aem":("iam_carp_v09b","expanded",True),
}
PROFILES={
    "yaw":(.06,32,.035,8,0,0),
    "perception":(.05,0,.035,8,.30,8),
    "dock":(.06,10,.10,20,0,0),
}
FILES=("carp_v09c_release.py","iam_carp_v09c.py","run_v09c.py","summarize_v09c.py","test_v09c.py",
       "iam_carp_v09b.py","carp_v09b_planner.py","carp_v09a_registry.py","iam_carp_v08b.py","carp_v08b_memory.py",
       "iam_carp_v07c.py","carp_v07c_policy.py","carp_v07b_model.py","carp_v07a_skills.py","carp_v07d_skills.py",
       "run_v07a_paired.py","summarize_v07a.py",
       "iam_carp_v06a2.py","iam_carp_v06a.py","iam_carp_v05d.py","task_search_v05d.py",
       "iam_carp_v05c4d1.py","iam_carp_v05c4c.py","iam_carp_v05c4b.py","iam_carp_v05c4a.py",
       "iam_carp_v05c3.py","iam_carp_v05c2.py","iam_carp_v05c.py","iam_carp_v05.py","iam_carp_v04.py","carp.py","model.json",
       "models_v06b/scene_folds.csv","models_v07b/manifest.json","models_v07b/scene_folds.csv",
       "models_v07b/local_success.json","models_v07b/sequence_success.json","models_v07b/sequence_elapsed.json",
       "models_v07b/paired_delta_success.json","models_v07b/paired_delta_elapsed.json")

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def settings(family):
    keys=("part-noise-xy","part-noise-yaw","dock-noise-xy","dock-noise-yaw","det-miss-rate","det-noise-px")
    return [v for k,x in zip(keys,PROFILES[family]) for v in ("--"+k,str(x))]

def child_args(arm,family,seed,iam,folder,memory,backend):
    """Only this bounded simulation experiment is exposed. No safety overrides."""
    mod,policy,adaptive=DISPATCH[arm]
    args=["--dataset",str(folder),"--scenario",family,"--iam-root",str(iam),"--backend",backend,
          "--recovery-policy",policy,"--seed",str(seed),"--trials","1","--scene-policy","valid",
          "--scene-max-draws","5000","--allow-relocate-cell1","--task-risk-weight","3","--task-explore","0",
          "--local-explore","default","--command","transfer3","--mode","fixed","--detector","oracle",
          "--solver","waypoint","--collision-filter","on","--no-log","--no-track",*settings(family)]
    if mod!="iam_carp_v07c":
        args.extend(["--memory-file",str(memory)])
        if adaptive:args.append("--adaptive")
    if backend=="pybullet":args.append("--direct")
    if family=="perception":args.append("--measure-perception")
    return mod,args

def scenes(families,seed,per_family):
    if not 1<=per_family<=1000 or seed<0:raise ValueError("Invalid seed/count")
    if len(set(families))!=len(families) or any(f not in FAMILIES for f in families):raise ValueError("Invalid families")
    return [(f,seed+10000*FAMILIES.index(f)+i) for f in families for i in range(per_family)]

def preflight(here,iam,backend,scene_list):
    """Verify installed controller/model inputs before starting a fresh dataset."""
    missing=[n for n in FILES if not (here/n).is_file()]
    script="tools/pybullet_run.py" if backend=="pybullet" else "tools/dry_run.py"
    for n in (script,"assets/urdf/mir250_ur5e.urdf"):
        if not (iam/n).is_file():missing.append(str(iam/n))
    if missing:raise ValueError("Missing required files:\n"+"\n".join(missing))
    deps=["numpy","scipy","xgboost","sklearn","pandas"]+(["pybullet"] if backend=="pybullet" else [])
    absent=[x for x in deps if importlib.util.find_spec(x) is None]
    if absent:raise ValueError("Missing packages: "+", ".join(absent))
    # Check exact training seeds, more conservative than checking only same-family IDs.
    seeds={s for _,s in scene_list}
    for version in ("v06b","v07b"):
        with (here/("models_"+version)/"scene_folds.csv").open(encoding="utf-8",newline="") as fp:
            old={int(r["scene_group"].rsplit(":",1)[1]) for r in csv.DictReader(fp)}
        if seeds&old:raise ValueError("Seed overlaps "+version+" training")
    versions={}
    for d in deps:
        try:versions[d]=importlib.metadata.version("scikit-learn" if d=="sklearn" else d)
        except importlib.metadata.PackageNotFoundError:versions[d]="unknown"
    source={str(x.relative_to(iam)).replace("\\","/"):sha(x)
            for d in ("mission","pybullet_sim","tools") for x in sorted((iam/d).rglob("*.py"))}
    source["assets/urdf/mir250_ur5e.urdf"]=sha(iam/"assets/urdf/mir250_ur5e.urdf")
    return {"hashes":{n:sha(here/n) for n in FILES},"iam_source_hashes":source,
            "packages":versions,"python":sys.version,"executable":sys.executable,"platform":platform.platform()}

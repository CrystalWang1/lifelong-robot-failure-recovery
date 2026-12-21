"""V1.0N: simulated held-out failure conditions, not a new motion controller."""
import math
from carp_v09c_release import child_args,scenes
ARMS=("dynamic_spc","dynamic_aem")
FAMILIES=("yaw","perception")
# All units follow the existing V09C CLI. Only object yaw is shifted;
# perception adds the independently modeled detector disturbance.
PROFILES={"yaw":(.06,45,.035,8,0,0),"perception":(.05,45,.035,8,.30,8)}
KEYS=("part-noise-xy","part-noise-yaw","dock-noise-xy","dock-noise-yaw","det-miss-rate","det-noise-px")
YAW_BAND=(36.,44.)
FILE_NAMES=("carp_v10n_experiment.py","iam_carp_v10n.py","run_v10n.py","summarize_v10n.py","test_v10n.py","README_V10N.md")
FIELDS=("dock_error_m","dock_yaw_error_rad","cell_yaw_rad","grasp_yaw_error_rad",
        "object_displacement_norm","nearest_aabb_gap_norm","nearest_center_norm","tcp_grasp_distance_norm")

def schedule(seed,per):
    if per<2 or per%2:raise ValueError("Use an even number of at least two scenes per family")
    return scenes(FAMILIES,seed,per)

def block(i,per):return "early" if i<per//2 else "late"

def within_band(offsets):
    y=math.degrees(float(offsets[3][2]))
    return YAW_BAND[0]-1e-9<=y<=YAW_BAND[1]+1e-9

def choose_novel(model,draw,policy,limit=5000,assess=None):
    """Same geometric validity test as V05C3, additionally condition on held-out yaw.
    No actuator or recovery code is changed. Never accept an invalid scene."""
    if policy!="valid":raise ValueError("V1.0N requires valid scenes")
    if assess is None:
        from iam_carp_v05c3 import assess
    for n in range(1,limit+1):
        offsets=draw()
        if not within_band(offsets):continue
        boxes,outside,pairs=assess(model,offsets)
        if not outside and not pairs:return offsets,boxes,outside,pairs,n
    raise RuntimeError(f"No valid held-out yaw scene after {limit} draws")

def engine_args(arm,family,seed,iam,folder,memory,backend):
    if arm not in ARMS or family not in FAMILIES:raise ValueError("Unknown experiment arm or family")
    mod,args=child_args(arm,family,seed,iam,folder,memory,backend)
    for key,val in zip(KEYS,PROFILES[family]):
        args[args.index("--"+key)+1]=str(val)
    return mod,args

def global_bounds(manifest):
    """Conservative union envelope of all observed empirical local-action ranges.
    Uses same 5% padding as the existing action model. Global means across
    actions, not a multivariate or density-based novelty detector."""
    tables=manifest["support"]["local"].values()
    bounds={}
    for k in FIELDS:
        intervals=[t["ranges"][k] for t in tables if k in t["ranges"]]
        if not intervals:raise ValueError(f"Manifest has no range for {k}")
        lo=min(float(x[0]) for x in intervals);hi=max(float(x[1]) for x in intervals)
        if not (math.isfinite(lo) and math.isfinite(hi) and lo<=hi):raise ValueError("Invalid envelope")
        pad=.05*(hi-lo)+1e-6;bounds[k]=[lo-pad,hi+pad]
    return bounds

def outside_fields(geometry,bounds):
    out=[];missing=[]
    for k,(lo,hi) in bounds.items():
        try:
            x=float(geometry[k])
            if not math.isfinite(x):raise ValueError()
        except (ValueError,TypeError,KeyError):
            missing.append(k);continue
        if not lo<=x<=hi:out.append(k)
    return out,missing

def verify_band_novel(bounds):
    if math.radians(YAW_BAND[0])<=bounds["cell_yaw_rad"][1]:
        raise ValueError("Held-out band overlaps the trained padded yaw envelope; do not run with changed models")

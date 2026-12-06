#!/usr/bin/env python
from __future__ import annotations

import json, os, re, shutil, subprocess, sys
from pathlib import Path

THIS_FILE = Path(__file__).resolve()
ROOT = THIS_FILE.parents[1]
ROBOT_ROOT = ROOT.parent
STAGE2_ROOT = ROBOT_ROOT / "robot_recovery_stage2_kb_value_search"
STAGE1_ROOT = ROBOT_ROOT / "pybullet_failure_recover_mir250_ur5"

CLONE = ROOT / "_stage2_runtime_trace_v4"
TRACE_DIR = CLONE / "_trace_support"
TARGET_15L = CLONE / "experiments" / "15L_final_multiseed_robustness_validation.py"
TARGET_07 = CLONE / "experiments" / "07_live_compound_execution.py"

RESULTS = ROOT / "results"
TRACE_LOG = RESULTS / "experiment14D_v4_runtime_call_trace.jsonl"
STDOUT = RESULTS / "experiment14D_v4_stdout.txt"
TEST_SEEDS = [2430027]

SITE_CUSTOMIZE_SOURCE = "import json, os, sys\n_LOG = os.environ.get('STAGE3_CALL_TRACE_LOG')\n_TARGETS = {'load_stage1_module','inject_compound_faults','sample_post_grasp_loss','sample_target_displacement','run_episode'}\ndef _safe(v):\n    if v is None or isinstance(v,(bool,int,float,str)): return v\n    if isinstance(v,(list,tuple)): return [_safe(x) for x in list(v)[:8]]\n    if isinstance(v,dict):\n        out={}\n        for i,(k,val) in enumerate(v.items()):\n            if i>=12: break\n            out[str(k)] = _safe(val)\n        return out\n    if hasattr(v,'item'):\n        try: return _safe(v.item())\n        except Exception: pass\n    return repr(v)[:300]\ndef _extract(frame):\n    loc=frame.f_locals; out={}\n    for key in ['ordered_failures','failure','failures','triple','seed','trial','episode_seed','shift_m','shift','dropped_cell','actual_cell','args']:\n        if key not in loc: continue\n        if key=='args':\n            a=loc[key]; vals={}\n            for attr in ['min_slip','max_slip','min_displacement','max_displacement','hover_height','progress_patience']:\n                if hasattr(a,attr):\n                    try: vals[attr]=_safe(getattr(a,attr))\n                    except Exception: pass\n            out['args']=vals\n        else: out[key]=_safe(loc[key])\n    return out\ndef _log(payload):\n    if not _LOG: return\n    try:\n        with open(_LOG,'a',encoding='utf-8') as f: f.write(json.dumps(payload,ensure_ascii=False)+'\\n')\n    except Exception: pass\ndef _profile(frame,event,arg):\n    if event not in ('call','return'): return\n    name=frame.f_code.co_name\n    if name not in _TARGETS: return\n    payload={'event':event,'function':name,'file':frame.f_code.co_filename,'line':frame.f_lineno,'locals':_extract(frame),'pid':os.getpid()}\n    if event=='return':\n        payload['return']=_safe(arg)\n        if isinstance(arg,tuple) and len(arg)>=2: payload['return_second']=_safe(arg[1])\n    _log(payload)\nsys.setprofile(_profile)\n"

def copy_stage2():
    if CLONE.exists():
        shutil.rmtree(CLONE)
    shutil.copytree(STAGE2_ROOT, CLONE,
                    ignore=shutil.ignore_patterns(".venv","__pycache__",".git"))

def patch_07_stage1_root():
    text = TARGET_07.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    for i,line in enumerate(lines):
        if line.strip().startswith("STAGE1_ROOT ="):
            indent = line[:len(line)-len(line.lstrip())]
            lines[i] = indent + f'STAGE1_ROOT = Path(r"{STAGE1_ROOT}")'
            TARGET_07.write_text("\n".join(lines)+"\n", encoding="utf-8")
            return
    raise RuntimeError("Could not patch STAGE1_ROOT in cloned 07.")

def patch_15l():
    text = TARGET_15L.read_text(encoding="utf-8", errors="ignore")
    old_lists = [
        [230027,330027,530027,730027,830027],
        [930027,1030027,1230027,1430027,1630027],
        [1830027,1930027,2030027,2130027,2230027],
    ]
    replaced=False
    for old in old_lists:
        pat = r"\[\s*" + r"\s*,\s*".join(map(str,old)) + r"\s*\]"
        text,n = re.subn(pat, "["+", ".join(map(str,TEST_SEEDS))+"]", text, flags=re.S)
        if n:
            replaced=True
            break
    if not replaced:
        raise RuntimeError("Could not patch 15L seed list.")

    stage1_py = STAGE1_ROOT / ".venv" / "Scripts" / "python.exe"
    lines=text.splitlines()
    in_ensure=False
    done=False
    for i,line in enumerate(lines):
        if line.startswith("def ensure_pybullet"):
            in_ensure=True
            continue
        if in_ensure and line.startswith("def "):
            in_ensure=False
        if in_ensure and line.strip().startswith("py ="):
            indent=line[:len(line)-len(line.lstrip())]
            lines[i]=indent + f'py = Path(r"{stage1_py}")'
            done=True
            break
    if not done:
        raise RuntimeError("Could not patch ensure_pybullet() Python path.")
    TARGET_15L.write_text("\n".join(lines)+"\n", encoding="utf-8")

def install_sitecustomize():
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    p = TRACE_DIR / "sitecustomize.py"
    p.write_text(SITE_CUSTOMIZE_SOURCE, encoding="utf-8")
    compile(SITE_CUSTOMIZE_SOURCE, str(p), "exec")

def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    if TRACE_LOG.exists():
        TRACE_LOG.unlink()

    copy_stage2()
    patch_07_stage1_root()
    patch_15l()
    install_sitecustomize()

    env=os.environ.copy()
    env["STAGE3_CALL_TRACE_LOG"]=str(TRACE_LOG)
    env["PYTHONUNBUFFERED"]="1"
    old=env.get("PYTHONPATH","")
    env["PYTHONPATH"]=str(TRACE_DIR) if not old else str(TRACE_DIR)+os.pathsep+old

    proc=subprocess.run(
        [sys.executable, str(TARGET_15L)],
        cwd=str(CLONE),
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=180,
    )
    STDOUT.write_text(proc.stdout or "", encoding="utf-8")

    print("="*124)
    print("STAGE 3 — EXPERIMENT 14D-v4: ACTUAL RUNTIME CALL-CHAIN PROFILE")
    print("="*124)
    print(f"Return code: {proc.returncode}")
    print(f"Trace log:   {TRACE_LOG}")

    if proc.returncode != 0:
        print("\nSUBPROCESS OUTPUT")
        print("-"*124)
        print(proc.stdout or "")
        return proc.returncode

    if not TRACE_LOG.exists():
        print("No trace log was created.")
        return 2

    rows=[json.loads(x) for x in TRACE_LOG.read_text(encoding="utf-8").splitlines() if x.strip()]
    print(f"Trace events: {len(rows)}")

    combos={}
    for r in rows:
        key=(r.get("function"),r.get("file"))
        combos[key]=combos.get(key,0)+1

    print("\nFUNCTIONS ACTUALLY EXECUTED")
    print("-"*124)
    for (fn,file),count in sorted(combos.items()):
        print(f"{fn:<28} {count:>5}  {file}")

    calls=[r for r in rows if r.get("function")=="sample_post_grasp_loss" and r.get("event")=="call"]
    rets=[r for r in rows if r.get("function")=="sample_post_grasp_loss" and r.get("event")=="return"]

    print("\nPOST-GRASP-LOSS RUNTIME DETAILS")
    print("-"*124)
    print(f"Calls:   {len(calls)}")
    print(f"Returns: {len(rets)}")
    for i,r in enumerate(calls[:12],1):
        args=(r.get("locals") or {}).get("args",{})
        print(f"call {i}: file={r.get('file')} min_slip={args.get('min_slip')} max_slip={args.get('max_slip')}")
    for i,r in enumerate(rets[:12],1):
        print(f"return {i}: file={r.get('file')} return_second={r.get('return_second')}")

    print("\nSTDOUT FILE")
    print("-"*124)
    print(STDOUT)
    return 0

if __name__=="__main__":
    try:
        raise SystemExit(main())
    except subprocess.TimeoutExpired as e:
        print("="*124)
        print("DIAGNOSTIC TIMED OUT AFTER 180 SECONDS")
        print("="*124)
        if e.stdout:
            try:
                STDOUT.write_text(e.stdout if isinstance(e.stdout,str) else e.stdout.decode(errors="ignore"), encoding="utf-8")
            except Exception:
                pass
        print("The run was stopped automatically; no need to wait indefinitely.")
        raise SystemExit(124)

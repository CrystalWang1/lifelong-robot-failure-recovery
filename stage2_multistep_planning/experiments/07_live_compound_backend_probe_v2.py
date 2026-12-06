"""
Stage 2 Experiment 07 — Live Compound-Recovery Backend Probe

Purpose
-------
Experiment 06 showed a large advantage for transition-aware search in a
controlled symbolic benchmark. The next scientific step is true sequential
compound-failure execution in ONE PyBullet world.

Before implementing that experiment, this probe extracts the exact reusable
Stage 1 V26.18 low-level APIs and source blocks needed to:
    1. create one world once,
    2. inject two ordered failures without resetting the world,
    3. execute two recovery actions sequentially,
    4. observe the intermediate state after action 1,
    5. verify terminal success after action 2.

This script does NOT modify Stage 1 and does NOT run a research comparison.
It only inspects the frozen Stage 1 implementation so Experiment 07 can be
wired without guessing historical tuple/context structures.

Run:
    py experiments\\07_live_compound_backend_probe.py
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
STAGE1_ROOT = ROOT.parent / "pybullet_failure_recover_mir250_ur5"
SCRIPT = (
    STAGE1_ROOT
    / "experiments"
    / "research_v26_18_fourth_skill_post_grasp_object_loss_FIXED.py"
)

RESULTS = ROOT / "results"

TARGET_FUNCTIONS = [
    "setup_episode",
    "build_state",
    "sample_target_displacement",
    "sample_post_grasp_loss",
    "execute_shared_action",
    "execute_ik_failure_recovery",
    "execute_reacquire_recovery",
    "target_displacement_episode",
    "transient_ik_failure_episode",
    "actuator_jam_episode",
    "post_grasp_object_loss_episode",
]



def ensure_stage1_python_if_needed():
    try:
        import pybullet  # noqa: F401
        return
    except Exception:
        pass

    stage1_python = STAGE1_ROOT / ".venv" / "Scripts" / "python.exe"

    if not stage1_python.exists():
        raise RuntimeError(
            "PyBullet is unavailable in the current environment and the "
            f"Stage 1 Python was not found at:\n  {stage1_python}"
        )

    if os.environ.get("STAGE2_EXP07_PROBE_REEXEC") == "1":
        raise RuntimeError(
            "Re-executed under Stage 1 Python but PyBullet still cannot import."
        )

    print(
        "PyBullet is not installed in the Stage 2 venv. "
        "Re-running Experiment 07 probe with the frozen Stage 1 venv:"
    )
    print(f"  {stage1_python}")
    print()

    env = os.environ.copy()
    env["STAGE2_EXP07_PROBE_REEXEC"] = "1"

    completed = subprocess.run(
        [str(stage1_python), str(Path(__file__).resolve()), *sys.argv[1:]],
        cwd=str(ROOT),
        env=env,
    )

    raise SystemExit(completed.returncode)


def load_module():
    for p in [
        STAGE1_ROOT,
        STAGE1_ROOT / "experiments",
        STAGE1_ROOT / "src",
    ]:
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))

    spec = importlib.util.spec_from_file_location(
        "stage1_v26_18_probe",
        SCRIPT,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import:\n  {SCRIPT}")

    mod = importlib.util.module_from_spec(spec)

    old = Path.cwd()
    try:
        os.chdir(STAGE1_ROOT)
        spec.loader.exec_module(mod)
    finally:
        os.chdir(old)

    return mod


def function_source(mod, name):
    obj = getattr(mod, name, None)

    if obj is None:
        return None, None

    try:
        sig = str(inspect.signature(obj))
    except Exception:
        sig = "<signature unavailable>"

    try:
        src = inspect.getsource(obj)
    except Exception as exc:
        src = f"<source unavailable: {type(exc).__name__}: {exc}>"

    return sig, src


def summarize_source(name, src):
    if not src or src.startswith("<"):
        return {
            "function": name,
            "returns": "",
            "calls": "",
            "subscripts": "",
            "assignments": "",
        }

    try:
        tree = ast.parse(src)
    except Exception:
        return {
            "function": name,
            "returns": "",
            "calls": "",
            "subscripts": "",
            "assignments": "",
        }

    returns = []
    calls = []
    subscripts = []
    assignments = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Return):
            try:
                returns.append(ast.unparse(node.value))
            except Exception:
                returns.append("<return>")

        elif isinstance(node, ast.Call):
            try:
                calls.append(ast.unparse(node.func))
            except Exception:
                pass

        elif isinstance(node, ast.Subscript):
            try:
                subscripts.append(ast.unparse(node))
            except Exception:
                pass

        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            try:
                assignments.append(ast.unparse(node))
            except Exception:
                pass

    def uniq(xs):
        seen = set()
        out = []
        for x in xs:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out

    return {
        "function": name,
        "returns": " || ".join(uniq(returns)),
        "calls": " | ".join(uniq(calls)),
        "subscripts": " | ".join(uniq(subscripts)),
        "assignments": " | ".join(uniq(assignments)),
    }


def main():
    ensure_stage1_python_if_needed()
    RESULTS.mkdir(parents=True, exist_ok=True)

    print("=" * 120)
    print("STAGE 2 — EXPERIMENT 07: LIVE COMPOUND-RECOVERY BACKEND PROBE")
    print("=" * 120)
    print(f"Frozen Stage 1 source: {SCRIPT}")
    print()

    if not SCRIPT.exists():
        raise FileNotFoundError(SCRIPT)

    mod = load_module()

    txt_path = RESULTS / "experiment07_backend_probe.txt"
    csv_path = RESULTS / "experiment07_backend_probe.csv"

    chunks = []
    rows = []

    for name in TARGET_FUNCTIONS:
        sig, src = function_source(mod, name)

        chunks.append("=" * 120)
        chunks.append(f"FUNCTION: {name}")
        chunks.append(f"SIGNATURE: {sig}")
        chunks.append("-" * 120)
        chunks.append(src if src is not None else "<MISSING>")
        chunks.append("")

        row = summarize_source(name, src)

        row["signature"] = sig
        row["exists"] = int(hasattr(mod, name))
        rows.append(row)

        print(f"{name}{sig if sig else ''}")

    txt_path.write_text(
        "\n".join(chunks),
        encoding="utf-8",
    )

    pd.DataFrame(rows).to_csv(
        csv_path,
        index=False,
    )

    print()
    print("Key module globals:")
    for name in [
        "v24",
        "ACTION_RETRY_MOTION",
        "ACTION_REPLAN_ARM_TO_OBSERVED_OBJECT",
        "ACTION_RETRY_ARM_IK",
        "ACTION_REACQUIRE_OBJECT",
    ]:
        if hasattr(mod, name):
            print(f"  {name} = {getattr(mod, name)!r}")
        else:
            print(f"  {name} = <missing>")

    print()
    print("Saved:")
    print(f"  {txt_path}")
    print(f"  {csv_path}")
    print()
    print(
        "Next: paste the terminal output and attach/paste "
        "results\\experiment07_backend_probe.txt if requested. "
        "That will let us build live two-step compound PyBullet execution "
        "without guessing the frozen Stage 1 context/return schemas."
    )


if __name__ == "__main__":
    main()

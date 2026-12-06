from __future__ import annotations

import importlib.util
import re
from pathlib import Path

STAGE3 = Path(r"C:\robot_research\robot_recovery_stage3_selective_replanning")
STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")

ORIGINAL_03 = STAGE5 / "experiments" / "03_stage5A_severity_calibration.py"
STAGE3_10B = STAGE3 / "experiments" / "10B_prospective_frozen_gate_validation.py"
TEMP_10B = STAGE3 / "experiments" / "_stage5a03_strong_10B_180_TEMP.py"

JSONL = STAGE5 / "results" / "experiment5A03_strong_snapshots.jsonl"
FLAT = STAGE5 / "data" / "experiment5A03_strong_decision_points.csv"
MERGE_DIAG = STAGE5 / "results" / "experiment5A03_strong_merge_diagnostic.csv"

EXPECTED_N = 180

def make_temp_10b():
    text = STAGE3_10B.read_text(encoding="utf-8")

    for pat, repl in [
        (r'len\(paired\)\s*!=\s*300', f'len(paired) != {EXPECTED_N}'),
        (r'len\(snap\)\s*!=\s*300', f'len(snap) != {EXPECTED_N}'),
        (r'len\(paired\)\s*==\s*300', f'len(paired) == {EXPECTED_N}'),
        (r'len\(snap\)\s*==\s*300', f'len(snap) == {EXPECTED_N}'),
    ]:
        text = re.sub(pat, repl, text)

    text = text.replace(
        "Expected 300 paired + 300 snapshots",
        f"Expected {EXPECTED_N} paired + {EXPECTED_N} snapshots",
    )

    text, n1 = re.subn(
        r'^JSONL_PATH\s*=.*$',
        lambda _m: f'JSONL_PATH = Path(r"{JSONL}")',
        text, count=1, flags=re.MULTILINE
    )
    text, n2 = re.subn(
        r'^FLAT_PATH\s*=.*$',
        lambda _m: f'FLAT_PATH = Path(r"{FLAT}")',
        text, count=1, flags=re.MULTILINE
    )
    if n1 != 1 or n2 != 1:
        raise RuntimeError("Could not redirect JSONL_PATH / FLAT_PATH.")

    old = (
        '    if int((merged["_merge"] == "both").sum()) != 300:\n'
        '        raise RuntimeError("Prospective snapshot/outcome merge did not match 300/300.")'
    )
    new = (
        f'    _matched = int((merged["_merge"] == "both").sum())\n'
        f'    if _matched != {EXPECTED_N}:\n'
        f'        merged.to_csv(Path(r"{MERGE_DIAG}"), index=False)\n'
        f'        print(f"[STAGE5 DIAGNOSTIC] matched={{_matched}}/{EXPECTED_N}")\n'
        f'        print(r"[STAGE5 DIAGNOSTIC] saved merge table: {MERGE_DIAG}")\n'
        f'        raise RuntimeError(f"Prospective snapshot/outcome merge did not match {{_matched}}/{EXPECTED_N}.")'
    )
    if old not in text:
        raise RuntimeError("Could not locate original merge mismatch guard.")
    text = text.replace(old, new, 1)

    TEMP_10B.write_text(text, encoding="utf-8")
    return TEMP_10B

def load_original_03():
    spec = importlib.util.spec_from_file_location("stage5a03_original", ORIGINAL_03)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load original 5A-03.")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def main():
    print("=" * 116)
    print("STAGE 5A-03H: STRONG-SHIFT DEVELOPMENT CALIBRATION")
    print("=" * 116)
    print("Simulation condition: strong shift only (0.17-0.21 m)")
    print("Development seeds: [5030027, 5130027, 5230027]")
    print("Final Stage 5 seeds used: NO")
    print("Scientific policy changes: NONE")
    print()

    for p in [JSONL, FLAT, MERGE_DIAG]:
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists():
            p.unlink()

    make_temp_10b()
    mod = load_original_03()
    original_patch = mod.patch_generator
    mod.CANDIDATES = [{"name": "strong_shift", "min_slip": 0.17, "max_slip": 0.21}]

    def patched_generator(source_text, condition):
        text = original_patch(source_text, condition)
        old = "10B_prospective_frozen_gate_validation.py"
        if old not in text:
            raise RuntimeError("Could not locate 10B dependency in 14G wrapper.")
        return text.replace(old, TEMP_10B.name, 1)

    mod.patch_generator = patched_generator

    try:
        mod.main()
    except Exception as e:
        print()
        print("DIAGNOSTIC RUN STOPPED:")
        print(type(e).__name__ + ":", e)
    finally:
        if TEMP_10B.exists():
            TEMP_10B.unlink()

    print()
    print("PERSISTED DIAGNOSTIC FILES:")
    for p in [JSONL, FLAT, MERGE_DIAG]:
        print(f"  {p}  exists={p.exists()}")

    import pandas as pd

    if FLAT.exists():
        d = pd.read_csv(FLAT)
        print(f"Decision-point rows: {len(d)}")
        keys = [c for c in ["local.seed","local.triple[0]","local.triple[1]","local.triple[2]"] if c in d.columns]
        print("Snapshot key columns:", keys)
        if keys:
            print(d[keys].head(12).to_string(index=False))

    if MERGE_DIAG.exists():
        m = pd.read_csv(MERGE_DIAG)
        print()
        print("MERGE INDICATOR COUNTS:")
        print(m["_merge"].value_counts(dropna=False).to_string())
        key_cols = ["seed","failure1","failure2","failure3"]
        if all(c in m.columns for c in key_cols):
            bad = m[m["_merge"] != "both"]
            print()
            print("FIRST UNMATCHED PAIRED KEYS:")
            print(bad[key_cols].head(20).to_string(index=False))

    print()
    print("STATUS: STRONG_SHIFT_CALIBRATION_COMPLETE")
    print("Paste the complete console output back into ChatGPT.")

if __name__ == "__main__":
    main()

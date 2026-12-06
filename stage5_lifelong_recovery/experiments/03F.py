from __future__ import annotations

import importlib.util
import re
from pathlib import Path

STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")
STAGE3 = Path(r"C:\robot_research\robot_recovery_stage3_selective_replanning")

ORIGINAL_03 = STAGE5 / "experiments" / "03_stage5A_severity_calibration.py"
STAGE3_10B = STAGE3 / "experiments" / "10B_prospective_frozen_gate_validation.py"
TEMP_10B = STAGE3 / "experiments" / "_stage5a03_dev_10B_180_TEMP.py"

EXPECTED_N = 180

def make_temp_10b() -> Path:
    if not STAGE3_10B.exists():
        raise FileNotFoundError(STAGE3_10B)

    text = STAGE3_10B.read_text(encoding="utf-8")
    original = text

    replacements = [
        (r'len\(paired\)\s*!=\s*300', f'len(paired) != {EXPECTED_N}'),
        (r'len\(snap\)\s*!=\s*300', f'len(snap) != {EXPECTED_N}'),
        (r'len\(paired\)\s*==\s*300', f'len(paired) == {EXPECTED_N}'),
        (r'len\(snap\)\s*==\s*300', f'len(snap) == {EXPECTED_N}'),
        (r'len\(merged\)\s*!=\s*300', f'len(merged) != {EXPECTED_N}'),
        (r'len\(merged\)\s*==\s*300', f'len(merged) == {EXPECTED_N}'),
    ]

    total = 0
    for pat, repl in replacements:
        text, n = re.subn(pat, repl, text)
        total += n

    text = text.replace(
        "Expected 300 paired + 300 snapshots",
        f"Expected {EXPECTED_N} paired + {EXPECTED_N} snapshots",
    )
    text = text.replace(
        "Prospective snapshot/outcome merge did not match 300/300.",
        f"Prospective snapshot/outcome merge did not match {EXPECTED_N}/{EXPECTED_N}.",
    )
    text = text.replace("300/300", f"{EXPECTED_N}/{EXPECTED_N}")

    if total == 0 and text == original:
        raise RuntimeError(
            "No prospective 300-row assumptions were found in Stage 3 10B."
        )

    TEMP_10B.write_text(text, encoding="utf-8")
    return TEMP_10B

def load_original_calibration():
    if not ORIGINAL_03.exists():
        raise FileNotFoundError(ORIGINAL_03)
    spec = importlib.util.spec_from_file_location("stage5a03_original", ORIGINAL_03)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load original Experiment 5A-03 script.")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def main():
    print("=" * 116)
    print("STAGE 5A EXPERIMENT 03F: ENGINEERING RECOVERY (ALL 300-ROW GUARDS -> 180)")
    print("=" * 116)
    print("Scientific design changes: NONE")
    print("Development seeds remain: [5030027, 5130027, 5230027]")
    print("Candidate regimes remain: 0.13-0.17 m and 0.17-0.21 m")
    print("Only change: temporary Stage 3 10B prospective row-count guards 300 -> 180")
    print()

    temp_10b = make_temp_10b()
    print("Temporary validator:", temp_10b)

    mod = load_original_calibration()
    original_patch_generator = mod.patch_generator

    def patch_generator_180(source_text: str, condition: dict) -> str:
        text = original_patch_generator(source_text, condition)
        old_name = "10B_prospective_frozen_gate_validation.py"
        if old_name not in text:
            raise RuntimeError("Could not locate Stage 3 10B dependency.")
        text = text.replace(old_name, TEMP_10B.name, 1)
        return text

    mod.patch_generator = patch_generator_180

    if int(mod.EXPECTED_EPISODES) != EXPECTED_N:
        raise RuntimeError(
            f"Original Experiment 5A-03 expects {mod.EXPECTED_EPISODES}, not 180."
        )

    try:
        mod.main()
    finally:
        if TEMP_10B.exists():
            TEMP_10B.unlink()
            print()
            print("Temporary Stage 3 validator removed: YES")

if __name__ == "__main__":
    main()

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

STAGE5 = Path(r"C:\robot_research\robot_recovery_stage5_lifelong_recovery")
ORIGINAL_03 = STAGE5 / "experiments" / "03_stage5A_severity_calibration.py"
STAGE3_10B = Path(
    r"C:\robot_research\robot_recovery_stage3_selective_replanning"
    r"\experiments\10B_prospective_frozen_gate_validation.py"
)
PATCHED_10B = STAGE5 / "archive" / "experiment5A03_dev_10B_180.py"

EXPECTED_N = 180

def make_patched_10b() -> Path:
    if not STAGE3_10B.exists():
        raise FileNotFoundError(STAGE3_10B)

    text = STAGE3_10B.read_text(encoding="utf-8")

    # Engineering correction 1: original Stage 3 wrapper assumed
    # five 60-episode seed sets = 300. Stage 5A-03 preregistered
    # three development seed sets = 180.
    text = re.sub(r'len\(paired\)\s*!=\s*300', f'len(paired) != {EXPECTED_N}', text)
    text = re.sub(r'len\(snap\)\s*!=\s*300', f'len(snap) != {EXPECTED_N}', text)
    text = re.sub(r'len\(paired\)\s*==\s*300', f'len(paired) == {EXPECTED_N}', text)
    text = re.sub(r'len\(snap\)\s*==\s*300', f'len(snap) == {EXPECTED_N}', text)
    text = text.replace(
        "Expected 300 paired + 300 snapshots",
        f"Expected {EXPECTED_N} paired + {EXPECTED_N} snapshots",
    )

    # Engineering correction 2: because this temporary copy lives
    # under Stage 5/archive, any ROOT derived from __file__ points
    # to Stage 5. Pin it explicitly to the frozen Stage 3 repo.
    root_pattern = re.compile(r"^ROOT\s*=.*$", re.MULTILINE)
    if not root_pattern.search(text):
        raise RuntimeError("Could not locate ROOT assignment in Stage 3 10B.")
    text = root_pattern.sub(
        lambda _m: 'ROOT = Path(r"C:\\robot_research\\robot_recovery_stage3_selective_replanning")',
        text,
        count=1,
    )

    PATCHED_10B.parent.mkdir(parents=True, exist_ok=True)
    PATCHED_10B.write_text(text, encoding="utf-8")
    return PATCHED_10B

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
    print("=" * 112)
    print("STAGE 5A EXPERIMENT 03D: ENGINEERING RECOVERY (COUNT + ROOT FIX)")
    print("=" * 112)
    print("Scientific design changes: NONE")
    print("Development seeds remain: [5030027, 5130027, 5230027]")
    print("Candidate regimes remain: 0.13-0.17 m and 0.17-0.21 m")
    print("Engineering corrections only:")
    print("  1) Stage 3 10B expected count 300 -> 180")
    print("  2) Temporary 10B ROOT pinned to frozen Stage 3 repository")
    print()

    patched_10b = make_patched_10b()
    print("Temporary patched validator:", patched_10b)

    mod = load_original_calibration()
    original_patch_generator = mod.patch_generator

    def patch_generator_180(source_text: str, condition: dict) -> str:
        text = original_patch_generator(source_text, condition)

        old_name = "10B_prospective_frozen_gate_validation.py"
        if old_name not in text:
            raise RuntimeError(
                "The temporary 14G generator does not contain the expected "
                "10B dependency."
            )

        replacement = 'r"' + str(patched_10b) + '"'
        text, n = re.subn(
            r'(["\'])10B_prospective_frozen_gate_validation\.py\1',
            lambda _m: replacement,
            text,
            count=1,
        )
        if n != 1:
            raise RuntimeError(
                "Could not redirect the temporary 14G generator to "
                "the temporary 180-episode validator."
            )
        return text

    mod.patch_generator = patch_generator_180

    if int(mod.EXPECTED_EPISODES) != EXPECTED_N:
        raise RuntimeError(
            f"Original calibration expected {mod.EXPECTED_EPISODES}, not 180."
        )

    mod.main()

if __name__ == "__main__":
    main()

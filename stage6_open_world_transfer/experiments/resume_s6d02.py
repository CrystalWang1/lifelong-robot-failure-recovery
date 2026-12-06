from pathlib import Path

p = Path(r"C:\robot_research\robot_recovery_stage6_open_world_transfer\experiments\s6d02.py")
text = p.read_text(encoding="utf-8")

old = '''    run_generator()

    w, scaler = prepare_fresh()
'''

new = '''    # Resume from the salvaged 600-row final paired file if present.
    # This avoids re-running final reserved seeds after the completed simulator run.
    if MERGED_PATH.exists():
        import pandas as _pd
        _m = _pd.read_csv(MERGED_PATH)
        if len(_m) != 600:
            raise RuntimeError(
                f"Existing salvaged final paired file has {len(_m)} rows, expected 600."
            )
        print("Using salvaged completed 600-episode final run; simulator will NOT be rerun.")
    else:
        run_generator()

    w, scaler = prepare_fresh()
'''

if old not in text:
    raise RuntimeError(
        "Expected run_generator() block not found. No scientific settings changed."
    )

p.write_text(text.replace(old, new, 1), encoding="utf-8")
print("Patched:", p)
print("s6d02.py will now resume from the validated 600-row merged file if it exists.")
print("No seeds, policy parameters, stream rules, or success criteria changed.")

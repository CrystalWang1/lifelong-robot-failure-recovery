from pathlib import Path

p = Path(r"C:\robot_research\robot_recovery_stage6_open_world_transfer\experiments\s6d02.py")
text = p.read_text(encoding="utf-8")

needle = '''    text = replace_assignment(text, "SLIP_LOG", f'Path(r"{SLIP_LOG}")')
    TEMP14G.write_text(text, encoding="utf-8")
'''

replacement = '''    text = replace_assignment(text, "SLIP_LOG", f'Path(r"{SLIP_LOG}")')

    # Give the temporary 14G wrapper unique final-Stage6D output names.
    # This avoids colliding with the already-completed Stage3 prospective test.
    output_name_swaps = {
        "experiment14G_true_ood_summary.json": "experiment6D02_final_true_ood_summary.json",
        "experiment14G_true_ood_per_seed.csv": "experiment6D02_final_true_ood_per_seed.csv",
        "experiment14G_15L_stdout.txt": "experiment6D02_final_15L_stdout.txt",
        "experiment14G_seed_manifest.json": "experiment6D02_final_14G_seed_manifest.json",
    }
    for old_name, new_name in output_name_swaps.items():
        text = text.replace(old_name, new_name)

    TEMP14G.write_text(text, encoding="utf-8")
'''

if needle not in text:
    raise RuntimeError(
        "Expected TEMP14G write block not found in s6d02.py. "
        "No scientific settings were changed."
    )

p.write_text(text.replace(needle, replacement, 1), encoding="utf-8")

print("Patched:", p)
print("Changed only temporary 14G output filenames.")
print("Seeds, stream definition, Stage5D rules, and success criteria are unchanged.")

from pathlib import Path

p = Path(r"C:\robot_research\robot_recovery_stage6_open_world_transfer\experiments\s6d02.py")
text = p.read_text(encoding="utf-8")

old = '''def replace_assignment(text, name, expr):
    pat = rf"^{re.escape(name)}\\s*=.*$"
    text2, n = re.subn(pat, f"{name} = {expr}", text, count=1, flags=re.MULTILINE)
    if n != 1:
        raise RuntimeError(f"Could not patch assignment: {name}")
    return text2
'''

new = '''def replace_assignment(text, name, expr):
    pat = rf"^{re.escape(name)}\\s*=.*$"
    replacement = f"{name} = {expr}"
    text2, n = re.subn(
        pat,
        lambda m: replacement,
        text,
        count=1,
        flags=re.MULTILINE,
    )
    if n != 1:
        raise RuntimeError(f"Could not patch assignment: {name}")
    return text2
'''

if old not in text:
    raise RuntimeError("Expected replace_assignment() block not found.")

p.write_text(text.replace(old, new, 1), encoding="utf-8")
print("Patched:", p)
print("Only the regex replacement helper changed; scientific protocol is unchanged.")

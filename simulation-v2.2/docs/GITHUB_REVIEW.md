# Review and commit without disturbing Stage 1–7

This package is a candidate, not an already committed change. Preserve the
existing history, remote, and working installation. Use a clean Git checkout
and an isolated branch. Do not copy the ZIP or external IAM code into Git;
copy only the extracted simulation-v2.2 subtree.

PowerShell (replace the example checkout and extraction paths):

```powershell
$repo = "C:\path\to\existing-Stage1-7-repository"
$release = "C:\robot_research\simulation-v2.2"
Set-Location $repo
git status --short
git remote -v
# STOP if any uncommitted changes exist; confirm the correct base branch.
git switch -c research/ml-carp-v2.2
# STOP if simulation-v2.2 already exists.
Copy-Item -Path $release -Destination . -Recurse
git add -- simulation-v2.2
git diff --cached --stat
git diff --cached --name-only
git diff --cached --check
```

Verify that every staged change is inside simulation-v2.2, that the model
manifest passes, regression results are present, and no credentials,
private run logs, external source, generated environments or caches are staged.
Review code/model ownership and license suitability before publishing.

After successful checks and review:

```powershell
git commit -m "Add ML-CARP V2.2 simulation research release"
# Optional after approving remote publication:
git push -u origin research/ml-carp-v2.2
```

Open a pull request for review rather than directly merging or rewriting Stage
1–7. Keep this simulation baseline frozen while physical-robot adapters and
hardware-specific safety validation are developed separately.

No push, remote branch creation or GitHub edits were performed in preparing
this ZIP.

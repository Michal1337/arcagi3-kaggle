"""Which harness commit a built notebook embeds: the base64 package in the notebook vs the
src/arcagi3 tree of each given commit (run from the repo root), plus key agent settings.

    uv run python analysis/check_notebook_harness.py submission/build/submission.ipynb d6effcf ba1c814
"""

import base64
import io
import json
import re
import subprocess
import sys
import tarfile

with open(sys.argv[1], encoding="utf-8") as f:
    nb = json.load(f)
src = "\n".join("".join(c["source"]) for c in nb["cells"])
blob = max(re.findall(r"[A-Za-z0-9+/=]{2000,}", src), key=len)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(blob)), mode="r:gz") as tar:
    files = {m.name.removeprefix("arcagi3/"): tar.extractfile(m).read() for m in tar.getmembers()}
for commit in sys.argv[2:]:
    names = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", commit, "src/arcagi3"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    tree = {
        n.removeprefix("src/arcagi3/"): subprocess.run(
            ["git", "show", f"{commit}:{n}"], capture_output=True, check=True
        ).stdout
        for n in names
        if n.endswith(".py")
    }
    diff = sorted(n for n in set(tree) | set(files) if tree.get(n) != files.get(n))
    print(commit, "identical" if not diff else f"differs: {diff[:8]}")
for key in ("VISION_SCALE", "CONTEXT_TOKENS", "TEMPERATURE", "HUMAN_ACTIONS", "TRIM_NOTES", "OBJECTS"):
    m = re.search(rf"\b{key} = ([^\n\\]+)", src)
    print(key, m.group(1) if m else None)

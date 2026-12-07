"""Install the serving runtime outside Kaggle, the way the submission notebook does it: the 6 layers
of the vLLM nightly image e9757321 from the Kaggle dataset lordhansolo/vllm-main-e975732-arc3 are
extracted into RUNTIME_DIR (whiteouts applied), then their 32-file overlay is applied by its own
verifying applier. cluster/lord_serve.sh then serves from it in host mode (LORD_RUNTIME=RUNTIME_DIR,
LORD_RT=the directory of the applier).

    uv run python scripts/install_runtime.py DATASET_DIR RUNTIME_DIR [--flashinfer-wheels DIR]

DATASET_DIR: the downloaded dataset (kaggle datasets download lordhansolo/vllm-main-e975732-arc3
--unzip). Also copies cluster/lord_draft_vocab_32k.json next to the applier as draft_vocab_32k.json
(lord_serve.sh reads it from there for the MTP draft vocabulary).
--flashinfer-wheels DIR: FlashInfer 0.7.1 replaces the image's 0.6.18.post1, from the 5 wheels in DIR
(build_notebook.py FLASHINFER_WHEELS; pip of $PYTHON, default python3.12). Only for the SM12x MoE
(as build_notebook.py --sm12x-moe: RUNTIME_PATCHES with sm12x-moe,router-topk-triton,
VLLM_ARC3_SM12X_MOE=1, EXTRA_ARGS="--moe-backend flashinfer_b12x"): 0.7.1's CUTLASS MoE path is ~20%
slower and its startup autotune runs out of memory at GPU_UTIL 0.98.
(Ported from scripts/build_notebook.py's runtime cell, 2026-10-04; first run outside Kaggle.)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def find(base: Path, name: str) -> Path:
    hits = sorted(base.rglob(name))
    if not hits:
        sys.exit(f"{name} not found under {base}")
    return hits[0]


def swap_flashinfer(site: Path, wheels: Path) -> None:
    """FlashInfer 0.7.1 from the wheels in `wheels` in place of the image's 0.6.18.post1."""
    whls = sorted(wheels.glob("*.whl"))
    if not whls:
        sys.exit(f"no wheels in {wheels}")
    # flashinfer, flashinfer_cubin, flashinfer_jit_cache and their dist-infos
    for old in sorted(site.glob("flashinfer*")):
        shutil.rmtree(old)
    # (pip --target skips a top-level directory that already exists: nccl_extensions' nccl/ is not
    # merged into nccl4py's - FlashInfer imports it only for expert parallelism)
    pip = [os.environ.get("PYTHON", "python3.12"), "-m", "pip", "install", "-q", "--no-deps"]
    pip += ["--no-index", "--no-compile", "--target", str(site), *map(str, whls)]
    subprocess.run(pip, check=True)


def main() -> None:
    args = sys.argv[1:]
    wheels = None
    if "--flashinfer-wheels" in args[:-1]:
        i = args.index("--flashinfer-wheels")
        wheels = Path(args.pop(i + 1)).resolve()
        args.pop(i)
    if len(args) != 2:
        sys.exit(__doc__)
    dataset, rt = Path(args[0]).resolve(), Path(args[1]).resolve()
    t0 = time.time()
    manifest = find(dataset, "runtime-manifest.json")
    layers = sorted(json.loads(manifest.read_text())["selected_layers"], key=lambda r: r["index"])
    rt.mkdir(parents=True, exist_ok=True)
    unzip = ["-I", "pigz"] if shutil.which("pigz") else ["-z"]
    for layer in layers:
        src = manifest.parent / layer["file"]
        if not src.exists():
            src = src.with_name(src.name + ".blob")
        print(f"layer {layer['index']}: {src.name} ({src.stat().st_size / 1e9:.1f} GB)", flush=True)
        names = subprocess.run(
            [
                "tar",
                *unzip,
                "-xvf",
                str(src),
                "-C",
                str(rt),
                "--no-same-owner",
                "--exclude=*/__pycache__",
                "--exclude=*/__pycache__/*",
                "--exclude=*.pyc",
                "--exclude=*.pyo",
            ],
            check=True,
            capture_output=True,
            text=True,
            errors="surrogateescape",
        ).stdout.splitlines()
        # files this layer deleted (OCI whiteouts): remove them, deepest first
        whiteouts = [rt / n for n in names if Path(n).name.startswith(".wh.")]
        for wh in sorted(whiteouts, key=lambda p: -len(p.parts)):
            target = wh.with_name(wh.name[4:])
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            elif target.exists() or target.is_symlink():
                target.unlink()
            wh.unlink(missing_ok=True)
    site = rt / "usr/local/lib/python3.12/dist-packages"
    applier = find(dataset, "apply_vllm_main_e975732_arc3.py")
    # their overlay (verifies every stock file before writing; idempotent)
    subprocess.run([sys.executable, "-B", str(applier), str(site)], check=True)
    if wheels:
        swap_flashinfer(site, wheels)
    shutil.copy(
        ROOT / "cluster" / "lord_draft_vocab_32k.json", applier.parent / "draft_vocab_32k.json"
    )
    print(f"runtime ready in {time.time() - t0:.0f}s: LORD_RUNTIME={rt} LORD_RT={applier.parent}")


if __name__ == "__main__":
    main()

"""The Kaggle dataset the submission notebook serves from (SERVING_DATASET): the MTP draft vocabulary, the
LM-head base ids, the QSA tables, the compile caches and FlashInfer 0.7.1's wheels (the SM12x MoE; read by
the prebuilt runtime's build and by --layers-runtime notebooks), plus MANIFEST - each file's sha256.
build_notebook.py embeds the same hashes (manifest()), so a notebook refuses a dataset version other than
the one it was built for: after a
change to any of these files, push a new version before pushing the notebook. The wheels are the
official ones (pinned URLs and sha256), downloaded once into WHEEL_CACHE.

    uv run python scripts/serving_dataset.py                    # stage STAGE_DIR, compare with the last push
    uv run python scripts/serving_dataset.py --push "message"   # stage and upload (create, or a new version)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVING_DATASET = "majkel1337/arcagi3-serving"
MANIFEST = "arcagi3-serving.json"
STAGE_DIR = ROOT / "submission" / "build" / "serving"
WHEEL_CACHE = ROOT / "submission" / "build" / "wheels"
# the dataset's small files: name in the dataset -> source in the repo
# (2026-10-31: no apply.py - notebooks embed it or serve from the prebuilt runtime; no expert masks - the
# notebook passes the mask inline)
FILES = {
    "draft_vocab_32k.json": ROOT / "cluster" / "lord_draft_vocab_32k.json",
    # the LM-head subset's base ids (VLLM_ARC3_LM_HEAD_SUBSET_VOCAB): the 32k draft list + every id generated in
    # local transcripts - fewer impossible tokens than the 32k list alone (TOKS_FINDINGS.md, 2026-10-16)
    "lm_head_base.json": ROOT / "cluster" / "lord_lm_head_base.json",
    # the QSA INT read tuner (build_notebook.py --tune-qsa: run on Kaggle's GPU before vLLM starts)
    "tune_qsa.py": ROOT / "runtime_patches" / "dev" / "tune_qsa.py",
}
# the compile caches (Triton, FlashInfer / CuTe-DSL, torch.compile, inductor: the notebook's /tmp/fn-cache)
# from a Kaggle run of the same server configuration (the sweep's fn-cache.tgz output, saved here): the
# notebook unpacks them before vLLM starts. Included when the file exists.
CACHE = "fn-cache.tgz"
CACHE_SRC = ROOT / "submission" / "build" / CACHE
if CACHE_SRC.exists():
    FILES[CACHE] = CACHE_SRC
# the qsa-tables patch's table (VLLM_ARC3_QSA_TABLES), tuned on Kaggle's GPU by a probe run (its
# /kaggle/working/qsa_tables.json, saved here): the notebook serves with it. Included when the file exists.
QSA_TABLES = "qsa_tables.json"
QSA_TABLES_SRC = ROOT / "submission" / "build" / QSA_TABLES
if QSA_TABLES_SRC.exists():
    FILES[QSA_TABLES] = QSA_TABLES_SRC
# FlashInfer 0.7.1 for CUDA 13.0 (Kaggle's driver), x86_64, Python 3.12: wheel -> (url, sha256). The
# jit-cache wheel is a 4 KB shim; the sm120f one holds the SM12x kernels; nccl_extensions is imported
# only for expert parallelism. Stored in the dataset with "+" -> "_" (Kaggle may rename "+"); the
# notebook links them back under these names for pip.
_GH = "https://github.com/flashinfer-ai/flashinfer/releases/download/v0.7.1/"
_PYPI = "https://files.pythonhosted.org/packages/"
WHEELS = {
    "flashinfer_python-0.7.1-py3-none-any.whl": (
        _PYPI + "32/3f/3c8dbde51499902346f8f38fcdc3f92db3de25b1cdd11361f2f4dd90fd83/flashinfer_python-0.7.1-py3-none-any.whl",
        "69302ed6e91314a85a4392324becc194594a782ba181646d25d5c305e1b7e8c4",
    ),
    "flashinfer_cubin-0.7.1-py3-none-any.whl": (
        _GH + "flashinfer_cubin-0.7.1-py3-none-any.whl",
        "502eaa5f71e768950ada429618481a886388fcb34a5da6a2258979713cbaa327",
    ),
    "flashinfer_jit_cache-0.7.1+cu130-cp39-abi3-manylinux_2_28_x86_64.whl": (
        _GH + "flashinfer_jit_cache-0.7.1%2Bcu130-cp39-abi3-manylinux_2_28_x86_64.whl",
        "75c80222846c11f269ab72c96c1152ee675836deadf84d805e44ac62da411beb",
    ),
    "flashinfer_jit_cache_sm120f-0.7.1+cu130-cp39-abi3-manylinux_2_28_x86_64.whl": (
        _GH + "flashinfer_jit_cache_sm120f-0.7.1%2Bcu130-cp39-abi3-manylinux_2_28_x86_64.whl",
        "596424325c5c34baa9881149e2ef267428a8c05d28659081773500da7b79d263",
    ),
    "nccl_extensions-0.1.0-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl": (
        _PYPI + "f3/3c/b043c1f8ca2766d48e30e9cc5a0d65d51aef77e3a8d18dbbaa95fd5386e2/"
        "nccl_extensions-0.1.0-cp312-cp312-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl",
        "54d46bee108f0bc18cdc35dbe17bba6452d6a38a270fa5e8ccde03267460fa87",
    ),
}


def stored(wheel: str) -> str:
    return wheel.replace("+", "_")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest() -> dict:
    """What the dataset must hold for this repo state: {file: sha256} and {wheel: [stored name, sha256]}."""
    return {
        "files": {name: sha256(src) for name, src in FILES.items()},
        "wheels": {w: [stored(w), digest] for w, (_, digest) in WHEELS.items()},
    }


def fetch_wheels() -> None:
    WHEEL_CACHE.mkdir(parents=True, exist_ok=True)
    for wheel, (url, digest) in WHEELS.items():
        path = WHEEL_CACHE / wheel
        if path.exists() and sha256(path) == digest:
            continue
        print(f"downloading {wheel}", flush=True)
        tmp = path.with_name(path.name + ".part")
        with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f, 8 << 20)
        got = sha256(tmp)
        if got != digest:
            tmp.unlink()
            sys.exit(f"{wheel}: sha256 {got}, expected {digest}")
        tmp.replace(path)


def stage() -> dict:
    fetch_wheels()
    if STAGE_DIR.exists():
        shutil.rmtree(STAGE_DIR)
    STAGE_DIR.mkdir(parents=True)
    links = [(src, STAGE_DIR / name) for name, src in FILES.items()]
    links += [(WHEEL_CACHE / wheel, STAGE_DIR / stored(wheel)) for wheel in WHEELS]
    for src, dst in links:
        try:
            dst.hardlink_to(src)  # (no copies of the GB-sized files)
        except OSError:
            shutil.copyfile(src, dst)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                            check=False).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", *map(str, FILES.values())], cwd=ROOT,
                           capture_output=True, text=True, check=False).stdout.strip()
    man = {**manifest(), "commit": commit + ("+dirty" if dirty else "")}
    (STAGE_DIR / MANIFEST).write_text(json.dumps(man, indent=1), encoding="utf-8")
    meta = {"title": SERVING_DATASET.split("/")[1], "id": SERVING_DATASET, "licenses": [{"name": "other"}]}
    (STAGE_DIR / "dataset-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return man


def kaggle(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["kaggle", *args], capture_output=True, text=True, encoding="utf-8", check=False)


def remote_manifest() -> dict | None:
    """The manifest of the dataset's current version on Kaggle (None: no dataset or no access)."""
    tmp = ROOT / "submission" / "build" / "serving-remote"
    shutil.rmtree(tmp, ignore_errors=True)
    if kaggle("datasets", "download", SERVING_DATASET, "-f", MANIFEST, "-p", str(tmp)).returncode:
        return None
    hits = list(tmp.glob(MANIFEST + "*"))
    if hits and hits[0].suffix == ".zip":
        shutil.unpack_archive(hits[0], tmp)
    path = tmp / MANIFEST
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def matches(a: dict | None, b: dict) -> bool:
    return a is not None and all(a.get(k) == b[k] for k in ("files", "wheels"))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--push", metavar="MESSAGE", help="upload: create the dataset, or a new version with this message")
    args = p.parse_args()
    man = stage()
    print(f"staged {STAGE_DIR.relative_to(ROOT)} (commit {man['commit']})")
    for name, digest in man["files"].items():
        print(f"  {name:24s} {digest[:12]}")
    remote = remote_manifest()
    print(f"{SERVING_DATASET} on Kaggle: "
          + ("not found" if remote is None else f"matches (commit {remote.get('commit')})" if matches(remote, man)
             else f"DIFFERS (commit {remote.get('commit')}) - push a new version"))
    if not args.push:
        return
    exists = kaggle("datasets", "status", SERVING_DATASET).returncode == 0
    cmd = (["datasets", "version", "-p", str(STAGE_DIR), "-m", args.push] if exists
           else ["datasets", "create", "-p", str(STAGE_DIR)])
    print("kaggle", *cmd, flush=True)
    r = kaggle(*cmd)
    print((r.stdout + r.stderr).strip())
    if r.returncode:
        sys.exit(r.returncode)


if __name__ == "__main__":
    main()

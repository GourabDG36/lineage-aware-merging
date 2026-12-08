"""
Pre-flight check before reading model weights: are all the models usable, and do they fit?

    python preflight.py --config examples/phi2_omnimatrix.yml [--candidates REPO ...]

Reads only the Hugging Face file listing and the safetensors headers (a few kB per model),
so it takes seconds. For every model in the config, its base_model and any --candidates:
  * are there safetensors weights in the top folder (what hf_io reads)?
  * how many GB will be downloaded (top-folder safetensors; sub-folders are skipped)?
  * how many attention/MLP matrices does it have, under any naming (Llama/Qwen, Phi)?
Then: how many matrices all models share (what lineage and the Base Checker compare),
and whether the downloads fit in the free disk space of the Hugging Face cache.
Exit code 0 if everything is usable, 1 if not.
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

import mergecore as mc


def describe(api, repo):
    """{'repo', 'ok', 'problem', 'gb', 'cells', 'dtypes', 'fused_qkv'} for one model."""
    out = {"repo": repo, "ok": False, "problem": None, "gb": 0.0, "cells": set(), "dtypes": {},
           "fused_qkv": False}
    try:
        info = api.model_info(repo, files_metadata=True)
    except Exception as e:                                       # gated, missing, renamed
        out["problem"] = f"cannot open on the Hub ({type(e).__name__})"
        return out
    files = [(s.rfilename, s.size or 0) for s in (info.siblings or [])]
    st = [(f, n) for f, n in files if f.endswith(".safetensors") and "adapter" not in f.lower()]
    top = [f for f, _ in st if "/" not in f]
    out["gb"] = sum(n for f, n in st if "/" not in f) / 1e9
    if not top:
        has_bin = any(f.endswith(".bin") for f, _ in files)
        out["problem"] = ("only pytorch .bin weights, no safetensors" if has_bin
                          else "no safetensors weights in the top folder")
        return out
    sub = sorted({f.split("/")[0] for f, _ in st if "/" in f})
    if sub:
        out["problem_note"] = f"safetensors in sub-folders are skipped: {', '.join(sub)}"
    try:
        meta = api.get_safetensors_metadata(repo)
    except Exception as e:
        out["problem"] = f"safetensors headers unreadable ({type(e).__name__})"
        return out
    names = list(meta.weight_map)
    out["cells"] = {c for c in (mc.cell_of(k) for k in names) if c is not None}
    out["fused_qkv"] = any(k.endswith("Wqkv.weight") for k in names)
    out["dtypes"] = dict(meta.parameter_count)
    if not out["cells"]:
        out["problem"] = "no attention/MLP matrices recognised in the tensor names"
        return out
    out["ok"] = True
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", required=True)
    p.add_argument("--candidates", nargs="*", default=[])
    args = p.parse_args(argv)

    import yaml
    from huggingface_hub import HfApi
    import base_checker as bc

    parsed = bc.parse_config(yaml.safe_load(Path(args.config).read_text()))
    repos = [m for m, _ in parsed["models"]]
    for extra in ([parsed["base"]] if parsed["base"] else []) + list(args.candidates):
        if extra not in repos:
            repos.append(extra)
    for n in parsed["notes"]:
        print(f"note: {n}")

    api = HfApi()
    rows = [describe(api, r) for r in repos]
    print(f"\n{'model':50s} {'GB':>6s} {'matrices':>9s}  dtype / problem")
    for r in rows:
        what = (", ".join(f"{k} {v / 1e9:.2f}B" for k, v in r["dtypes"].items()) if r["ok"] else f"PROBLEM: {r['problem']}")
        print(f"{r['repo']:50s} {r['gb']:6.1f} {len(r['cells']):9d}  {what}")
        if r.get("problem_note"):
            print(f"{'':50s} {'':6s} {'':9s}  note: {r['problem_note']}")
        if r["fused_qkv"]:
            print(f"{'':50s} {'':6s} {'':9s}  note: older Phi format (fused Wqkv); q/k/v are skipped, "
                  f"the attention output and MLP are compared")

    good = [r for r in rows if r["ok"]]
    shared = set.intersection(*(r["cells"] for r in good)) if good else set()
    print(f"\nMatrices shared by all usable models: {len(shared)}")
    need = sum(r["gb"] for r in rows)
    cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    cache.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(cache).free / 1e9
    print(f"Download {need:.1f} GB; free disk at {cache}: {free:.1f} GB")

    problems = [r for r in rows if not r["ok"]]
    if problems:
        print(f"\nNOT READY: {len(problems)} model(s) cannot be read: " + ", ".join(r["repo"] for r in problems))
    if not shared:
        print("NOT READY: the models share no attention/MLP matrices")
    if need > free * 0.95:
        print("NOT READY: not enough disk space")
    ok = not problems and bool(shared) and need <= free * 0.95
    print("\nREADY" if ok else "")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

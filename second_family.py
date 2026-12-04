"""
Prepare a lineage + Base Checker test on another model family, choosing the fine-tunes
automatically (no hand-picking):

    python second_family.py --base HuggingFaceTB/SmolLM2-1.7B --instruct HuggingFaceTB/SmolLM2-1.7B-Instruct
    python lineage.py plans/second_family.json --out lineage_second
    python base_checker.py --config examples/second_family_wrong_base.yml --cache lineage_second/grams.npz \
        --aliases plans/second_family.json

It lists models whose Hugging Face card says they were fine-tuned from --instruct, most
downloaded first, and keeps the first --n that are full models (safetensors weights, not
adapters, GGUF copies or same-name mirrors) with the same parameter count as --instruct
(within 1%) and the same attention/MLP tensor names. It writes:
  plans/second_family.json               pool, true parents (from the cards), merge sets,
                                         and a GPU plan for run_plan.py: TA sum of 2 and of 3
                                         fine-tunes and TIES of 3, each from --instruct and
                                         from --base, then the fine-tunes on their own
  examples/second_family_wrong_base.yml  task arithmetic of the first 3 fine-tunes with
                                         base_model = --base (the double-counting mistake)
  examples/second_family_right_base.yml  the same with base_model = --instruct
"""

import argparse
import json
import sys
from pathlib import Path

import yaml


def is_full_model(files):
    """True if the repo holds full safetensors weights (not only an adapter or GGUF)."""
    names = [f.lower() for f in files]
    has_weights = any(n.endswith(".safetensors") and "adapter" not in n for n in names)
    return has_weights and not any(n.endswith("adapter_config.json") for n in names)


def same_size(params, target_params):
    return bool(params) and abs(params - target_params) <= 0.01 * target_params


def choose(candidates, target_params, n, exclude=(), required_keys=None):
    """candidates: dicts {id, files, params, downloads[, keys]}, most downloaded first.
    Returns the first n full models with params within 1% of target_params and, when
    required_keys is given, whose tensor names include every required name (so the
    merge and the lineage pass can match tensors one to one)."""
    picked, reasons = [], {}
    for c in candidates:
        cid = c["id"]
        if cid.lower() in {e.lower() for e in exclude}:
            continue
        if not is_full_model(c.get("files") or []):
            reasons[cid] = "not a full model (adapter, GGUF or no safetensors)"
            continue
        p = c.get("params")
        if not same_size(p, target_params):
            reasons[cid] = f"different size ({p})"
            continue
        if required_keys is not None:
            keys = c.get("keys")
            if keys is None:
                reasons[cid] = "tensor names could not be read"
                continue
            missing = set(required_keys) - set(keys)
            if missing:
                reasons[cid] = f"tensor names differ ({len(missing)} missing, e.g. {sorted(missing)[0]})"
                continue
        picked.append(cid)
        if len(picked) == n:
            break
    return picked, reasons


def alias(repo):
    return repo.split("/", 1)[1].lower().replace(".", "_")[:40]


def gpu_steps(fts):
    """GPU plan for run_plan.py: the same merges from the lineage reference (instruct) and
    from the conventional base. Merges run before the parents' own evaluations, so a parent
    that fails the 8-question sanity check cannot cancel the base-vs-instruct comparison."""
    steps = [{"type": "eval", "model": "instruct"}]
    three = fts[:3]
    for models, method in ((fts[:2], "ta"), (three, "ta"), (three, "ties")):
        for ref in ("instruct", "base"):
            step = {"type": "merge", "reference": ref, "models": list(models), "method": method,
                    "tokenizer_from": "instruct"}
            if method == "ta":
                step["lam"] = 1.0
            steps.append(step)
    steps += [{"type": "eval", "model": f} for f in three]
    return steps


def write_outputs(base, instruct, finetunes, plan_path, wrong_path, right_path):
    names = {"base": base, "instruct": instruct}
    for i, f in enumerate(finetunes, 1):
        names[f"ft{i}"] = f
    fts = [k for k in names if k.startswith("ft")]
    sets = [fts[:2], fts[:3]] if len(fts) >= 3 else [fts[:2]]
    plan = {
        "description": f"Second-family test: {instruct} and {len(fts)} fine-tunes chosen automatically "
                       f"(most downloaded full models whose card names {instruct} as base).",
        "models": names,
        "lineage": {"pool": list(names),
                    "true_parent": {"instruct": "base", **{k: "instruct" for k in fts}},
                    "true_parent_note": "From the Hugging Face model cards (base_model).",
                    "generalization": ["base"], "conventional_reference": "base",
                    "threshold": 0.10, "tie": 0.05, "merge_sets": sets},
        "limit": 200,
        "tasks": ["gsm8k", "mbpp"],
        "steps": gpu_steps(fts),
    }
    Path(plan_path).parent.mkdir(parents=True, exist_ok=True)
    Path(plan_path).write_text(json.dumps(plan, indent=2))
    for path, b in ((wrong_path, base), (right_path, instruct)):
        cfg = {"merge_method": "task_arithmetic", "base_model": b,
               "models": [{"model": names[k], "parameters": {"weight": 1.0}} for k in fts[:3]],
               "dtype": "bfloat16"}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(yaml.safe_dump(cfg, sort_keys=False))
    return plan


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--base", required=True)
    p.add_argument("--instruct", required=True)
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--scan", type=int, default=80, help="How many candidates to inspect")
    p.add_argument("--plan", default="plans/second_family.json")
    args = p.parse_args(argv)

    from huggingface_hub import HfApi
    api = HfApi()

    def tensor_info(repo):
        """(tensor names, parameter count) from the safetensors headers, or (None, None)."""
        try:
            meta = api.get_safetensors_metadata(repo)
            return set(meta.weight_map), sum(meta.parameter_count.values())
        except Exception:
            return None, None

    inst_keys, target = tensor_info(args.instruct)
    if not inst_keys:
        sys.exit(f"could not read the safetensors headers of {args.instruct}")
    required = {k for k in inst_keys if ".layers." in k and k.endswith("_proj.weight")}
    base_keys, _ = tensor_info(args.base)
    if not base_keys or not required <= base_keys:
        sys.exit(f"{args.base} has no safetensors weights with the same tensor names as {args.instruct}")
    listed = list(api.list_models(filter=f"base_model:finetune:{args.instruct}", sort="downloads", limit=args.scan))
    print(f"{len(listed)} models list {args.instruct} as their fine-tuning base; "
          f"target size {target:,} parameters, {len(required)} attention/MLP matrices")
    # mirrors re-upload the same weights under the same name (e.g. unsloth/<name>): not fine-tunes
    own_name = args.instruct.split("/")[-1].lower()
    mirrors = tuple(m.id for m in listed if m.id.split("/")[-1].lower() == own_name)
    for m in mirrors:
        print(f"  skip {m}: same name as {args.instruct} (a mirror, not a fine-tune)")
    exclude = (args.base, args.instruct) + mirrors
    cands = []
    for m in listed:
        try:
            info = api.model_info(m.id, files_metadata=False)
        except Exception as e:                                   # gated, deleted
            print(f"  skip {m.id}: {type(e).__name__}")
            continue
        st = getattr(info, "safetensors", None)
        c = {"id": m.id, "files": [s.rfilename for s in (info.siblings or [])],
             "params": getattr(st, "total", None), "downloads": getattr(info, "downloads", 0)}
        if is_full_model(c["files"]) and m.id.lower() not in {e.lower() for e in exclude}:
            keys, params = tensor_info(m.id)
            c["keys"] = keys
            c["params"] = c["params"] or params
        cands.append(c)
        picked, _ = choose(cands, target, args.n, exclude=exclude, required_keys=required)
        if len(picked) == args.n:
            break
    picked, reasons = choose(cands, target, args.n, exclude=exclude, required_keys=required)
    for cid, why in list(reasons.items())[:15]:
        print(f"  rejected {cid}: {why}")
    if len(picked) < 3:
        sys.exit(f"only {len(picked)} suitable fine-tunes found; try another family")
    print("Chosen fine-tunes (most downloaded first):", *picked, sep="\n  ")
    write_outputs(args.base, args.instruct, picked, args.plan,
                  "examples/second_family_wrong_base.yml", "examples/second_family_right_base.yml")
    print(f"Wrote {args.plan} and examples/second_family_*_base.yml")


if __name__ == "__main__":
    main()

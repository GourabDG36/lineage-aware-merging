"""Checks for second_family.py (no network)."""
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import second_family as SF
import lineage as L


def test_choose_keeps_full_models_of_the_same_size():
    T = 1_711_376_384
    cands = [
        {"id": "a/lora", "files": ["adapter_model.safetensors", "adapter_config.json"], "params": None},
        {"id": "b/gguf", "files": ["model-q4.gguf"], "params": None},
        {"id": "c/full", "files": ["model.safetensors", "config.json"], "params": T},
        {"id": "d/bigger", "files": ["model.safetensors"], "params": int(T * 1.3)},
        {"id": "e/sharded", "files": ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"], "params": T + 10},
        {"id": "HuggingFaceTB/SmolLM2-1.7B", "files": ["model.safetensors"], "params": T},
        {"id": "f/full", "files": ["model.safetensors"], "params": T},
        {"id": "g/full", "files": ["model.safetensors"], "params": T},
    ]
    picked, reasons = SF.choose(cands, T, 3, exclude=("huggingfacetb/smollm2-1.7b",))
    assert picked == ["c/full", "e/sharded", "f/full"]
    assert "adapter" in reasons["a/lora"] and "different size" in reasons["d/bigger"]


def test_outputs_are_valid_plans_and_configs(tmp_path):
    plan = SF.write_outputs("HF/Base", "HF/Base-Instruct", ["x/a", "y/b", "z/c", "w/d"],
                            tmp_path / "plan.json", tmp_path / "wrong.yml", tmp_path / "right.yml")
    cfg = plan["lineage"]
    assert set(cfg["pool"]) == {"base", "instruct", "ft1", "ft2", "ft3", "ft4"}
    assert cfg["true_parent"]["ft3"] == "instruct" and cfg["merge_sets"] == [["ft1", "ft2"], ["ft1", "ft2", "ft3"]]
    wrong = yaml.safe_load((tmp_path / "wrong.yml").read_text())
    right = yaml.safe_load((tmp_path / "right.yml").read_text())
    assert wrong["base_model"] == "HF/Base" and right["base_model"] == "HF/Base-Instruct"
    assert [m["model"] for m in wrong["models"]] == ["x/a", "y/b", "z/c"]
    # the plan is readable by lineage.py's analysis
    data = json.loads((tmp_path / "plan.json").read_text())
    assert all(m in data["models"] for s in data["lineage"]["merge_sets"] for m in s)


def test_choose_rejects_models_with_different_tensor_names():
    T = 1000
    req = {"model.layers.0.self_attn.q_proj.weight", "model.layers.0.mlp.up_proj.weight"}
    cands = [
        {"id": "a/prefixed", "files": ["model.safetensors"], "params": T,
         "keys": {"base_model.model.model.layers.0.self_attn.q_proj.weight"}},
        {"id": "b/unknown", "files": ["model.safetensors"], "params": T, "keys": None},
        {"id": "c/good", "files": ["model.safetensors"], "params": T, "keys": req | {"lm_head.weight"}},
    ]
    picked, reasons = SF.choose(cands, T, 3, required_keys=req)
    assert picked == ["c/good"]
    assert "differ" in reasons["a/prefixed"] and "could not" in reasons["b/unknown"]


def test_gpu_plan_runs_merges_before_parent_evals(tmp_path):
    import run_plan
    SF.write_outputs("HF/Base", "HF/Base-Instruct", ["x/a", "y/b", "z/c", "w/d"],
                     tmp_path / "plan.json", tmp_path / "wrong.yml", tmp_path / "right.yml")
    plan = json.loads((tmp_path / "plan.json").read_text())
    steps = plan["steps"]
    names = [run_plan.step_name(s, plan["models"]) for s in steps]
    assert names[0] == "instruct"
    assert names[1:7] == ["ta-lam1__ft1_ft2__ref-instruct", "ta-lam1__ft1_ft2__ref-base",
                          "ta-lam1__ft1_ft2_ft3__ref-instruct", "ta-lam1__ft1_ft2_ft3__ref-base",
                          "ties__ft1_ft2_ft3__ref-instruct", "ties__ft1_ft2_ft3__ref-base"]
    assert names[7:] == ["ft1", "ft2", "ft3"]
    assert all(s.get("tokenizer_from") == "instruct" for s in steps if s["type"] == "merge")
    # every alias used by a step exists, which is what run_plan.Runner checks at start-up
    for s in steps:
        assert all(m in plan["models"] for m in run_plan.models_used(s))


def test_main_with_a_fake_hub(tmp_path, monkeypatch):
    """Runs main() end to end against a fake HfApi (same attribute names as huggingface_hub)."""
    import types
    layer_keys = {f"model.layers.0.self_attn.{t}.weight" for t in ("q_proj", "k_proj", "v_proj", "o_proj")}
    full = layer_keys | {"model.embed_tokens.weight", "model.norm.weight"}
    repos = {  # id -> (files, tensor names, params)
        "HF/Inst": (["model.safetensors"], full, 1000),
        "HF/Base": (["model.safetensors"], full, 1000),
        "u/lora": (["adapter_model.safetensors", "adapter_config.json"], None, None),
        "mirror/Inst": (["model.safetensors"], full, 1000),
        "u/a": (["model.safetensors"], full, 1000),
        "u/bad": (["model.safetensors"], {"x.weight"}, 1000),
        "u/b": (["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"], full, 1000),
        "u/c": (["model.safetensors"], full | {"lm_head.weight"}, 1005),
        "u/d": (["model.safetensors"], full, 1000),
    }

    class FakeApi:
        def get_safetensors_metadata(self, repo):
            files, keys, params = repos[repo]
            if keys is None:
                raise RuntimeError("no safetensors")
            return types.SimpleNamespace(weight_map={k: files[0] for k in keys},
                                         parameter_count={"BF16": params})

        def list_models(self, filter, sort, limit):
            assert filter == "base_model:finetune:HF/Inst"
            return [types.SimpleNamespace(id=r) for r in repos if r not in ("HF/Inst", "HF/Base")]


        def model_info(self, repo, files_metadata=False):
            files = repos[repo][0]
            return types.SimpleNamespace(siblings=[types.SimpleNamespace(rfilename=f) for f in files],
                                         safetensors=None, downloads=1)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=FakeApi))
    monkeypatch.chdir(tmp_path)
    SF.main(["--base", "HF/Base", "--instruct", "HF/Inst"])
    plan = json.loads((tmp_path / "plans/second_family.json").read_text())
    assert [plan["models"][f"ft{i}"] for i in range(1, 5)] == ["u/a", "u/b", "u/c", "u/d"]
    assert len(plan["steps"]) == 10
    wrong = yaml.safe_load((tmp_path / "examples/second_family_wrong_base.yml").read_text())
    assert wrong["base_model"] == "HF/Base"


def test_main_stops_when_the_base_has_no_safetensors(monkeypatch, tmp_path):
    import types
    import pytest

    class FakeApi:
        def get_safetensors_metadata(self, repo):
            if repo == "HF/Base":
                raise RuntimeError("only pytorch_model.bin")
            return types.SimpleNamespace(weight_map={"model.layers.0.mlp.up_proj.weight": "m"},
                                         parameter_count={"BF16": 10})

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=FakeApi))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        SF.main(["--base", "HF/Base", "--instruct", "HF/Inst"])

"""Phi weight names, matching models whose files name weights differently, LoRA syntax in
mergekit configs, the per-pair cosine table, and preflight.py (no network, no torch)."""
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import base_checker as bc
import lineage as L
import mergecore as mc
from test_base_checker import cfg, run, sub
from test_lineage import FakeModel, realistic_family

HERE = Path(__file__).resolve().parents[1]


def test_cell_of_phi_and_existing_names():
    assert mc.cell_of("model.layers.3.self_attn.q_proj.weight") == (3, "q_proj")
    assert mc.cell_of("model.layers.3.self_attn.dense.weight") == (3, "o_proj")
    assert mc.cell_of("model.layers.3.mlp.fc1.weight") == (3, "up_proj")
    assert mc.cell_of("model.layers.3.mlp.fc2.weight") == (3, "down_proj")
    assert mc.cell_of("transformer.h.7.mixer.out_proj.weight") == (7, "o_proj")
    assert mc.cell_of("transformer.h.7.mlp.fc2.weight") == (7, "down_proj")
    assert mc.cell_of("transformer.h.7.mixer.Wqkv.weight") is None       # fused, no counterpart
    assert mc.cell_of("model.layers.3.mlp.fc1.bias") is None
    assert mc.cell_of("model.layers.3.input_layernorm.weight") is None
    assert mc.cell_of("model.embed_tokens.weight") is None
    # unchanged for Llama/Qwen names
    assert mc.cell_of("model.layers.12.mlp.gate_proj.weight") == (12, "gate_proj")
    assert mc.cell_of("model.layers.12.self_attn.o_proj.weight") == (12, "o_proj")


def phi_family(seed=0, old_format=()):
    """base -> A, B, C (independent fine-tunes); names in the HF Phi format, or the older
    Microsoft format for models listed in old_format."""
    rng = np.random.default_rng(seed)
    shapes = {"q_proj": (32, 32), "k_proj": (32, 32), "v_proj": (32, 32), "dense": (32, 32),
              "fc1": (64, 32), "fc2": (32, 64)}
    fam = {n: {} for n in ("base", "A", "B", "C")}
    for b in range(2):
        for t, shp in shapes.items():
            B = rng.standard_t(4, shp)
            s = np.linalg.norm(B)
            for n in fam:
                W = B if n == "base" else B + s * 0.02 * rng.standard_normal(shp) / np.sqrt(np.prod(shp))
                part = "self_attn" if t in ("q_proj", "k_proj", "v_proj", "dense") else "mlp"
                fam[n][(b, t)] = (W, f"model.layers.{b}.{part}.{t}.weight")
    models = {}
    for n, cells in fam.items():
        t = {}
        qkv = {}
        for (b, typ), (W, hf_key) in cells.items():
            if n in old_format:
                if typ in ("q_proj", "k_proj", "v_proj"):
                    qkv.setdefault(b, []).append(W)
                    continue
                part = "mixer" if typ == "dense" else "mlp"
                name = "out_proj" if typ == "dense" else typ
                t[f"transformer.h.{b}.{part}.{name}.weight"] = W
            else:
                t[hf_key] = W
        for b, parts in qkv.items():
            t[f"transformer.h.{b}.mixer.Wqkv.weight"] = np.concatenate(parts)
        models[n] = FakeModel(n, t)
    return models


def test_mixed_name_formats_line_up():
    same = L.gram_pass(phi_family(1), log_every=0)
    mixed = L.gram_pass(phi_family(1, old_format=("B",)), log_every=0)
    assert len(same["keys"]) == 12                        # 2 blocks x 6 matrices
    assert len(mixed["keys"]) == 6                        # q, k, v cannot be matched for B
    # the matched matrices give the same Grams as when every file uses one format
    keep = [i for i, k in enumerate(same["keys"]) if mc.cell_of(str(k))[1] not in ("q_proj", "k_proj", "v_proj")]
    assert np.allclose(mixed["G"], same["G"][keep])


def test_independent_phi_finetunes_ok_from_base():
    data = L.gram_pass(phi_family(2), log_every=0)
    parsed = bc.parse_config(cfg("task_arithmetic", "base", ["A", "B", "C"]))
    rep = bc.check(data, parsed)
    assert rep["verdict"] == "OK" and rep["closest_common_ancestor"] == "base"
    assert len(rep["pair_cos_from_declared_base"]) == 3
    assert all(abs(c) < 0.2 for _, _, c in rep["pair_cos_from_declared_base"])


def test_lora_syntax_is_read():
    c = {"merge_method": "task_arithmetic", "base_model": "org/base+org/base-lora",
         "models": [{"model": "a/x+b/lora", "parameters": {"weight": 1.0}},
                    {"model": "c/y", "parameters": {"weight": 1.0}}]}
    p = bc.parse_config(c)
    assert p["base"] == "org/base"
    assert [m for m, _ in p["models"]] == ["a/x", "c/y"]
    assert any("b/lora" in n for n in p["notes"]) and any("org/base-lora" in n for n in p["notes"])
    real = bc.parse_config(yaml.safe_load((HERE / "examples/phi2_omnimatrix.yml").read_text()))
    assert real["base"] == "microsoft/phi-2" and len(real["models"]) == 4
    assert real["models"][0][0] == "minghaowu/phi-2-OpenHermes-2.5"
    assert real["normalize"] is False and sum(w for _, w in real["models"]) == 4


def test_hidden_shared_ancestor_shows_in_pair_cosines():
    """qwq, mbpp and business all come from instruct; checked without instruct in the pool,
    the per-pair cosines from the base reveal the shared update, and the report says the
    true ancestor is missing."""
    models, _ = realistic_family(0)
    data = L.gram_pass(models, log_every=0)
    rep = run(data, cfg("task_arithmetic", "base", ["qwq", "mbpp", "business"]))
    assert all(c > 0.3 for _, _, c in rep["pair_cos_from_declared_base"])
    if rep["closest_common_ancestor"] != "base":
        assert any("missing from this check" in n for n in rep["notes"])
    assert "Task-vector cosine of each pair" in bc.render(rep)


class FakeApi:
    def __init__(self, repos):
        self.repos = repos

    def model_info(self, repo, files_metadata=False):
        if repo not in self.repos:
            raise RuntimeError("404")
        files = self.repos[repo]["files"]
        return types.SimpleNamespace(siblings=[types.SimpleNamespace(rfilename=f, size=s) for f, s in files])

    def get_safetensors_metadata(self, repo):
        keys = self.repos[repo]["keys"]
        return types.SimpleNamespace(weight_map={k: "model.safetensors" for k in keys},
                                     parameter_count={"F16": 2_780_000_000})


def test_preflight(tmp_path, monkeypatch, capsys):
    import preflight
    hf = [f"model.layers.0.self_attn.{t}.weight" for t in ("q_proj", "k_proj", "v_proj", "dense")] + \
         ["model.layers.0.mlp.fc1.weight", "model.layers.0.mlp.fc2.weight"]
    old = ["transformer.h.0.mixer.Wqkv.weight", "transformer.h.0.mixer.out_proj.weight",
           "transformer.h.0.mlp.fc1.weight", "transformer.h.0.mlp.fc2.weight"]
    repos = {
        "org/base": {"files": [("model-00001-of-00002.safetensors", 3e9), ("model-00002-of-00002.safetensors", 2.6e9)], "keys": hf},
        "a/x": {"files": [("model.safetensors", 5.6e9), ("checkpoint-100/model.safetensors", 5.6e9)], "keys": hf},
        "c/y": {"files": [("model.safetensors", 5.6e9)], "keys": old},
        "d/binonly": {"files": [("pytorch_model.bin", 5.6e9)], "keys": hf},
    }
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=lambda: FakeApi(repos)))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setattr(preflight.shutil, "disk_usage", lambda p: types.SimpleNamespace(free=100e9))
    conf = tmp_path / "c.yml"
    conf.write_text(yaml.safe_dump(cfg("task_arithmetic", "org/base", ["a/x+b/lora", "c/y"])))
    assert preflight.main(["--config", str(conf)]) == 0
    out = capsys.readouterr().out
    assert "Matrices shared by all usable models: 3" in out           # out_proj/dense, fc1, fc2
    assert "checkpoint-100" in out and "older Phi format" in out and "READY" in out
    assert "16.8 GB" in out                                            # sub-folder copy not counted
    assert preflight.main(["--config", str(conf), "--candidates", "d/binonly", "e/missing"]) == 1
    out = capsys.readouterr().out
    assert "only pytorch .bin" in out and "cannot open" in out and "NOT READY" in out
    monkeypatch.setattr(preflight.shutil, "disk_usage", lambda p: types.SimpleNamespace(free=10e9))
    assert preflight.main(["--config", str(conf)]) == 1
    assert "not enough disk space" in capsys.readouterr().out


def test_ancestor_beats_its_own_finetune_on_the_path():
    """Phi-2 case: E is a fine-tune of A and the parent of L; B1, B2 are other fine-tunes
    of A. E has the smaller max distance to the members, but only A leaves the members'
    task vectors independent, so A must be chosen."""
    rng = np.random.default_rng(7)
    fam = {n: {} for n in ("A", "E", "L", "B1", "B2")}
    for k, shp in [(f"model.layers.{b}.mlp.fc1.weight", (64, 32)) for b in range(4)] + \
                  [(f"model.layers.{b}.self_attn.dense.weight", (32, 32)) for b in range(4)]:
        W = rng.standard_t(4, shp)
        s = np.linalg.norm(W)
        step = lambda size: s * size * (lambda x: x / np.linalg.norm(x))(rng.standard_normal(shp))
        E = W + step(0.005)
        fam["A"][k], fam["E"][k], fam["L"][k] = W, E, E + step(0.022)
        fam["B1"][k], fam["B2"][k] = W + step(0.006), W + step(0.0025)
    data = L.gram_pass({n: FakeModel(n, t) for n, t in fam.items()}, log_every=0)
    G, names = data["G"], [str(n) for n in data["names"]]
    i = names.index
    members = [i("L"), i("B1"), i("B2")]
    assert max(L.rel_from(G, m, i("E")) for m in members) < max(L.rel_from(G, m, i("A")) for m in members)
    rep = bc.check(data, bc.parse_config(cfg("task_arithmetic", "A", ["L", "B1", "B2"])))
    assert rep["closest_common_ancestor"] == "A" and rep["verdict"] == "OK"
    rep = bc.check(data, bc.parse_config(cfg("task_arithmetic", "E", ["L", "B1", "B2"])))
    assert rep["closest_common_ancestor"] == "A" and rep["verdict"] in ("WARNING", "WRONG_BASE")


def test_independent_vectors_message_when_weights_sum_above_one():
    """A closer node exists but the task vectors from the declared base are independent:
    the warning must not claim the weights sum to 1 or less."""
    models, _ = realistic_family(3)
    data = L.gram_pass(models, log_every=0)
    rep = run(data, cfg("task_arithmetic", "instruct", ["qwq", "mbpp"]), extra=["base"])
    assert rep["verdict"] == "OK"
    parsed = bc.parse_config(cfg("task_arithmetic", "base", ["qwq", "mbpp"]))
    rep = bc.check(sub(data, ["qwq", "mbpp", "base", "instruct"]), parsed, cos_thr=0.99)
    assert rep["verdict"] == "WARNING"
    assert "sum to 1 or less" not in rep["message"] and "nearly independent" in rep["message"]

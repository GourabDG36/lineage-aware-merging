"""Checks for stats.py (no network, no GPU)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import stats


def write(results, name, task, correct):
    d = results / name
    d.mkdir(parents=True, exist_ok=True)
    with (d / f"{task}.jsonl").open("w") as fh:
        for i, c in enumerate(correct):
            fh.write(json.dumps({"id": i, "correct": c}) + "\n")


def test_mcnemar_exact_known_values():
    assert stats.mcnemar_exact(0, 0) == 1.0
    assert stats.mcnemar_exact(5, 5) == 1.0
    # 10 vs 0 discordant: 2 * 0.5**10
    assert stats.mcnemar_exact(10, 0) == pytest.approx(2 / 1024)
    assert stats.mcnemar_exact(3, 1) == pytest.approx(0.625)


def test_big_gap_is_significant_and_equal_models_are_not(tmp_path):
    n = 200
    good = [i % 10 < 7 for i in range(n)]          # 70%
    bad = [i % 10 < 2 for i in range(n)]           # 20%, a subset of good's correct items
    for t in ("gsm8k", "mbpp"):
        write(tmp_path, "x__ref-instruct", t, good)
        write(tmp_path, "x__ref-base", t, bad)
        write(tmp_path, "y__ref-instruct", t, good)
        write(tmp_path, "y__ref-base", t, good)
    assert stats.auto_pairs(tmp_path) == [("x__ref-instruct", "x__ref-base"),
                                          ("y__ref-instruct", "y__ref-base")]
    r = stats.compare(tmp_path, "x__ref-instruct", "x__ref-base")
    assert r["avg_diff"] == pytest.approx(50.0)
    assert r["gsm8k_only_a"] == 100 and r["gsm8k_only_b"] == 0
    assert r["gsm8k_p"] < 1e-20 and r["significant"] and r["ci_low"] > 40
    same = stats.compare(tmp_path, "y__ref-instruct", "y__ref-base")
    assert same["avg_diff"] == 0 and same["gsm8k_p"] == 1.0 and not same["significant"]


def test_missing_files_are_skipped_and_mismatched_questions_refused(tmp_path):
    write(tmp_path, "a", "gsm8k", [True] * 10)
    write(tmp_path, "b", "gsm8k", [True] * 10)
    assert stats.compare(tmp_path, "a", "b") is None           # no mbpp files
    write(tmp_path, "a", "mbpp", [True] * 10)
    write(tmp_path, "b", "mbpp", [True] * 9)
    with pytest.raises(SystemExit):
        stats.compare(tmp_path, "a", "b")


def test_cli_writes_tables(tmp_path, monkeypatch):
    for t in ("gsm8k", "mbpp"):
        write(tmp_path / "res", "m__ref-instruct", t, [True] * 30 + [False] * 10)
        write(tmp_path / "res", "m__ref-base", t, [True] * 10 + [False] * 30)
    monkeypatch.chdir(tmp_path)
    stats.main(["--results", "res"])
    md = (tmp_path / "stats.md").read_text()
    assert "m__ref-instruct" in md and "yes" in md
    assert (tmp_path / "stats.csv").exists()

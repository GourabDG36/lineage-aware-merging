"""
Is a difference between two models real or luck? Paired significance tests on the
per-question results that eval_model.py writes (results/<name>/<task>.jsonl).

    python stats.py --results results --pairs auto
    python stats.py --results results --pairs ta-lam1__qwq_mbpp__ref-instruct:ta-lam1__qwq_mbpp__ref-base

Both models answered exactly the same questions, so the tests are paired:
  * McNemar exact test per task: only the questions where one model is right and the other
    wrong count; under "no real difference" each such question is a coin flip.
  * 95% bootstrap confidence interval of the difference in the average score
    (GSM8K + MBPP) / 2, resampling questions within each task (10,000 resamples, seed 0).
--pairs auto compares every "...__ref-instruct" result with its "...__ref-base" twin.
Writes stats.csv and stats.md next to the results folder and prints the table.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

TASKS = ("gsm8k", "mbpp")


def load(results, name, task):
    path = Path(results) / name / f"{task}.jsonl"
    if not path.exists():
        return None
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["id"]] = bool(r["correct"])
    return rows


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value; b, c = discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def compare(results, a, b, n_boot=10_000, seed=0):
    """Paired comparison of model a vs model b. Returns a dict or None if data missing."""
    rng = np.random.default_rng(seed)
    out = {"a": a, "b": b}
    boot_diff = np.zeros(n_boot)
    for task in TASKS:
        ra, rb = load(results, a, task), load(results, b, task)
        if ra is None or rb is None:
            return None
        ids = sorted(set(ra) & set(rb))
        if not ids or len(ids) != len(ra) or len(ids) != len(rb):
            raise SystemExit(f"{a} and {b} did not answer the same {task} questions")
        xa = np.array([ra[i] for i in ids], dtype=float)
        xb = np.array([rb[i] for i in ids], dtype=float)
        only_a = int(((xa == 1) & (xb == 0)).sum())
        only_b = int(((xa == 0) & (xb == 1)).sum())
        out[f"{task}_n"] = len(ids)
        out[f"{task}_a"] = 100 * xa.mean()
        out[f"{task}_b"] = 100 * xb.mean()
        out[f"{task}_only_a"] = only_a
        out[f"{task}_only_b"] = only_b
        out[f"{task}_p"] = mcnemar_exact(only_a, only_b)
        idx = rng.integers(0, len(ids), size=(n_boot, len(ids)))
        boot_diff += 100 * (xa[idx].mean(axis=1) - xb[idx].mean(axis=1)) / len(TASKS)
    out["avg_a"] = sum(out[f"{t}_a"] for t in TASKS) / len(TASKS)
    out["avg_b"] = sum(out[f"{t}_b"] for t in TASKS) / len(TASKS)
    out["avg_diff"] = out["avg_a"] - out["avg_b"]
    out["ci_low"], out["ci_high"] = (float(x) for x in np.percentile(boot_diff, [2.5, 97.5]))
    out["significant"] = out["ci_low"] > 0 or out["ci_high"] < 0
    return out


def auto_pairs(results):
    names = {p.name for p in Path(results).iterdir() if p.is_dir()}
    pairs = []
    for n in sorted(names):
        if n.endswith("__ref-instruct"):
            twin = n[: -len("__ref-instruct")] + "__ref-base"
            if twin in names:
                pairs.append((n, twin))
    return pairs


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--results", default="results")
    p.add_argument("--pairs", nargs="+", default=["auto"],
                   help="'auto', or NAME_A:NAME_B pairs (folder names in --results)")
    p.add_argument("--out", default="stats")
    args = p.parse_args(argv)

    pairs = auto_pairs(args.results) if args.pairs == ["auto"] else [tuple(x.split(":", 1)) for x in args.pairs]
    rows = []
    for a, b in pairs:
        r = compare(args.results, a, b)
        if r is None:
            print(f"skipped {a} vs {b}: per-question files missing")
            continue
        rows.append(r)
    if not rows:
        raise SystemExit("nothing to compare")

    lines = ["| A | B | GSM8K A / B (p) | MBPP A / B (p) | Avg diff | 95% CI | Real? |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r['a']} | {r['b']} "
            f"| {r['gsm8k_a']:.1f} / {r['gsm8k_b']:.1f} ({fmt_p(r['gsm8k_p'])}) "
            f"| {r['mbpp_a']:.1f} / {r['mbpp_b']:.1f} ({fmt_p(r['mbpp_p'])}) "
            f"| {r['avg_diff']:+.2f} | [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] "
            f"| {'yes' if r['significant'] else 'not sure'} |")
    table = "\n".join(lines)
    print(table)
    Path(f"{args.out}.md").write_text(
        "Paired tests on the same questions. p = exact McNemar test per task; CI = 95% bootstrap "
        "interval of the difference in (GSM8K + MBPP) / 2, in points. \"Real?\" = the interval "
        "excludes zero.\n\n" + table + "\n")
    with open(f"{args.out}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nWrote {args.out}.md and {args.out}.csv")


if __name__ == "__main__":
    main()

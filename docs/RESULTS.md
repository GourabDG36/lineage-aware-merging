# Results

Qwen2.5-1.5B family. Evaluation: GSM8K and MBPP, first 200 test items each, greedy decoding,
float16, Kaggle T4. About ±3 points per score. Phase 3a was run twice and gave identical
scores.

## Parent models

| Model | Hugging Face repo | GSM8K | MBPP |
|---|---|---|---|
| Instruct | Qwen/Qwen2.5-1.5B-Instruct | 75.0 | 38.0 |
| qwq | micaebe/Qwen2.5-1.5B-Instruct-QwQ | 71.0 | 45.0 |
| mbpp | jahyungu/Qwen2.5-1.5B-Instruct_mbpp | 65.5 | 43.5 |
| business | joyboy5656n/business-assistant-llm | 60.5 | 39.5 |
| legal | Farhanabdul12/legal-qwen2.5-1.5b-finetuned | 60.0 | 38.0 |
| coder | Qwen/Qwen2.5-Coder-1.5B-Instruct | 50.0 | 52.5 |
| math | Qwen/Qwen2.5-Math-1.5B-Instruct | 85.0 | 24.5 |

## Family tree from weights (lineage.py, 10 checkpoints, CPU, 851 s)

Links 9/9 correct; parents 8/9 correct. The only miss is the direction between Qwen2.5-1.5B
and Qwen2.5-Math-1.5B (two pre-trained checkpoints).

Distance from Instruct: mbpp 0.0015, legal 0.0040, qwq 0.0052, business 0.0070.
Instruct from the base: 0.0123. Coder-Instruct from Coder base: 0.0145. Math-Instruct from
Math base: 0.1427. Coder family ~0.97 and Math family ~1.22 from the base.

Task-vector cosine between sibling pairs: 0.80-0.94 measured from the base,
0.0001-0.0054 measured from Instruct.

## Base choice: recovered ancestor (Instruct) vs the usual base

Score = (GSM8K + MBPP) / 2.

| Merge set | TA sum, Instruct | TA sum, base | Gain | TIES, Instruct | TIES, base | Gain |
|---|---|---|---|---|---|---|
| qwq+mbpp | 70.0/43.0 | 62.0/31.0 | +10.00 | 72.0/45.5 | 71.0/43.5 | +1.50 |
| qwq+business | 69.5/45.5 | 40.0/37.0 | +19.00 | 75.5/46.5 | 68.0/42.5 | +5.75 |
| mbpp+legal | 58.0/42.5 | 51.0/28.0 | +10.75 | 59.0/45.0 | 62.5/39.5 | +1.00 |
| business+legal | 54.5/37.0 | 41.0/26.5 | +12.00 | 60.0/37.0 | 68.0/40.5 | −5.75 |
| qwq+mbpp+business | 68.0/48.0 | 6.5/0.0 | +54.75 | 73.5/44.0 | 69.0/44.0 | +2.25 |

## Distance gate: stepping from Instruct towards Coder

| Step | GSM8K | MBPP | Answers hitting the token limit (GSM8K / MBPP) |
|---|---|---|---|
| 0% (Instruct) | 75.0 | 38.0 | – |
| 5% | 67.0 | 42.0 | 0 / 0 |
| 10% | 67.5 | 40.5 | 3 / 0 |
| 20% | 61.0 | 34.5 | 17 / 1 |
| 30% | 44.0 | 26.5 | 199 / 200 |
| 50% | 0.0 | 0.0 | – |
| 100% (Coder) | 50.0 | 52.5 | – |

## Merges of distant models (base = Qwen2.5-1.5B), all collapsed

| Merge | GSM8K | MBPP |
|---|---|---|
| TA, coder+instruct | 0.0 | 0.0 |
| TA, coder+math | 3.5 | 0.0 |
| TIES, coder+math | 2.0 | 0.0 |
| TA, coder+qwq | 0.0 | 0.0 |
| TA, math+instruct | 1.5 | 0.0 |
| TA, math+mbpp | 1.0 | 0.0 |

## Merges of Instruct fine-tunes from Instruct (phase 2)

| Merge | GSM8K | MBPP |
|---|---|---|
| TA, business+legal | 66.5 | 38.0 |
| TIES, business+legal | 60.0 | 37.0 |
| TA, mbpp+business | 68.0 | 44.0 |
| TIES, mbpp+business | 62.5 | 47.0 |
| TA, mbpp+legal | 65.5 | 42.0 |
| TIES, mbpp+legal | 59.0 | 45.0 |
| TA, qwq+business | 69.5 | 42.0 |
| TIES, qwq+business | 75.5 | 46.5 |
| TA, qwq+legal | 72.5 | 39.5 |
| TIES, qwq+legal | 73.0 | 39.5 |
| DARE, qwq+mbpp | 77.0 | 41.0 |
| Iso-C, qwq+mbpp | 70.5 | 40.5 |
| TA, qwq+mbpp | 72.0 | 42.5 |

## Pre-merge predictors of collapse (12 pairs, 5 collapsed)

| Predictor | AUROC |
|---|---|
| Distance from the base, max ‖τ‖/‖W_base‖ | 1.00 |
| Variance score σ (arXiv 2610.03199) | 1.00 |
| Cancellation ratio ρ | 0.94 |
| Norm ratio | 0.91 |
| Task-vector cosine | 0.86 |
| Coherence ratio | 0.86 |
| Principal angles below chance | 0.63 |

## Is the gain real? Paired significance tests (stats.py)

Same 200 GSM8K and 200 MBPP questions for both models. p = exact McNemar test; interval = 95% bootstrap interval of the difference in (GSM8K + MBPP) / 2.

| Merge (Qwen) | From Instruct | From base | Gain | 95% interval |
|---|---|---|---|---|
| TA sum, qwq+mbpp | 70.0 / 43.0 | 62.0 / 31.0 | +10.00 | +5.00 to +15.00 |
| TA sum, qwq+business | 69.5 / 45.5 | 40.0 / 37.0 | +19.00 | +14.00 to +24.00 |
| TA sum, mbpp+legal | 58.0 / 42.5 | 51.0 / 28.0 | +10.75 | +5.25 to +16.25 |
| TA sum, business+legal | 54.5 / 37.0 | 41.0 / 26.5 | +12.00 | +6.75 to +17.50 |
| TA sum, qwq+mbpp+business | 68.0 / 48.0 | 6.5 / 0.0 | +54.75 | +50.00 to +59.75 |
| TIES, qwq+mbpp | 72.0 / 45.5 | 71.0 / 43.5 | +1.50 | −2.75 to +5.75 |
| TIES, qwq+mbpp+business | 73.5 / 44.0 | 69.0 / 44.0 | +2.25 | −1.50 to +6.00 |

All five Task Arithmetic gains are real (the interval is above zero). The TIES differences on Qwen are within noise.

## Second model family: SmolLM2-1.7B (second_family.py)

The fine-tunes were picked automatically: the most downloaded full fine-tunes of SmolLM2-1.7B-Instruct with matching weights, skipping same-name mirrors. ft1 = puettmann/SmolMaestra-1.7b-Translation, ft2 = dleemiller/Penny-1.7B, ft3 = ramankrishna10/npc-fast-1.7b, ft4 = kurcontko/mnemotree-leaf-v1.

**Family tree from weights:** 5/5 parents and 5/5 edges correct, root correct. Distance from Instruct: ft1 0.057, ft2 0.0005, ft3 0.0046, ft4 0.0029. Instruct is 0.062 from the base (Qwen: 0.012).

**Base Checker:** WRONG_BASE for the base config (task-vector cosine 0.82 from the base vs 0.00 from Instruct); OK for the Instruct config.

**Accuracy (GSM8K / MBPP):** Instruct 41.5 / 37.0; ft1 1.0 / 10.5; ft2 39.0 / 32.0; ft3 19.5 / 29.0.

| Merge | From Instruct | From base | Gain | 95% interval |
|---|---|---|---|---|
| TA sum, ft1+ft2 | 1.5 / 12.5 | 0.5 / 0.0 | +6.75 | +4.25 to +9.25 |
| TA sum, ft1+ft2+ft3 | 2.5 / 26.5 | 0.0 / 0.0 | +14.50 | +11.25 to +17.76 |
| TIES, ft1+ft2+ft3 | 30.0 / 36.5 | 27.5 / 16.0 | +11.50 | +6.75 to +16.25 |

From the base, every merge is worse, and all three gaps are significant. The TA sums from the base answer almost nothing (about 13 tokens per answer). The TIES merge from the base runs to the token limit on 196 of 200 MBPP questions.

Unlike Qwen, TIES is not robust here. SmolLM2's Instruct update is five times larger than Qwen's (6.2% vs 1.2% of the weights), so trimming and sign election cannot remove the repeated copy.

The TA sums from Instruct are weak in absolute terms because ft1 (a translation model) has itself lost maths and coding (1.0 / 10.5), and a plain sum keeps all of its change. The base choice is still the difference between a weak model and an empty one.

## A real public merge checked from its weights: bunnycore/Phi-2-OmniMatrix

The audit could not judge this merge from metadata: task_arithmetic on base microsoft/phi-2, four ingredients with weight 1 each and no normalisation, so any shared ancestor would be counted 4 times. Two ingredients have no base_model on their cards, and one ingredient has no card at all. Checked on 8 Dec 2026 with `preflight.py` and `base_checker.py` (Kaggle CPU, 15 min for the weight pass, 6 models, 192 matrices each).

- **One ingredient no longer exists.** minghaowu/phi-2-OpenHermes-2.5 has been deleted from the Hub, so the published recipe can no longer be rebuilt. The check used the three that remain (`examples/phi2_omnimatrix_available.yml`).
- **The weights fill in the missing lineage.** layla-v1-chatml (0.0059 from phi-2) and code-instruct (0.0025) are direct fine-tunes of phi-2. Their cards do not say so.
- **The weights see that L-MChat-Small is a merge.** It sits between the two models its recipe names, phi-2-orange-v2 (0.0225) and Einstein-v4-phi2 (0.0228).
- **Verdict: OK.** phi-2 is the right base. Measured from phi-2, the task vectors of the three ingredients are independent (pair cosines 0.077, 0.002, 0.003), so nothing is counted more than once.

| Candidate base | Largest distance to an ingredient | Pair cosines of the ingredients |
|---|---|---|
| microsoft/phi-2 | 0.0236 | 0.077, 0.002, 0.003 |
| Weyaxi/Einstein-v4-phi2 (a fine-tune of phi-2) | 0.0228 | 0.065, 0.078, 0.506 |
| rhysjones/phi-2-orange-v2 | 0.0451 | 0.939, 0.940, 0.986 |

**What this run fixed in the tool.** The first version chose Einstein-v4-phi2 as the "closest common ancestor", because it lies on the tree path and its largest distance is slightly smaller. Einstein is a child of phi-2, not an ancestor of the other ingredients, and the cosines show it (0.506 for the layla and code-instruct pair). The reference rule now prefers, among close nodes, the one from which the task vectors share nothing (lowest mean cosine). The Qwen and SmolLM2 results are unchanged, and a regression test was added.

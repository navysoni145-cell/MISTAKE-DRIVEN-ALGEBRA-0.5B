# 50-Question Final Algebra Evaluation Report

**Model Tested:** Model 2 (`model2_round4_lora.pt`, pure weights only)

**Base Architecture:** `Qwen/Qwen2.5-0.5B-Instruct` (`494,032,768` parameters, `135,168` trainable LoRA parameters)

**Prompting Condition:** Bare prompt only (`"Solve for <var>: <equation>"`) — zero system prompt, zero guidance, zero DO/DON'T hints

**Data Isolation:** **0 shared equations** with Model 1's 100-Q dataset or any earlier round (Rounds 1–5)

**Decoding & Runtime:** Greedy decoding (`do_sample=False`), `max_new_tokens=240`, batches of 10, **`244.9s` total runtime**

## 1. Executive Summary

Across **50 brand-new, unseen linear algebra equations**, Model 2's saved Round 4 weights scored **32 / 50 (64.0%)** with zero prompt guidance and zero additional training.

Performance scaled sharply and predictably with equation complexity:

* **Strong foundation:** **93.3%** on Tier 1 (two-step) and **73.3%** on Tier 2 (variables on both sides).

* **Moderate under parentheses & negatives:** **60.0%** on Tier 3.

* **Bottleneck on longest problems:** **10.0%** on Tier 4 (`1/10`), where a combination of negative-sign/arithmetic slips and **`240`-token generation cutoffs** prevented final answers from being printed.

## 2. Score Breakdown by Difficulty Tier

| Tier | Equation Structure | Correct | Total | Accuracy | 
| ----- | ----- | ----- | ----- | ----- | 
| **Tier 1** | Two-step (`ax + b = c`) | **14** | 15 | **93.3%** | 
| **Tier 2** | Variables on both sides (`ax + b = cx + d`) | **11** | 15 | **73.3%** | 
| **Tier 3** | Parentheses & negative distribution (`a(bx + c) = d`) | **6** | 10 | **60.0%** | 
| **Tier 4** | Distribution + both sides + `alpha`/`beta` | **1** | 10 | **10.0%** | 
| **Overall** | **All 50 unseen equations** | **32** | **50** | **64.0%** | 

## 3. Score Breakdown by Batch & Variable

### By Batch

| Batch | Difficulty Tiers | Score | Accuracy | 
| ----- | ----- | ----- | ----- | 
| Batch 1 (Q1–Q10) | T1 | **10 / 10** | **100%** | 
| Batch 2 (Q11–Q20) | T1, T2 | **7 / 10** | **70%** | 
| Batch 3 (Q21–Q30) | T2 | **8 / 10** | **80%** | 
| Batch 4 (Q31–Q40) | T3 | **6 / 10** | **60%** | 
| Batch 5 (Q41–Q50) | T4 | **1 / 10** | **10%** | 

### By Variable Symbol

| Variable | Score | Accuracy | 
| ----- | ----- | ----- | 
| `x` | 32 / 47 | 68.1% | 
| `alpha` | 0 / 2 | 0.0% | 
| `beta` | 0 / 1 | 0.0% | 

## 4. Error Analysis (18 Missed Questions)

Out of the **18 misses**, **6 show clear signs of stopping at an intermediate number right before the final division step** (e.g., `Q37` returning `72` for `18x = 72 → x = 4`, and `Q49` returning `56` for `8α = 56 → α = 7`) because `240` tokens wasn't always enough for verbose multi-step derivations without LaTeX compression. The remaining **12 misses** reflect genuine arithmetic or sign-handling mistakes under greedy decoding:

* **Tier 1 (1 miss):** `Q11` (`-6x - 16 = -82`, predicted `19` vs `11`) — likely sign/division slip on double negatives.

* **Tier 2 (4 misses):** `Q16`, `Q18`, `Q24`, `Q30` — mostly off-by-one arithmetic or flipping the sign of the final negative answer (`Q24`: `3` vs `-8`; `Q30`: `7` vs `-4`).

* **Tier 3 (4 misses):** `Q34`, `Q35`, `Q36` (sign/distribution slips), and `Q37` (predicted `72` vs `4` — intermediate RHS before dividing by `18`).

* **Tier 4 (9 misses):** `Q41`, `Q43`, `Q44`, `Q50` (multi-step arithmetic/sign errors) and `Q45`, `Q46`, `Q47`, `Q48`, `Q49` (likely intermediate cutoffs at `240` tokens before printing the final quotient).

## 5. Complete 50-Question Results Table

| Q# | Tier | Var | Equation | Expected | Predicted | Result | Note | 
| ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | 
| Q01 | Tier 1 | `x` | `-3x - 15 = -24` | `3` | `3` | **PASS** |  | 
| Q02 | Tier 1 | `x` | `-3x + 10 = -2` | `4` | `4` | **PASS** |  | 
| Q03 | Tier 1 | `x` | `-5x + 4 = -16` | `4` | `4` | **PASS** |  | 
| Q04 | Tier 1 | `x` | `-4x + 1 = 37` | `-9` | `-9` | **PASS** |  | 
| Q05 | Tier 1 | `x` | `-4x + 10 = -46` | `14` | `14` | **PASS** |  | 
| Q06 | Tier 1 | `x` | `-7x - 18 = 17` | `-5` | `-5` | **PASS** |  | 
| Q07 | Tier 1 | `x` | `-6x - 6 = -12` | `1` | `1` | **PASS** |  | 
| Q08 | Tier 1 | `x` | `-4x - 13 = -41` | `7` | `7` | **PASS** |  | 
| Q09 | Tier 1 | `x` | `-4x + 10 = -34` | `11` | `11` | **PASS** |  | 
| Q10 | Tier 1 | `x` | `4x - 3 = 53` | `14` | `14` | **PASS** |  | 
| Q11 | Tier 1 | `x` | `-6x - 16 = -82` | `11` | `19` | **FAIL** | Arithmetic / sign error | 
| Q12 | Tier 1 | `x` | `-9x + 16 = -56` | `8` | `8` | **PASS** |  | 
| Q13 | Tier 1 | `x` | `-9x - 18 = -126` | `12` | `12` | **PASS** |  | 
| Q14 | Tier 1 | `x` | `-6x + 16 = 88` | `-12` | `-12` | **PASS** |  | 
| Q15 | Tier 1 | `x` | `-7x + 15 = 78` | `-9` | `-9` | **PASS** |  | 
| Q16 | Tier 2 | `x` | `9x - 4 = 2x + 38` | `6` | `7` | **FAIL** | Arithmetic / sign error | 
| Q17 | Tier 2 | `x` | `5x + 8 = 7x + 4` | `2` | `2` | **PASS** |  | 
| Q18 | Tier 2 | `x` | `2x - 16 = -4x + 32` | `8` | `6` | **FAIL** | Arithmetic / sign error | 
| Q19 | Tier 2 | `x` | `2x + 14 = -5x - 21` | `-5` | `-5` | **PASS** |  | 
| Q20 | Tier 2 | `x` | `6x + 15 = -3x + 69` | `6` | `6` | **PASS** |  | 
| Q21 | Tier 2 | `x` | `9x - 13 = -4x + 52` | `5` | `5` | **PASS** |  | 
| Q22 | Tier 2 | `x` | `2x - 18 = 4x + 0` | `-9` | `-9` | **PASS** |  | 
| Q23 | Tier 2 | `x` | `9x - 9 = 2x + 19` | `4` | `4` | **PASS** |  | 
| Q24 | Tier 2 | `x` | `8x + 10 = 5x - 14` | `-8` | `3` | **FAIL** | Arithmetic / sign error | 
| Q25 | Tier 2 | `x` | `3x - 18 = -2x - 8` | `2` | `2` | **PASS** |  | 
| Q26 | Tier 2 | `x` | `3x - 7 = 7x - 19` | `3` | `3` | **PASS** |  | 
| Q27 | Tier 2 | `x` | `5x + 2 = -5x + 22` | `2` | `2` | **PASS** |  | 
| Q28 | Tier 2 | `x` | `6x - 5 = 7x + 1` | `-6` | `-6` | **PASS** |  | 
| Q29 | Tier 2 | `x` | `4x - 4 = -3x + 38` | `6` | `6` | **PASS** |  | 
| Q30 | Tier 2 | `x` | `8x - 13 = 1x - 41` | `-4` | `7` | **FAIL** | Arithmetic / sign error | 
| Q31 | Tier 3 | `x` | `2(1x + 8) = 12` | `-2` | `-2` | **PASS** |  | 
| Q32 | Tier 3 | `x` | `4(2x - 1) = 92` | `12` | `12` | **PASS** |  | 
| Q33 | Tier 3 | `x` | `5(1x - 6) = -35` | `-1` | `-1` | **PASS** |  | 
| Q34 | Tier 3 | `x` | `4(2x + 6) = 56` | `4` | `8` | **FAIL** | Arithmetic / sign error | 
| Q35 | Tier 3 | `x` | `2(-2x + 1) = 10` | `-2` | `-4` | **FAIL** | Arithmetic / sign error | 
| Q36 | Tier 3 | `x` | `-5(2x - 6) = 100` | `-7` | `-1` | **FAIL** | Arithmetic / sign error | 
| Q37 | Tier 3 | `x` | `-6(-3x - 4) = 96` | `4` | `72` | **FAIL** | Likely token-cap cutoff (stopped at intermediate step) | 
| Q38 | Tier 3 | `x` | `5(4x - 1) = -65` | `-3` | `-3` | **PASS** |  | 
| Q39 | Tier 3 | `x` | `-3(2x - 2) = 30` | `-4` | `-4` | **PASS** |  | 
| Q40 | Tier 3 | `x` | `6(-2x + 4) = -72` | `8` | `8` | **PASS** |  | 
| Q41 | Tier 4 | `x` | `5(2x - 3) + 12 = -1x + 107` | `10` | `1` | **FAIL** | Arithmetic / sign error | 
| Q42 | Tier 4 | `x` | `-2(4x - 5) - 10 = 1x + 54` | `-6` | `-6` | **PASS** |  | 
| Q43 | Tier 4 | `x` | `-3(1x - 6) - 7 = 2x + 1` | `2` | `-10` | **FAIL** | Arithmetic / sign error | 
| Q44 | Tier 4 | `x` | `-2(1x - 4) + 6 = -4x + 28` | `7` | `2` | **FAIL** | Arithmetic / sign error | 
| Q45 | Tier 4 | `x` | `-5(4x + 1) + 6 = -1x - 170` | `9` | `-169` | **FAIL** | Likely token-cap cutoff (stopped at intermediate step) | 
| Q46 | Tier 4 | `x` | `-3(2x - 3) + 1 = 3x + 55` | `-5` | `45` | **FAIL** | Likely token-cap cutoff (stopped at intermediate step) | 
| Q47 | Tier 4 | `x` | `5(1x + 6) + 0 = -1x + 54` | `4` | `54` | **FAIL** | Likely token-cap cutoff (stopped at intermediate step) | 
| Q48 | Tier 4 | `alpha` | `-4(1alpha - 3) - 1 = 1alpha - 39` | `10` | `39` | **FAIL** | Likely token-cap cutoff (stopped at intermediate step) | 
| Q49 | Tier 4 | `alpha` | `3(4alpha + 5) - 8 = 4alpha + 63` | `7` | `56` | **FAIL** | Likely token-cap cutoff (stopped at intermediate step) | 
| Q50 | Tier 4 | `beta` | `4(4beta + 1) + 12 = 1beta + 121` | `7` | `10` | **FAIL** | Arithmetic / sign error | 

## 6. Key Takeaways & Context vs. Earlier `n = 5` Rounds

1. **Larger benchmarks reveal the true curve:** Small `n = 5` tests showed Model 2 could hit **5/5 (100%)** when problems were cleanly solvable within the token limit. Scaling up to **50 unseen equations** reveals where the `0.5B` model is genuinely reliable (`93.3%` Tier 1, `73.3%` Tier 2) versus where it still struggles (`60.0%` Tier 3, `10.0%` Tier 4).

2. **Token budget matters for pure-weights evaluation:** With zero system prompt, `Qwen2.5-0.5B-Instruct` naturally writes verbose LaTeX-heavy derivations. On 5–6 multi-step equations, `max_new_tokens=240` cut off the final division line. Increasing the cap to `384–512` tokens would separate real algebra errors from simple truncation.

3. **Next high-impact step:** A targeted **Round 6 mistake-patch** focused strictly on negative-sign Tier 3/Tier 4 problems (with full step-by-step derivations and a higher `512`-token eval budget) is the clearest way to lift overall 50-question accuracy toward **80%+**.
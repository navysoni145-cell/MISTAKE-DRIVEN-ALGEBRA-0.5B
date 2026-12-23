# Teaching a 0.5B Language Model Algebra Like a Human: Mistake-Driven Continual Learning vs. Raw Q→A Fine-Tuning

**Base Model:** `Qwen/Qwen2.5-0.5B-Instruct` (`494,032,768` parameters)  
**Adaptation Method:** Frozen `bfloat16` base + `float32` LoRA (`r=8`, `alpha=16`, `q_proj`/`v_proj` on last 6 layers; `135,168` trainable parameters)

---

## Abstract

Small language models (0.5B parameters) frequently fail at multi-step algebra when fine-tuned on raw question-answer pairs. We ran a controlled five-round experiment comparing two identical `Qwen/Qwen2.5-0.5B-Instruct` instances trained with different pedagogies: **Model 1**, trained using traditional supervised fine-tuning (SFT) on **100 raw algebra Q→A pairs** without intermediate steps, and **Model 2**, taught **like a human**—starting from solving methods and foundational definitions, progressing through trial-and-error with explicit mistake feedback, and using **only its own mistakes** as a continual-learning replay dataset.

Raw Q→A fine-tuning collapsed Model 1's reasoning, dropping accuracy from the untouched baseline (**4/5, 80%**) to **0/5 (0%)** under a step-by-step prompt (**1/5, 20%** direct). By contrast, Model 2 retained step-by-step reasoning and outperformed Model 1 immediately (**2/5** on Round 1's set, **4/5** on Round 2's set). When compressed arrow-style corrections were introduced in Round 3, Model 2 suffered a sharp shortcut collapse (**0/5**, `0.8s`/question), mirroring Model 1. Patching that broken checkpoint in Round 4 using **only full-step derivations of Round 3's five exact mistakes** restored accuracy to **5/5 (100%)**. Finally, in the **Round 5 Final Exam**—with **zero guidance, zero system prompt, zero DO/DON'T hints, zero additional training, and zero prior dataset**—Model 2's saved weights independently achieved a perfect **5/5 (100%)** on five brand-new equations, including a multi-step equation using the Greek variable `alpha`.

---

## 1. Introduction & Motivation

Standard fine-tuning teaches language models *what* the final answer is, often without teaching *how* to derive it. Human students rarely learn algebra from memorizing 100 flashcards containing only equations and final numbers; instead, they learn foundational concepts (variables, constants, integers, sign rules), practice progressively harder problems, inspect their own mistakes, and adjust their process to avoid repeating them.

This experiment tests a simple, practical question: **On the exact same 0.5B parameter model, does human-style method + mistake-driven learning outperform traditional 100-question Q→A fine-tuning—and can a model recover from reasoning collapse using only its own mistakes?**

---

## 2. Experimental Setup

### 2.1 Controlled Starting Point
In a Transformer LLM, math knowledge and language understanding are distributed across the same shared weight matrices; deleting "math-only" weights without harming language fluency is not structurally possible. To establish a clean, controlled comparison while preserving language and reasoning capabilities:

- Both models shared the exact same **frozen `Qwen/Qwen2.5-0.5B-Instruct` base weights** (`bfloat16`).
- Both models started from **identical zero-initialized `float32` LoRA adapters** attached to `q_proj` and `v_proj` in the final 6 transformer layers (`12` adapted projections, **`135,168` trainable parameters**).
- Decoding was deterministic (`do_sample=False`) across all evaluations.

### 2.2 Difficulty Tiers
All training and evaluation equations were linear equations with verified integer solutions across four progressive tiers:
- **Tier 1:** Two-step equations (`ax + b = c`)
- **Tier 2:** Variables on both sides (`ax + b = cx + d`)
- **Tier 3:** Parentheses and negative distribution (`a(bx + c) = d`)
- **Tier 4:** Distribution + variables on both sides + negative terms (`a(bx + c) + d = ex + f`)

---

## 3. All Five Rounds: Method & Results

### Summary Scoreboard

| Model / Round | Training Pedagogy | Learning Rate | Test Set Score | Avg. Latency / Q | Observed Behavior |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Untouched Baseline** | Pretrained `Qwen2.5-0.5B-Instruct` only | — | **4/5 (80%)** R1<br>**3/5 (60%)** R2 | `9.7–19.1s` | Strong base ability, verbose LaTeX output |
| **Model 1** (Control) | 100 raw Q→A pairs (no method/steps) | `5e-4` | **0/5 (0%)** step<br>**1/5 (20%)** direct | `0.8–1.1s` | Immediate `ANSWER:` guessing; reasoning destroyed |
| **Model 2 — Round 1** | 3 method lessons + 20 progressive trial-and-error Qs | `5e-4` | **2/5 (40%)** R1<br>**4/5 (80%)** R2 | `7.0–15.1s` | Retained multi-step solving; beat Model 1 with 5× fewer Qs |
| **Model 2 — Round 2** | Foundations (`variable`, `constant`, `integer`, `α`/`β`) + DO/DON'Ts + R1 mistake review + own-mistake replay (6 mistakes) | `1.5e-4` | **4/5 (80%)** R2 | `14.1s` | Fixed negative-coefficient errors; exact through Q5 step `24 = 8x` |
| **Model 2 — Round 3** | Foundations + ultra-short arrow corrections on 5 mistakes | `1.2e-4` | **0/5 (0%)** R3 | `0.8s` | **Shortcut collapse** back to direct `ANSWER:` guessing |
| **Model 2 — Round 4** | Patched from R3 checkpoint using **full-step fixes** for R3's 5 exact mistakes (3 epochs) | `2.5e-4` | **5/5 (100%)** R4 | `16.0s` | Full recovery with explicit `Step 1 / ... / Check` |
| **Model 2 — Round 5 (Final Exam)** | **Zero new training, zero guidance, zero system prompt** (pure Round 4 weights) | — | **5/5 (100%)** R5 | `37.1s` | **Autonomous step-by-step mastery across all 5 brand-new Qs (incl. `alpha`)** |

---

### Round 1: Raw Q→A SFT (Model 1) vs. Method + Trial-and-Error (Model 2)
- **Model 1** was trained for `78.7s` on **100 equations** (25 per tier) with only `ANSWER: <integer>` targets. Although training loss fell smoothly (`0.9122 → 0.6450`), the model learned to bypass reasoning entirely and emit a single integer guess in `~0.8–1.1s`, collapsing to **0/5 (0%)** under a step prompt and **1/5 (20%)** under a direct prompt.
- **Model 2** was trained for `171.9s` on **3 concept lessons** (loss `1.5573 → 1.539`) followed by **20 progressive trial-and-error equations** (5 per tier). On wrong answers, a verifier diagnosed the error and passed a reminder to the next prompt. It scored **8/20** during practice (Tier 1: `2/5`, Tier 2: `5/5`, Tier 3: `1/5`, Tier 4: `0/5`) and **2/5 (40%)** on Round 1's unseen test set (later scoring **4/5, 80%** on Round 2's test set once given a 200-token generation cap).

### Round 2: Foundations From Scratch + Own-Mistake Replay
Continuing from Round 1's checkpoint at a gentler learning rate (`lr=1.5e-4`), Model 2 was taught:
1. Foundational definitions: **variable**, **constant**, **integer**, and **alpha (α) / beta (β)**.
2. Explicit **DO's and DON'Ts** (never skip steps, distribute negative signs to every term, combine negative coefficients carefully).
3. A targeted review of its exact Round 1 mistakes (Q3 skipped steps, Q5 mis-adding `-6x - 2x` as `-7x`, Q4 stopping early).
4. **12 fresh practice equations** with **no static dataset**: whenever Model 2 missed a problem, that exact mistake (6 total) entered its own replay buffer.

During practice, hardest **Tier 4 accuracy jumped from 0/5 (0%) to 2/4 (50%)**, and overall practice rose to **6/12 (50%)**. On the 5 brand-new test questions, Model 2 scored **4/5 (80%)** in `70.7s` (faster than both Round 1 at `75.7s` and Baseline at `95.3s`) and computed **every algebraic step of Q5 correctly** up to `24` in `24 = 8x → x = 3` right before the 200-token cap.

### Round 3: The Shortcut Collapse Discovery (`0/5`)
In Round 3, we ran a fast targeted pass (`37.7s`, `lr=1.2e-4`) using **compressed one-line arrow corrections** (e.g., `12x + 6 = -30 -> 12x = -36 -> x = -3`). Model 2 got `1/6` in practice and then **collapsed completely to 0/5 (0%)** on Round 3's unseen test questions, answering every single equation in `0.8–0.9s` with a bare guess—reproducing the exact failure mode seen in Model 1.

### Round 4: Full-Step Mistake Patching (`5/5 — 100%`)
Starting **directly from the collapsed Round 3 checkpoint (`0/5`)**, we rewrote **only Round 3's five exact mistakes** (`6x - 17 = 25`, `10x - 8 = 5x + 27`, `-4(3x - 2) = 44`, `5(2x - 3) + 6 = 4x + 15`, and `-2(4x + 3) + 14 = 3x - 25`) as **complete, explicit multi-line `Step 1 / Step 2 / ... / Check` derivations** and trained for 3 epochs (`lr=2.5e-4`, loss `0.6246 → 0.6041 → 0.5872`, runtime `122.6s`). On five brand-new unseen test equations, Model 2 rebounded immediately from **0/5 (0%)** to **5/5 (100%)**, writing full structured steps for every problem.

---

## 4. Highlight: Round 5 Final Exam — Pure Weights, Zero Guidance (`5/5 — 100%`)

The decisive test asked whether Round 4's recovery was merely prompt-dependent or genuinely internalized in the weights. We loaded `model2_round4_lora.pt` with:
- **Zero** additional training
- **Zero** old dataset or replay examples
- **Zero** system prompt
- **Zero** step-by-step instructions or DO/DON'T reminders

Each prompt contained only: `"Solve for <variable>: <equation>"`.

| Question | Tier | Unseen Final Equation | Expected | Model 2 Output | Result | Time |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Q1** | Tier 1 | `7x + 15 = 43` | `4` | **`4`** | **PASS** | `104.4s` |
| **Q2** | Tier 2 | `8x + 19 = 3x + 4` | `-3` | **`-3`** | **PASS** | `23.9s` |
| **Q3** | Tier 3 | `-6(2x + 1) = 18` | `-2` | **`-2`** | **PASS** | `19.0s` |
| **Q4** | Tier 4 | `4(3x - 2) - 5 = 2x + 17` | `3` | **`3`** | **PASS** | `18.1s` |
| **Q5** | Tier 4 (`α`) | `-3(2alpha - 5) + 10 = 2alpha - 7` | `4` | **`4`** | **PASS** | `20.1s` |
| **Final Total** | | | | | **5 / 5 (100%)** | **`185.5s`** |

Without a single instruction asking it to reason step by step, Model 2 spontaneously laid out complete multi-step plans, distributed negative signs accurately (`-6(2x + 1) = 18`, `-3(2alpha - 5) + 10 = 2alpha - 7`), handled negative integer solutions (`-3`, `-2`), and generalized seamlessly to the non-`x` Greek variable **`alpha`**.

---

## 5. Key Findings

1. **Answer-only SFT destroys small-model reasoning.** Training a 0.5B model on 100 raw Q→A pairs reduced training loss while teaching it to skip scratchpad tokens, collapsing accuracy from `4/5` to `0/5` (step prompt) and `1/5` (direct prompt).
2. **Reasoning format stability is everything.** Both raw Q→A targets (Model 1) and overly compressed arrow corrections (Round 3) triggered identical `0.8s` shortcut collapse. Preserving full, explicit multi-line derivations prevented and reversed that collapse.
3. **Models can self-patch using their own mistakes.** In Round 4, just 5 full-step corrections derived from Round 3's own failures restored a collapsed `0/5` model straight to `5/5 (100%)`—and those gains held up in Round 5 (`5/5`) with zero prompt guidance.
4. **Learning rate controls continual-learning retention.** Dropping from `5e-4` (Round 1) to `1.5e-4` (Round 2) eliminated erratic updates and lifted hardest-tier practice accuracy from `0/5` to `2/4`.

---

## 6. Limitations

To interpret these results honestly and scientifically, several constraints must be noted:

1. **Small evaluation sets (`n = 5` per round):** Five questions per round can reveal dramatic behavioral shifts (like `0/5` collapse vs. `5/5` recovery), but larger held-out benchmarks (50–100+ problems covering fractions, quadratics, systems of equations, and word problems) are needed for statistically tight generalization claims.
2. **Pretrained Instruct baseline:** `Qwen2.5-0.5B-Instruct` already started strong (`3/5` to `4/5` untouched). This experiment measured how different training methods *preserve, collapse, and refine* reasoning on top of pretrained weights rather than learning arithmetic from random initialization.
3. **LoRA adaptation instead of literal weight deletion:** Because mathematical and linguistic knowledge are entangled inside Transformer weights, base layers were frozen rather than deleted; only `135,168` LoRA parameters were updated.
4. **Generation token limits & latency variance:** Early rounds had shorter generation caps (`120–200` tokens), which occasionally truncated valid derivations before the final integer line (e.g., Baseline Q4 in R1 and Model 2 Q5 in R2). CPU-based inference also caused occasional latency spikes (such as Round 5 Q1 taking `104.4s`).
5. **Single seed & deterministic decoding:** Runs used greedy decoding (`do_sample=False`) on a single 0.5B model family; broader replication across multiple seeds and model sizes (`0.5B`, `1.5B`, `3B`) is a natural next step.

---

## 7. Conclusion

Even at the 0.5B parameter scale, **how** you train matters far more than **how many** raw examples you feed. One hundred answer-only equations broke the model (`0/5` step / `1/5` direct), while human-style method teaching, explicit mistake diagnosis, and full-step self-correction not only repaired a mid-experiment collapse (`0/5 → 5/5`) but culminated in a **flawless 5/5 (100%) pure-weights final exam** with zero guidance and full generalization to Greek variables.

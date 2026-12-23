"""
Algebra Learning Experiment:
Compare two identical 0.5B LLMs (Qwen/Qwen2.5-0.5B-Instruct):
  - Baseline: Frozen pretrained weights (identical starting point).
  - Model 1 (Traditional Q&A SFT): LoRA trained ONLY on 100 Algebra Q->A pairs
    (no formulas, no step-by-step method, no feedback).
  - Model 2 (Human-like Method + Trial-and-Error): Identical LoRA initialization,
    first taught the step-by-step algebra method, then trained on 20 progressive
    questions (easy -> hard) where the model attempts each question, gets explicit
    mistake feedback when wrong, updates on the corrected derivation, and receives
    a reminder on the next question not to repeat the previous mistake.

Note on "deleting all weights except reasoning/language":
In a Transformer LLM, knowledge (math, language, reasoning) is distributed across
the same matrices—there is no isolated set of "math-only" weights to delete
without destroying language understanding. Instead, we keep the base language &
reasoning weights identical and frozen for both models, and train two separate
zero-initialized LoRA adapters (same starting state) so the comparison is fair.
"""

import copy
import json
import math
import os
import random
import re
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

SEED = 42
random.seed(SEED)
torch.manual_seed(SEED)

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
OUT_DIR = "/working_dir/c_6153c0f3f0aad31b/artifacts/file_generation/ttl=63d/output"
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Minimal Zero-Dependency LoRA Implementation
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, r: int = 8, alpha: int = 16):
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad = False
        in_f = base_layer.in_features
        out_f = base_layer.out_features
        self.r = r
        self.scaling = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, in_f, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_f, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        x_f32 = x.float()
        lora_out = (x_f32 @ self.lora_A.T) @ self.lora_B.T
        return base_out + (lora_out * self.scaling).to(base_out.dtype)


def attach_lora(model: nn.Module, target_names=("q_proj", "v_proj"), r=8, alpha=16, last_n_layers=6):
    """Freeze entire model, then attach identical LoRA adapters on last N layers."""
    for p in model.parameters():
        p.requires_grad = False
    n_layers = len(model.model.layers)
    start_idx = max(0, n_layers - last_n_layers)
    replaced = 0
    for idx in range(start_idx, n_layers):
        attn = model.model.layers[idx].self_attn
        for name in target_names:
            if hasattr(attn, name):
                orig = getattr(attn, name)
                if isinstance(orig, nn.Linear):
                    setattr(attn, name, LoRALinear(orig, r=r, alpha=alpha))
                    replaced += 1
    return replaced


def get_lora_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k}


def load_lora_state(model: nn.Module, state: Dict[str, torch.Tensor]):
    missing, unexpected = model.load_state_dict(state, strict=False)
    return missing, unexpected


def get_trainable_params(model: nn.Module) -> List[nn.Parameter]:
    return [p for p in model.parameters() if p.requires_grad]


# ---------------------------------------------------------------------------
# 2. Exact Algebra Problem Generators (Verified Integer Solutions)
# ---------------------------------------------------------------------------
def make_problem(tier: int, rng: random.Random) -> Dict:
    """
    Generate linear algebra problems across 4 difficulty tiers:
      Tier 1: One-step / two-step (ax + b = c)
      Tier 2: Variables on both sides (ax + b = cx + d)
      Tier 3: Parentheses / distribution (a(bx + c) = d)
      Tier 4: Distribution + variables on both sides + negatives (a(bx + c) + d = ex + f)
    """
    if tier == 1:
        x = rng.randint(-12, 15)
        a = rng.choice([i for i in range(-9, 10) if i not in (0, 1, -1)])
        b = rng.randint(-20, 20)
        c = a * x + b
        eq = f"{a}x {'+' if b >= 0 else '-'} {abs(b)} = {c}"
        steps = (
            f"Step 1: Move the constant {b} to the other side: {a}x = {c} {'-' if b >= 0 else '+'} {abs(b)} = {c - b}.\n"
            f"Step 2: Divide both sides by {a}: x = {c - b} / {a} = {x}.\n"
            f"Check: {a}*({x}) + ({b}) = {a*x + b} = {c}. Correct."
        )
        rule = "Always reverse addition/subtraction first, then divide by the coefficient of x."
    elif tier == 2:
        x = rng.randint(-10, 12)
        a = rng.randint(2, 9)
        c = rng.choice([i for i in range(-5, 9) if i != a and i != 0])
        b = rng.randint(-18, 18)
        d = (a - c) * x + b
        eq = f"{a}x {'+' if b >= 0 else '-'} {abs(b)} = {c}x {'+' if d >= 0 else '-'} {abs(d)}"
        diff = a - c
        rhs = d - b
        steps = (
            f"Step 1: Move {c}x to the left side: ({a} - {c})x {'+' if b >= 0 else '-'} {abs(b)} = {d} -> {diff}x {'+' if b >= 0 else '-'} {abs(b)} = {d}.\n"
            f"Step 2: Move {b} to the right side: {diff}x = {d} - ({b}) = {rhs}.\n"
            f"Step 3: Divide by {diff}: x = {rhs} / {diff} = {x}.\n"
            f"Check: LHS = {a*x + b}, RHS = {c*x + d}. Match!"
        )
        rule = "Combine x terms on one side carefully watching signs, then move constants to the opposite side."
    elif tier == 3:
        x = rng.randint(-9, 12)
        a = rng.choice([i for i in range(-6, 7) if i not in (0, 1, -1)])
        b = rng.choice([i for i in range(-4, 5) if i != 0])
        c = rng.choice([i for i in range(-8, 9) if i != 0])
        d = a * (b * x + c)
        eq = f"{a}({b}x {'+' if c >= 0 else '-'} {abs(c)}) = {d}"
        ab = a * b
        ac = a * c
        rhs = d - ac
        steps = (
            f"Step 1: Distribute {a} to BOTH terms inside parentheses: {ab}x {'+' if ac >= 0 else '-'} {abs(ac)} = {d}.\n"
            f"Step 2: Subtract {ac} from both sides: {ab}x = {d} - ({ac}) = {rhs}.\n"
            f"Step 3: Divide by {ab}: x = {rhs} / {ab} = {x}.\n"
            f"Check: {a}*({b}*({x}) + ({c})) = {d}. Match!"
        )
        rule = "Distribute the outside factor (including its negative sign!) to EVERY term inside the parentheses."
    else:
        x = rng.randint(-8, 10)
        a = rng.choice([i for i in range(-5, 6) if i not in (0, 1, -1)])
        b = rng.choice([i for i in range(1, 5)])
        c = rng.choice([i for i in range(-7, 8) if i != 0])
        d = rng.randint(-12, 12)
        ab = a * b
        e = rng.choice([i for i in range(-5, 6) if i != ab and i != 0])
        f = (ab - e) * x + a * c + d
        eq = f"{a}({b}x {'+' if c >= 0 else '-'} {abs(c)}) {'+' if d >= 0 else '-'} {abs(d)} = {e}x {'+' if f >= 0 else '-'} {abs(f)}"
        ac = a * c
        const_l = ac + d
        coeff = ab - e
        rhs = f - const_l
        steps = (
            f"Step 1: Distribute {a}: {ab}x {'+' if ac >= 0 else '-'} {abs(ac)} {'+' if d >= 0 else '-'} {abs(d)} = {e}x {'+' if f >= 0 else '-'} {abs(f)}.\n"
            f"Step 2: Combine constants on left: {ab}x {'+' if const_l >= 0 else '-'} {abs(const_l)} = {e}x {'+' if f >= 0 else '-'} {abs(f)}.\n"
            f"Step 3: Move {e}x left and {const_l} right: {coeff}x = {f} - ({const_l}) = {rhs}.\n"
            f"Step 4: Divide by {coeff}: x = {rhs} / {coeff} = {x}.\n"
            f"Check: LHS = {a*(b*x+c)+d}, RHS = {e*x+f}. Match!"
        )
        rule = "Distribute first, combine like terms on each side, move x terms together, watch negative signs, then divide."
    return {"tier": tier, "equation": eq, "answer": x, "steps": steps, "rule": rule}


def build_datasets():
    rng_m1 = random.Random(101)
    rng_m2 = random.Random(202)
    rng_test = random.Random(999)

    # Model 1: 100 Q&A pairs across all 4 tiers (NO formulas, NO steps)
    m1_data = []
    for i in range(100):
        tier = (i % 4) + 1
        m1_data.append(make_problem(tier, rng_m1))

    # Model 2: 20 progressive trial-and-error problems (easy -> hard)
    m2_data = []
    tiers_20 = [1]*5 + [2]*5 + [3]*5 + [4]*5
    for t in tiers_20:
        m2_data.append(make_problem(t, rng_m2))

    # 5 unseen test questions (1 easy, 1 medium, 1 distribution, 2 hard multi-step)
    test_questions = [
        {"tier": 1, "equation": "7x - 19 = 30", "answer": 7},
        {"tier": 2, "equation": "9x - 14 = 4x + 21", "answer": 7},
        {"tier": 3, "equation": "-4(2x - 5) = 36", "answer": -2},
        {"tier": 4, "equation": "3(2x - 7) + 4 = 2x + 11", "answer": 7},
        {"tier": 4, "equation": "-2(3x + 4) + 10 = 2x - 14", "answer": 2},
    ]
    return m1_data, m2_data, test_questions


# ---------------------------------------------------------------------------
# 3. Helper: Tokenization, Causal LM Loss on Assistant Span, & Parsing
# ---------------------------------------------------------------------------
def compute_completion_loss(model, tok, prompt: str, completion: str) -> torch.Tensor:
    full_text = prompt + completion + tok.eos_token
    prompt_ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids
    full_ids = tok(full_text, return_tensors="pt", add_special_tokens=False).input_ids
    prompt_len = prompt_ids.shape[1]
    labels = full_ids.clone()
    labels[:, :prompt_len] = -100
    outputs = model(input_ids=full_ids, labels=labels)
    return outputs.loss


def extract_answer(text: str) -> Optional[int]:
    # Priority 1: explicit ANSWER: <int>
    m = re.findall(r"ANSWER\s*[:=]\s*(?:x\s*=\s*)?(-?\d+)", text, flags=re.IGNORECASE)
    if m:
        return int(m[-1])
    # Priority 2: x = <int>
    m = re.findall(r"\bx\s*=\s*(-?\d+)\b", text, flags=re.IGNORECASE)
    if m:
        return int(m[-1])
    # Priority 3: last standalone integer
    m = re.findall(r"-?\d+", text)
    if m:
        return int(m[-1])
    return None


def diagnose_mistake(prob: Dict, pred: Optional[int], gen_text: str) -> str:
    if pred is None:
        return f"Format mistake: you did not produce a clear integer answer. Always finish with 'ANSWER: {prob['answer']}'."
    ans = prob["answer"]
    if pred == -ans and ans != 0:
        return (
            f"Sign error! You got x = {pred}, which has the opposite sign of the true answer x = {ans}. "
            f"Double-check negative signs when distributing or moving terms across '='."
        )
    return (
        f"Arithmetic/algebra error! You answered x = {pred}, but the correct answer is x = {ans}. "
        f"Rule reminder: {prob['rule']}"
    )


def format_chat(tok, system_msg: str, user_msg: str) -> str:
    msgs = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def generate_reply(model, tok, prompt: str, max_new_tokens: int = 96) -> str:
    model.eval()
    inputs = tok(prompt, return_tensors="pt", add_special_tokens=False)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.eos_token_id,
        )
    return tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()


def evaluate_model(model, tok, test_questions: List[Dict], label: str, sys_msg: Optional[str] = None) -> Dict:
    if sys_msg is None:
        sys_msg = "Solve the algebra equation in 2-4 very short steps (no LaTeX), then end with: ANSWER: <integer>"
    results = []
    correct = 0
    for i, q in enumerate(test_questions, 1):
        prompt = format_chat(tok, sys_msg, f"Solve for x: {q['equation']}")
        t0 = time.time()
        gen = generate_reply(model, tok, prompt, max_new_tokens=120)
        elapsed = time.time() - t0
        pred = extract_answer(gen)
        ok = (pred == q["answer"])
        if ok:
            correct += 1
        results.append({
            "index": i,
            "tier": q["tier"],
            "equation": q["equation"],
            "expected": q["answer"],
            "predicted": pred,
            "correct": ok,
            "seconds": round(elapsed, 2),
            "raw_output": gen,
        })
        print(f"  [{label}] Q{i} ({q['equation']}): pred={pred} | expected={q['answer']} | {'PASS' if ok else 'FAIL'} ({elapsed:.1f}s)")
    return {"label": label, "correct": correct, "total": len(test_questions), "accuracy": correct / len(test_questions), "items": results}


# ---------------------------------------------------------------------------
# 4. Main Experiment
# ---------------------------------------------------------------------------
def main():
    t_start = time.time()
    print(f"Loading base model: {MODEL_ID}")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    n_lora = attach_lora(model, target_names=("q_proj", "v_proj"), r=8, alpha=16, last_n_layers=6)
    trainable = get_trainable_params(model)
    n_train_params = sum(p.numel() for p in trainable)
    print(f"Attached {n_lora} LoRA layers | Trainable params: {n_train_params:,}")

    # Identical initial LoRA snapshot (zero-initialized B -> exact base behavior at step 0)
    init_lora = get_lora_state(model)
    m1_data, m2_data, test_questions = build_datasets()

    # Save generated datasets for full transparency
    with open(os.path.join(OUT_DIR, "datasets.json"), "w") as f:
        json.dump({"model1_100qa": m1_data, "model2_20trial": m2_data, "test_5q": test_questions}, f, indent=2)

    # --- Step A: Baseline Evaluation (Untrained identical model) ---
    print("\n=== Evaluating BASELINE (before any training) ===")
    baseline_res = evaluate_model(model, tok, test_questions, "Baseline")

    # --- Step B: Train Model 1 (Traditional Q&A ONLY, 100 examples, no method) ---
    print("\n=== Training MODEL 1 (Traditional Q&A only: 100 questions, NO method) ===")
    load_lora_state(model, copy.deepcopy(init_lora))
    opt1 = torch.optim.AdamW(get_trainable_params(model), lr=5e-4)
    model.train()
    sys_m1 = "You are a helpful math solver. Solve the algebra equation and end with 'ANSWER: <integer>'."
    m1_losses = []
    t_m1 = time.time()
    batch_size = 10
    for start in range(0, len(m1_data), batch_size):
        batch = m1_data[start:start + batch_size]
        opt1.zero_grad()
        batch_loss = 0.0
        for item in batch:
            prompt = format_chat(tok, sys_m1, f"Solve for x: {item['equation']}")
            # ONLY raw Q -> A (no formula, no steps!)
            completion = f"ANSWER: {item['answer']}"
            loss = compute_completion_loss(model, tok, prompt, completion) / len(batch)
            loss.backward()
            batch_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(get_trainable_params(model), 1.0)
        opt1.step()
        m1_losses.append(round(batch_loss, 4))
        if (start // batch_size + 1) % 2 == 0:
            print(f"  Model 1 step {start // batch_size + 1}/10 | loss={batch_loss:.4f}")
    m1_train_time = round(time.time() - t_m1, 1)
    m1_lora_state = get_lora_state(model)
    torch.save(m1_lora_state, os.path.join(OUT_DIR, "model1_lora.pt"))
    print(f"Model 1 training done in {m1_train_time}s (loss: {m1_losses[0]:.4f} -> {m1_losses[-1]:.4f})")

    print("\n=== Evaluating MODEL 1 (100 Q&A, no method) ===")
    m1_res = evaluate_model(model, tok, test_questions, "Model 1 (100 Q&A, step prompt)")
    m1_direct_res = evaluate_model(model, tok, test_questions, "Model 1 (100 Q&A, direct prompt)", sys_msg="You are a helpful math solver. Solve the algebra equation and end with 'ANSWER: <integer>'.")

    # --- Step C: Train Model 2 (Human-like: Method first -> 20 Trial-and-Error) ---
    print("\n=== Training MODEL 2 (Method first + 20 Trial-and-Error) ===")
    load_lora_state(model, copy.deepcopy(init_lora))
    opt2 = torch.optim.AdamW(get_trainable_params(model), lr=5e-4)
    sys_m2 = "Solve the algebra equation in 2-4 very short steps (no LaTeX), then end with: ANSWER: <integer>"

    # Phase 2A: Teach the METHOD / RULES first (no specific test questions)
    method_lessons = [
        (
            "Explain the universal method for solving linear algebra equations for x.",
            "To solve any linear equation for x:\n"
            "1. Distribute: If there are parentheses a(bx + c), multiply a by BOTH bx and c. Watch negative signs!\n"
            "2. Simplify: Combine like terms (x terms together, constants together) on each side.\n"
            "3. Collect x: Move all x terms to one side by adding/subtracting.\n"
            "4. Isolate x: Move the constant to the other side by reversing + or -.\n"
            "5. Divide: Divide both sides by the coefficient of x.\n"
            "6. Check: Plug x back into the original equation to verify LHS = RHS."
        ),
        (
            "What is the most common mistake when distributing a negative number like -3(2x - 5)?",
            "The most common mistake is forgetting to multiply the negative sign by the second term.\n"
            "-3 * (2x) = -6x, and -3 * (-5) = +15 (negative times negative is positive!).\n"
            "So -3(2x - 5) = -6x + 15, NOT -6x - 15."
        ),
        (
            "How do you move a term across the equals sign safely?",
            "Always apply the inverse operation to both sides:\n"
            "- If a term is +b, subtract b from both sides.\n"
            "- If a term is -b, add b to both sides.\n"
            "- If x is multiplied by a, divide both sides by a (keeping the sign of a!)."
        ),
    ]
    model.train()
    t_m2 = time.time()
    method_losses = []
    for epoch in range(2):
        ep_loss = 0.0
        opt2.zero_grad()
        for q_text, a_text in method_lessons:
            prompt = format_chat(tok, sys_m2, q_text)
            loss = compute_completion_loss(model, tok, prompt, a_text) / len(method_lessons)
            loss.backward()
            ep_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(get_trainable_params(model), 1.0)
        opt2.step()
        method_losses.append(round(ep_loss, 4))
    print(f"  Phase 2A (Method lessons) done | losses={method_losses}")

    # Phase 2B: 20 Trial-and-Error questions (easy -> hard)
    prev_mistake_reminder: Optional[str] = None
    trial_log = []
    m2_train_correct = 0
    for idx, prob in enumerate(m2_data, 1):
        user_msg = f"Solve for x: {prob['equation']}"
        if prev_mistake_reminder:
            user_msg = (
                f"Reminder from your previous mistake: {prev_mistake_reminder}\n"
                f"Make sure you do NOT repeat that mistake!\n\n"
                f"Now solve for x: {prob['equation']}"
            )
        prompt = format_chat(tok, sys_m2, user_msg)
        attempt = generate_reply(model, tok, prompt, max_new_tokens=110)
        pred = extract_answer(attempt)
        ok = (pred == prob["answer"])

        if ok:
            m2_train_correct += 1
            feedback = "Correct! Keep using the same careful step-by-step method."
            prev_mistake_reminder = None
            # Reinforce correct step-by-step solution (gentle step)
            model.train()
            opt2.zero_grad()
            target = f"{prob['steps']}\nANSWER: {prob['answer']}"
            loss = compute_completion_loss(model, tok, prompt, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(get_trainable_params(model), 1.0)
            opt2.step()
        else:
            feedback = diagnose_mistake(prob, pred, attempt)
            prev_mistake_reminder = feedback
            # Show mistake + teach exact correction via 2 focused update steps
            model.train()
            corr_prompt = format_chat(
                tok,
                sys_m2,
                f"You solved: {prob['equation']}\n"
                f"Your answer was: {pred}\n"
                f"Mistake feedback: {feedback}\n"
                f"Now solve it correctly step by step."
            )
            target = f"{prob['steps']}\nANSWER: {prob['answer']}"
            for _ in range(1):
                opt2.zero_grad()
                loss = compute_completion_loss(model, tok, corr_prompt, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(get_trainable_params(model), 1.0)
                opt2.step()

        trial_log.append({
            "trial": idx,
            "tier": prob["tier"],
            "equation": prob["equation"],
            "expected": prob["answer"],
            "predicted": pred,
            "correct": ok,
            "had_reminder": bool(idx > 1 and not trial_log[-1]["correct"]),
            "feedback": feedback,
            "loss": round(loss.item(), 4),
            "attempt_excerpt": attempt[:220],
        })
        print(f"  Model 2 Trial {idx:2d}/20 (T{prob['tier']}) {prob['equation']}: pred={pred} vs {prob['answer']} | {'RIGHT' if ok else 'MISTAKE -> corrected'} | loss={loss.item():.3f}")

    m2_train_time = round(time.time() - t_m2, 1)
    print(f"Model 2 training done in {m2_train_time}s | Train trial accuracy: {m2_train_correct}/20")

    print("\n=== Evaluating MODEL 2 (Method + 20 Trial-and-Error) ===")
    torch.save(get_lora_state(model), os.path.join(OUT_DIR, "model2_lora.pt"))
    m2_res = evaluate_model(model, tok, test_questions, "Model 2 (Method + 20 T&E)")

    # Save complete results
    summary = {
        "model_id": MODEL_ID,
        "trainable_lora_params": n_train_params,
        "total_runtime_seconds": round(time.time() - t_start, 1),
        "model1_train": {"num_questions": 100, "time_seconds": m1_train_time, "losses": m1_losses},
        "model2_train": {
            "num_method_lessons": len(method_lessons),
            "method_losses": method_losses,
            "num_trials": 20,
            "trial_correct": m2_train_correct,
            "time_seconds": m2_train_time,
            "trials": trial_log,
        },
        "evaluation": {
            "baseline": baseline_res,
            "model1": m1_res,
            "model1_direct": m1_direct_res,
            "model2": m2_res,
        },
    }
    out_path = os.path.join(OUT_DIR, "experiment_results.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n================ FINAL SCOREBOARD ================")
    print(f"Baseline (untrained):         {baseline_res['correct']}/{baseline_res['total']} ({baseline_res['accuracy']*100:.0f}%)")
    print(f"Model 1 (100 Q&A, step prompt):   {m1_res['correct']}/{m1_res['total']} ({m1_res['accuracy']*100:.0f}%)")
    print(f"Model 1 (100 Q&A, direct prompt): {m1_direct_res['correct']}/{m1_direct_res['total']} ({m1_direct_res['accuracy']*100:.0f}%)")
    print(f"Model 2 (Method + 20 T&E):    {m2_res['correct']}/{m2_res['total']} ({m2_res['accuracy']*100:.0f}%)")
    print(f"Results saved to: {out_path}")


if __name__ == "__main__":
    main()
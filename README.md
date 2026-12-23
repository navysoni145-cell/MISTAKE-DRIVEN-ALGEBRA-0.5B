# Mistake-Driven Continual Learning on Qwen2.5-0.5B-Instruct (GitHub Bundle)

This bundle contains **every script, dataset, evaluation log, research paper, and trained LoRA weight checkpoint** from the 5-round algebra experiment + both 50-question unseen benchmarks.

## Why the 1 GB base model is NOT inside this zip
GitHub has a **100 MB hard limit per file**. The untouched base model `Qwen/Qwen2.5-0.5B-Instruct` is ~988 MB and is hosted publicly on Hugging Face. All **trained weights** (our 5 LoRA checkpoints, ~549 KB each) **are included directly** in this zip.

## Included Files
- **Trained LoRA Weights (`float32`, `135,168` trainable params each):**
  - `model1_lora.pt` — Model 1 (100 raw Q→A pairs, no steps)
  - `model2_lora.pt` — Model 2 Round 1 (method + 20 trial-and-error Qs)
  - `model2_round2_lora.pt` — Model 2 Round 2 (foundations + DO/DON'Ts + own-mistake replay)
  - `model2_round3_lora.pt` — Model 2 Round 3 (short arrow corrections — shortcut collapse)
  - `model2_round4_lora.pt` — **Model 2 Round 4 / Final (5/5 R4, 5/5 R5 pure weights, 45/50 = 90% unseen 50Q test)**
- **Datasets & Results Logs (JSON):**
  - `datasets.json` — Model 1 100-Q dataset, Model 2 R1 20-Q dataset, R1 5-Q test set
  - `experiment_results.json` — Baseline, Model 1, and Model 2 Round 1 full outputs
  - `round2_results.json` — Round 2 training & evaluation results
  - `round3_results.json` — Round 3 collapse results
  - `round4_results.json` — Round 4 full-step patch results (5/5)
  - `round5_final_results.json` — Round 5 pure-weights zero-guidance exam (5/5)
  - `final_50q_results.json` — First 50Q unseen test (`240` tokens: 32/50 = 64.0%)
  - `final_50q_v2_600tok_results.json` — Second brand-new 50Q unseen test (`512/640` tokens: 45/50 = 90.0%)
- **Code & Reports:**
  - `algebra_experiment.py` — Reproducible PyTorch experiment script
  - `complete_research_paper_algebra_experiment.md` — Full copy-ready research paper (all 5Q rounds + both 50Q tests)
  - `final_50q_report.md` — Detailed 50Q report (first test)
  - `research_paper_algebra_self_correction.md` — Initial 5-round research paper

## Quick Start (Load the Final Weights)
```bash
pip install torch transformers
```
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
# Attach the same LoRA wrapper defined in algebra_experiment.py (last 6 layers, q_proj/v_proj, r=8, alpha=16)
# Then load:
state = torch.load("model2_round4_lora.pt", map_location="cpu")
model.load_state_dict(state, strict=False)
```

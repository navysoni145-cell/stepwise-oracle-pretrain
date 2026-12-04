# ⚡ Stepwise Oracle Pretrain (`pretrain_verifier_hook`)

**A lightweight, zero-dependency Verifier-in-the-Loop hook for LLM pre-training and fine-tuning.**

Small and medium language models often suffer from **autoregressive snowball errors**—a single arithmetic mistake (`25 * 4 = 105`) or hallucinated word corrupts every subsequent step in a reasoning trace. 

Instead of discarding entire rollouts at the end of generation, **`PretrainVerifierHook`** intercepts model outputs mid-loop, verifies math via a safe AST evaluator and vocabulary via fast lexical matching, logs structured corrections in `O(1)` JSONL format, and applies an immediate targeted PyTorch gradient update (`apply_correction_step`) before resuming training.

---

## 🚀 Key Features

- **Zero Core Dependencies:** Pure Python (`ast`, `difflib`, `json`, `re`)—no heavy external libraries required to run verification.
- **Safe AST Math Evaluator:** Evaluates arithmetic expressions (`+`, `-`, `*`, `/`, `**`, unary ops) safely without `eval()` vulnerabilities.
- **O(1) Append-Only JSONL Logging:** Zero disk-I/O slowdown even across 1M+ training steps (`ai_corrections.jsonl`).
- **Proper Noun & System Dictionary Support:** Automatically loads `/usr/share/dict/words` and ignores capitalized proper nouns to eliminate false positives.
- **Live PyTorch Weight Correction:** Optional `apply_correction_step()` runs a single gradient descent update on the corrected target sequence in-place.

---

## 📦 Quick Start

### 1. Plug into any PyTorch Pre-Training / Fine-Tuning Loop

```python
from pretrain_verifier_hook import PretrainVerifierHook

# Initialize once before training starts
verifier = PretrainVerifierHook(
    jsonl_output_path="ai_corrections.jsonl",
    ignore_proper_nouns=True
)

# Inside your training / rollout loop:
feedback = verifier.inspect_and_correct(step=current_step, ai_text=generated_text)

if feedback["action"] == "CORRECT_AND_RESUME":
    # Optionally apply an immediate supervised correction step to model weights
    fix_loss = verifier.apply_correction_step(
        model=model,
        optimizer=optimizer,
        feedback=feedback,
        encode_fn=encode,
        device="cuda"
    )
    print(f"[Step {current_step}] Corrected error | Fix Loss: {fix_loss:.4f}")
```

### 2. Example JSONL Correction Output

When the model outputs `"The rocket thrust is 25 * 4 = 105 newtons"`, the hook intercepts it and logs:

```json
{
  "timestamp": "2026-12-04 19:30:00",
  "training_step": 420,
  "action": "CORRECT_AND_RESUME",
  "original_ai_output": "The rocket thrust is 25 * 4 = 105 newtons",
  "corrected_target": "The rocket thrust is 25 * 4 = 100 newtons",
  "math_corrections": [
    {
      "type": "math_correction",
      "expression": "25 * 4",
      "ai_output": 105.0,
      "correct_value": 100,
      "corrected_statement": "25 * 4 = 100"
    }
  ],
  "word_corrections": []
}




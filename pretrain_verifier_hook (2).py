#!/usr/bin/env python3
"""
AI Pre-Training Verifier-in-the-Loop Hook v2 (Zero-Dependency Core + Optional PyTorch Update)
=============================================================================================
Upgrades:
1. O(1) JSONL Append Logging (zero disk slowdown even at 1M+ steps).
2. Proper Noun Filter + Auto System Dictionary Loading (/usr/share/dict/words).
3. Direct PyTorch Correction Step (`apply_correction_step`) to update model weights live.
"""

import ast
import difflib
import json
import math
import operator
import os
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional


# ==============================================================================
# 1. SAFE AST-BASED MATH EVALUATOR
# ==============================================================================
SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def safe_eval_math(expr: str) -> Optional[float]:
    expr = expr.replace("^", "**").strip()
    try:
        node = ast.parse(expr, mode="eval").body
        return float(_eval_node(node))
    except Exception:
        return None


def _eval_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    elif isinstance(node, ast.BinOp) and type(node.op) in SAFE_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        return SAFE_OPS[type(node.op)](left, right)
    elif isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_OPS:
        return SAFE_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("Unsupported expression")


# ==============================================================================
# 2. DEFAULT DICTIONARY + SYSTEM DICTIONARY AUTO-LOADER
# ==============================================================================
DEFAULT_DICTIONARY = {
    "the", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "do", "does", "did", "will", "would", "shall", "should", "can", "could", "may",
    "might", "must", "a", "an", "and", "or", "but", "if", "then", "else", "when",
    "where", "why", "how", "all", "any", "both", "each", "few", "more", "most",
    "other", "some", "such", "no", "nor", "not", "only", "own", "same", "so",
    "than", "too", "very", "of", "in", "to", "for", "with", "on", "at", "from",
    "by", "about", "as", "into", "like", "through", "after", "over", "between",
    "out", "against", "during", "without", "before", "under", "around", "among",
    "answer", "result", "value", "number", "math", "calculation", "calculate",
    "equation", "formula", "total", "sum", "product", "difference", "quotient",
    "rocket", "orbit", "gravity", "velocity", "speed", "mass", "force", "energy",
    "planet", "space", "launch", "engine", "thrust", "fuel", "altitude", "angle",
    "model", "training", "neural", "network", "layer", "weight", "gradient",
    "loss", "data", "token", "word", "sentence", "language", "system", "code",
    "python", "server", "client", "file", "json", "error", "correct", "true",
    "false", "hello", "world", "earth", "sun", "moon", "star", "galaxy", "water",
    "fire", "air", "time", "second", "minute", "hour", "day", "year", "meter",
    "kilogram", "equals", "equal", "plus", "minus", "times", "divided", "square",
    "root", "power", "function", "variable", "matrix", "vector", "tensor", "ai",
    "step", "epoch", "batch", "learning", "rate", "accuracy", "science", "physics",
}


# ==============================================================================
# 3. UPGRADED PRE-TRAINING VERIFIER HOOK (FAST JSONL + PYTORCH LIVE UPDATE)
# ==============================================================================
class PretrainVerifierHook:
    def __init__(
        self,
        jsonl_output_path: str = "ai_corrections.jsonl",
        wordlist_path: Optional[str] = None,
        similarity_cutoff: float = 0.70,
        ignore_proper_nouns: bool = True,
    ):
        self.jsonl_output_path = jsonl_output_path
        self.similarity_cutoff = similarity_cutoff
        self.ignore_proper_nouns = ignore_proper_nouns
        self.vocabulary = set(DEFAULT_DICTIONARY)

        for sys_dict in ("/usr/share/dict/words", "/usr/dict/words"):
            if os.path.exists(sys_dict):
                self._load_wordlist(sys_dict)
                break

        if wordlist_path and os.path.exists(wordlist_path):
            self._load_wordlist(wordlist_path)

    def _load_wordlist(self, path: str) -> None:
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    w = line.strip().lower()
                    if w.isalpha() and len(w) >= 2:
                        self.vocabulary.add(w)
        except Exception:
            pass

    def verify_math(self, text: str) -> List[Dict[str, Any]]:
        math_fixes = []
        pattern = re.compile(r"([0-9\.\(\)\s\+\-\*\/\^]+?)\s*=\s*(-?\d+(?:\.\d+)?)")
        for match in pattern.finditer(text):
            expr_str = match.group(1).strip()
            claimed_str = match.group(2).strip()
            if not re.search(r"[\+\-\*\/\^]", expr_str):
                continue
            true_val = safe_eval_math(expr_str)
            if true_val is None:
                continue
            claimed_val = float(claimed_str)
            if not math.isclose(true_val, claimed_val, rel_tol=1e-4, abs_tol=1e-4):
                clean_true = int(true_val) if true_val.is_integer() else round(true_val, 4)
                math_fixes.append({
                    "type": "math_correction",
                    "expression": expr_str,
                    "ai_output": claimed_val,
                    "correct_value": clean_true,
                    "corrected_statement": f"{expr_str} = {clean_true}",
                })
        return math_fixes

    def verify_words(self, text: str) -> List[Dict[str, Any]]:
        word_fixes = []
        tokens = re.findall(r"\b[a-zA-Z]{3,}\b", text)
        for idx, token in enumerate(tokens):
            if self.ignore_proper_nouns and token[0].isupper() and idx > 0:
                continue
            low = token.lower()
            if low not in self.vocabulary:
                matches = difflib.get_close_matches(
                    low, self.vocabulary, n=1, cutoff=self.similarity_cutoff
                )
                suggested = matches[0] if matches else None
                word_fixes.append({
                    "type": "word_correction",
                    "ai_word": token,
                    "similar_real_word": suggested,
                    "found_close_match": suggested is not None,
                })
        return word_fixes

    def inspect_and_correct(self, step: int, ai_text: str) -> Dict[str, Any]:
        try:
            math_fixes = self.verify_math(ai_text)
            word_fixes = self.verify_words(ai_text)

            corrected_text = ai_text
            for mf in math_fixes:
                bad_num = int(mf["ai_output"]) if float(mf["ai_output"]).is_integer() else mf["ai_output"]
                bad_eq = f"{mf['expression']} = {bad_num}"
                corrected_text = corrected_text.replace(bad_eq, mf["corrected_statement"])
            for wf in word_fixes:
                if wf["similar_real_word"]:
                    corrected_text = re.sub(
                        rf"\b{re.escape(wf['ai_word'])}\b",
                        wf["similar_real_word"],
                        corrected_text,
                    )

            has_errors = bool(math_fixes or word_fixes)
            payload = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "training_step": step,
                "action": "CORRECT_AND_RESUME" if has_errors else "CONTINUE",
                "original_ai_output": ai_text,
                "corrected_target": corrected_text,
                "math_corrections": math_fixes,
                "word_corrections": word_fixes,
            }

            if has_errors:
                self._append_jsonl(payload)

            return payload

        except Exception as e:
            return {
                "training_step": step,
                "action": "CONTINUE",
                "verifier_warning": f"Bypassed verifier error safely: {e}",
                "original_ai_output": ai_text,
                "corrected_target": ai_text,
            }

    def _append_jsonl(self, record: Dict[str, Any]) -> None:
        with open(self.jsonl_output_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def apply_correction_step(
        self,
        model: Any,
        optimizer: Any,
        feedback: Dict[str, Any],
        encode_fn: Callable[[str], Any],
        device: str = "cpu",
        grad_clip: float = 1.0,
    ) -> Optional[float]:
        """
        If verifier found an error, immediately runs 1 supervised gradient step
        on `corrected_target` so the model learns the exact fix in-place.
        """
        if feedback.get("action") != "CORRECT_AND_RESUME":
            return None

        import torch

        target_text = feedback.get("corrected_target", "")
        token_ids = list(encode_fn(target_text))
        if len(token_ids) < 2:
            return None

        block_size = getattr(getattr(model, "config", None), "block_size", 256)
        token_ids = token_ids[: block_size + 1]

        x = torch.tensor([token_ids[:-1]], dtype=torch.long, device=device)
        y = torch.tensor([token_ids[1:]], dtype=torch.long, device=device)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        return float(loss.item())


# ==============================================================================
# 4. STANDALONE GUARD
# ==============================================================================
if __name__ == "__main__":
    print("=" * 68)
    print("  [!] AI PRE-TRAINING SETUP NOT DETECTED")
    print("=" * 68)
    print("  Import this module into your PyTorch training loop:\n")
    print("    from pretrain_verifier_hook import PretrainVerifierHook")
    print("    verifier = PretrainVerifierHook('ai_corrections.jsonl')")
    print("    fb = verifier.inspect_and_correct(step, ai_text)")
    print("    if fb['action'] == 'CORRECT_AND_RESUME':")
    print("        fix_loss = verifier.apply_correction_step(model, optimizer, fb, encode_fn)")
    print("=" * 68)
    sys.exit(0)

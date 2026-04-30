"""Validation script for all audit fixes."""
import sys
sys.path.insert(0, ".")
import yaml

results = []

def test(name, condition):
    status = "PASS" if condition else "FAIL"
    results.append((status, name))
    print(f"  {status}: {name}")

# --- normalize_url ---
from src.data.dataset import normalize_url
tests = [
    ("ftp://95.25.85.174/opt/bin/test.html", "http://95.25.85.174/opt/bin/test.html"),
    ("http://example.com/path", "http://example.com/path"),
    ("https://Example.COM/Mixed", "https://example.com/Mixed"),
    ("javascript:alert(1)", "http://invalid.invalid/"),
    ("data:text/html,<h1>hi</h1>", "http://invalid.invalid/"),
    ("example.com/path", "http://example.com/path"),
]
print("=== normalize_url ===")
for inp, expected in tests:
    result = normalize_url(inp)
    test(f"normalize_url({inp[:40]})", result == expected)

# --- make_combo_seed ---
from src.adversarial.evaluator import make_combo_seed
print("\n=== make_combo_seed ===")
s1 = make_combo_seed(42, "char_substitution", 0.05)
s2 = make_combo_seed(42, "char_substitution", 0.05)
s3 = make_combo_seed(42, "homoglyph", 0.05)
test("deterministic across calls", s1 == s2)
test("different attacks -> different seeds", s1 != s3)

# --- File content checks ---
print("\n=== Code-level checks ===")

with open("src/training/trainer.py", encoding="utf-8") as f:
    c = f.read()
test("torch.load weights_only=True", "weights_only=True" in c and "weights_only=False" not in c)

with open("src/evaluation/metrics.py", encoding="utf-8") as f:
    c = f.read()
test("Platt calibration fit/eval split", "X_fit" in c and "X_eval" in c)

with open("src/models/edgephish.py", encoding="utf-8") as f:
    c = f.read()
test("AlphaGateFusion dimension assert", "assert bert_feat.size(-1) == tfidf_feat.size(-1)" in c)

with open("src/utils/free5gc_sim.py", encoding="utf-8") as f:
    c = f.read()
test("free5gc_sim uses hashlib (not hash())", "hashlib.sha256" in c and "hash(url)" not in c)

with open("src/adversarial/evaluator.py", encoding="utf-8") as f:
    c = f.read()
test("adversarial BERT re-tokenisation", "extract_bert_tokens" in c)
test("adversarial hashlib seed", "hashlib.sha256" in c and "hash(attack) % 10_000" not in c)

with open("configs/main_config.yaml", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)
p = cfg["dataset"]["primary_path"]
test(f"config uses relative path ({p})", "MUST" not in p and not p.startswith("D:"))

with open("validate_dataset.py", encoding="utf-8") as f:
    vc = f.read()
test("validate_dataset no hardcoded paths", "MUST UNI" not in vc)

# --- Summary ---
n_pass = sum(1 for s, _ in results if s == "PASS")
n_fail = sum(1 for s, _ in results if s == "FAIL")
print(f"\n{'='*50}")
print(f"RESULTS: {n_pass} PASS, {n_fail} FAIL out of {len(results)} tests")
if n_fail > 0:
    print("FAILED tests:")
    for s, name in results:
        if s == "FAIL":
            print(f"  - {name}")

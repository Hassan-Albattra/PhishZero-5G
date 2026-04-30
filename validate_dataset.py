#!/usr/bin/env python3
"""
validate_dataset.py — Pre-flight dataset & pipeline validation
================================================================
Run this BEFORE run_pipeline.py to verify data integrity.
Usage: python validate_dataset.py
"""
import sys, json, yaml
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
_cfg_path = ROOT / "configs" / "main_config.yaml"
if _cfg_path.exists():
    with open(_cfg_path) as _f:
        _cfg = yaml.safe_load(_f)
    DATA = ROOT / _cfg["dataset"]["primary_path"]
else:
    DATA = ROOT / "data" / "splits" / "primary_authoritative"
PASS, WARN, FAIL = 0, 0, 0

def check(name, condition, detail=""):
    global PASS, WARN, FAIL
    if condition:
        PASS += 1; print(f"  ✅ {name}")
    else:
        FAIL += 1; print(f"  ❌ {name}  — {detail}")
    return condition

def warn(name, detail=""):
    global WARN
    WARN += 1; print(f"  ⚠️  {name}  — {detail}")

print("=" * 65)
print("  EdgePhish-5G — Dataset & Pipeline Validation")
print("=" * 65)

# ── 1. Parquet splits exist ──────────────────────────────────────────────────
print("\n[1] Checking parquet split files…")
splits = {}
for s in ["train", "val", "test", "zero_day"]:
    p = DATA / f"{s}.parquet"
    if not check(f"{s}.parquet exists", p.exists(), f"Not found: {p}"):
        print(f"\n[FATAL] Missing split file. Cannot continue."); sys.exit(1)
    splits[s] = pd.read_parquet(p)

# ── 2. Schema validation ────────────────────────────────────────────────────
print("\n[2] Schema validation…")
for name, df in splits.items():
    check(f"{name}: has 'url' column", "url" in df.columns, f"Columns: {df.columns.tolist()}")
    check(f"{name}: has 'label' column", "label" in df.columns)

# ── 3. Row counts vs split_manifest.json ─────────────────────────────────────
print("\n[3] Row count validation…")
manifest_path = DATA / "split_manifest.json"
if manifest_path.exists():
    with open(manifest_path) as f:
        manifest = json.load(f)
    for name, df in splits.items():
        expected = manifest["splits"][name]["actual_rows"]
        check(f"{name}: {len(df):,} rows (expected {expected:,})",
              len(df) == expected, f"Got {len(df)}, expected {expected}")
else:
    warn("split_manifest.json not found — skipping row count check")

# ── 4. Label validation ─────────────────────────────────────────────────────
print("\n[4] Label validation (must be binary {0, 1})…")
for name, df in splits.items():
    unique = set(df["label"].unique())
    check(f"{name}: labels ⊆ {{0,1}}", unique <= {0, 1}, f"Got: {unique}")

# ── 5. Null check ────────────────────────────────────────────────────────────
print("\n[5] Null check…")
for name, df in splits.items():
    n_null = df[["url", "label"]].isnull().sum().sum()
    check(f"{name}: no nulls in url/label", n_null == 0, f"{n_null} nulls found")

# ── 6. URL scheme check ─────────────────────────────────────────────────────
print("\n[6] URL scheme validation (http/https required)…")
for name, df in splits.items():
    has_scheme = df["url"].str.match(r"^https?://", na=False)
    n_bad = (~has_scheme).sum()
    check(f"{name}: all URLs have http/https scheme", n_bad == 0,
          f"{n_bad:,} URLs missing scheme")

# ── 7. Class balance ────────────────────────────────────────────────────────
print("\n[7] Class balance…")
for name, df in splits.items():
    bal = df["label"].mean()
    check(f"{name}: balance={bal:.4f} (acceptable: 0.30–0.70)",
          0.30 <= bal <= 0.70, f"Extreme imbalance: {bal:.4f}")

# ── 8. Leakage check (URL overlap between splits) ───────────────────────────
print("\n[8] Leakage check (inter-split URL overlap)…")
split_names = list(splits.keys())
for i in range(len(split_names)):
    for j in range(i + 1, len(split_names)):
        a, b = split_names[i], split_names[j]
        urls_a = set(splits[a]["url"])
        urls_b = set(splits[b]["url"])
        overlap = len(urls_a & urls_b)
        check(f"{a} ↔ {b}: {overlap} URL overlap", overlap == 0,
              f"{overlap:,} overlapping URLs!")

# ── 9. Data is real (not synthetic) ──────────────────────────────────────────
print("\n[9] Data authenticity spot-check…")
sample_urls = splits["train"]["url"].head(10).tolist()
has_real_domains = any("." in u and len(u) > 15 for u in sample_urls)
check("URLs contain real domain patterns", has_real_domains,
      f"Suspicious: {sample_urls[:3]}")
# Check URL length distribution
url_lengths = splits["train"]["url"].str.len()
check(f"URL length range: [{url_lengths.min()}, {url_lengths.max()}] (mean={url_lengths.mean():.0f})",
      url_lengths.mean() > 20 and url_lengths.max() > 50,
      "URLs suspiciously short — may be synthetic")
# Check TLD diversity
tlds = splits["train"]["url"].str.extract(r'://[^/]*\.(\w+)', expand=False).dropna()
n_unique_tlds = tlds.nunique()
check(f"TLD diversity: {n_unique_tlds} unique TLDs", n_unique_tlds >= 5,
      f"Only {n_unique_tlds} TLDs — suspicious")

# ── 10. Zenodo provenance ───────────────────────────────────────────────────
print("\n[10] Provenance check…")
validated_path = DATA.parent / "VALIDATED"  # sibling of the splits directory
if validated_path.exists():
    with open(validated_path) as f:
        val = json.load(f)
    check(f"Validation status: {val['decision']}", val["decision"] == "PASS")
    check(f"Zenodo DOI: {val.get('zenodo_doi','?')}", "zenodo" in val.get("zenodo_doi", ""))
    check(f"Zero fails: {val['fail_count']}", val["fail_count"] == 0)
else:
    warn("VALIDATED file not found — cannot verify Zenodo provenance")

# ── 11. Pipeline integrity ──────────────────────────────────────────────────
print("\n[11] Pipeline module check…")
pipeline_modules = [
    ("src/data/dataset.py",             "EdgePhishDatasetLoader"),
    ("src/features/feature_extraction.py", "FeatureExtractor"),
    ("src/models/edgephish.py",         "EdgePhish5G"),
    ("src/training/trainer.py",         "Trainer"),
    ("src/evaluation/metrics.py",       "compute_metrics"),
    ("src/adversarial/evaluator.py",    "AdversarialEvaluator"),
    ("pipelines/run_pipeline.py",       "run_pipeline"),
]
for mod_path, class_name in pipeline_modules:
    p = ROOT / mod_path
    exists = p.exists()
    has_class = False
    if exists:
        content = p.read_text(encoding="utf-8", errors="ignore")
        has_class = class_name in content
    check(f"{mod_path}: exists + contains {class_name}", exists and has_class,
          f"exists={exists} has_class={has_class}")

# ── 12. Hybrid mode default check ───────────────────────────────────────────
print("\n[12] Hybrid BERT+TF-IDF default mode check…")
pipeline_path = ROOT / "pipelines" / "run_pipeline.py"
if pipeline_path.exists():
    content = pipeline_path.read_text(encoding="utf-8", errors="ignore")
    check("Pipeline imports transformers (fail-fast)", "import transformers" in content)
    check("Pipeline uses EdgePhish5G model", "EdgePhish5G" in content)
    check("Pipeline has two-phase training", "Phase 1" in content and "Phase 2" in content)
    check("tfidf_only_baseline defaults to false",
          'tfidf_only_baseline", False' in content or "tfidf_only_baseline\", False" in content
          or "tfidf_only_baseline, False" in content)

# ── Summary ──────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
total = PASS + WARN + FAIL
print(f"  VALIDATION COMPLETE: {PASS} PASS / {WARN} WARN / {FAIL} FAIL")
if FAIL == 0:
    print("  STATUS: ✅ DATASET VALID — PIPELINE READY")
    print("  You may now run: python pipelines/run_pipeline.py")
else:
    print("  STATUS: ❌ VALIDATION FAILED — DO NOT RUN PIPELINE")
print("=" * 65)

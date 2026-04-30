#!/usr/bin/env python3
"""
run_all.py — Single-file execution script for EdgePhish-5G pipeline.
Run from the project root:
    python run_all.py

Or from any directory:
    python run_all.py

This script handles:
  - Dependency checks (fail fast with instructions)
  - Dataset validation
  - Full hybrid pipeline execution
  - Figure + table generation
"""
import sys
import subprocess
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
PYTHON  = sys.executable

print("=" * 65)
print("  EdgePhish-5G — Full Research Pipeline Runner")
print(f"  Project: {PROJECT}")
print(f"  Python:  {PYTHON}")
print("=" * 65)


def run(script: str, desc: str, exit_on_fail: bool = True):
    print(f"\n{'='*65}")
    print(f"  >> {desc}")
    print("=" * 65)
    result = subprocess.run(
        [PYTHON, str(PROJECT / script)],
        cwd=str(PROJECT),
    )
    if result.returncode != 0 and exit_on_fail:
        print(f"\n[FATAL] {desc} exited with code {result.returncode}")
        print(f"        Check outputs/logs/pipeline.log for details.")
        sys.exit(result.returncode)
    return result.returncode


# ── 1. Check critical dependencies ────────────────────────────────
print("\n[1/4] Checking critical dependencies...")
missing = []
for pkg, import_name in [
    ("transformers", "transformers"),
    ("pyarrow", "pyarrow"),
    ("torch", "torch"),
    ("sklearn", "sklearn"),
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("matplotlib", "matplotlib"),
    ("yaml", "yaml"),
    ("scipy", "scipy"),
]:
    try:
        __import__(import_name)
        print(f"  ✅ {pkg}")
    except ImportError:
        print(f"  ❌ {pkg}  — MISSING")
        missing.append(pkg)

if missing:
    print(f"\n[FATAL] Missing packages: {', '.join(missing)}")
    print("Run this to fix:")
    print(f"  pip install {' '.join(missing)}")
    sys.exit(1)
print("  All dependencies OK.")

# ── 2. Validate dataset ────────────────────────────────────────────
run("validate_dataset.py", "Pre-flight Dataset Validation")

# ── 3. Full pipeline ───────────────────────────────────────────────
print("\n[NOTE] Full BERT training will take:")
print("  CPU only:  ~4-8 hours (DistilBERT 66M params)")
print("  GPU:       ~30-60 minutes")
print("  Monitor:   outputs/logs/pipeline.log")
print()

# Pipeline is run inline (not subprocess) so progress prints live
# sys.path already has PROJECT from line above

# Run pipeline inline (not subprocess) so progress prints live
sys.path.insert(0, str(PROJECT))
print("\n[3/4] Running full pipeline (inline for live output)...")
print("=" * 65)
from pipelines.run_pipeline import run_pipeline
run_pipeline("configs/main_config.yaml")

# ── 4. Generate figures ────────────────────────────────────────────
print("\n[4/4] Generating paper figures & tables...")
run("pipelines/generate_figures.py", "Figure & Table Generation", exit_on_fail=False)

print("\n" + "=" * 65)
print("  ALL DONE")
print("=" * 65)
print(f"  Figures   : {PROJECT}/outputs/figures/")
print(f"  Tables    : {PROJECT}/outputs/tables/")
print(f"  Metrics   : {PROJECT}/outputs/metrics.json")
print(f"  Checkpoint: {PROJECT}/outputs/artifacts/final_model.pt")
print(f"  Log       : {PROJECT}/outputs/logs/pipeline.log")
print("=" * 65)

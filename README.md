# EdgePhish-5G research pipeline

This repository contains the original experiments for a hybrid DistilBERT and TF-IDF phishing URL classifier. Use it to explore training, evaluation and the figures from the research.

**Looking for the deployment code?** See [PhishZero-5G-Ops](https://github.com/Hassan-Albattra/PhishZero-5G-Ops) for ONNX export, CPU latency benchmarks, Docker packaging, the FastAPI service and smoke tests.

[Dataset on Zenodo](https://doi.org/10.5281/zenodo.19916344) · 339,525 labeled URLs

**Paper:** *Real-Time Phishing URL Detection in 5G Core Networks Using Lightweight Hybrid BERT-TF-IDF with Edge Intelligence*


---

## Architecture

The system implements a **Hybrid BERT + TF-IDF** model (§IV):

```
URL Input
 ├── DistilBERT branch  →  CLS token → Linear(768→256) → LayerNorm
 └── TF-IDF branch      →  TfidfVec(50K) → chi2(5K) → SVD(2048) → FC(512→256) → LN
           ↓
   AlphaGateFusion (input-conditioned MLP gate, PB-1)
           ↓
   concat([z_fused, z_bert, z_tfidf])  →  ClassificationHead
           ↓
   σ(logit) → P(phishing)
```

Training uses a **two-phase Knowledge Distillation** protocol (§IV-E):
- **Phase 1:** Head warm-up with BERT frozen (3 epochs)
- **Phase 2:** Full KD with differential LR: `L = (1-λ)·BCE + λ·T²·KL`

---

## Project Structure

```
EdgePhish-5G-Research/
├── configs/
│   └── main_config.yaml          # All hyperparameters
├── src/
│   ├── data/
│   │   └── dataset.py            # EdgePhishDatasetLoader + temporal_split
│   ├── features/
│   │   └── feature_extraction.py # FeatureExtractor (TF-IDF + BERT tokens)
│   ├── models/
│   │   └── edgephish.py          # EdgePhish5G, EdgePhishConfig
│   ├── training/
│   │   └── trainer.py            # Trainer (KD) + benchmark_latency
│   ├── evaluation/
│   │   └── metrics.py            # compute_metrics, platt_calibrate, etc.
│   ├── adversarial/
│   │   └── evaluator.py          # AdversarialEvaluator (6 attacks × 4 rates)
│   └── utils/
│       ├── io.py                 # JSON serialisation
│       ├── seeds.py              # set_seeds()
│       └── free5gc_sim.py        # free5GC integration validator
├── pipelines/
│   ├── run_pipeline.py           # Main end-to-end pipeline (run this)
│   └── generate_figures.py       # Paper-ready figures & tables
├── data/
│   ├── raw/                      # Place raw CSVs here
│   ├── processed/
│   └── splits/                   # Generated parquet splits
├── outputs/
│   ├── figures/                  # ROC, PR, calibration, latency, adversarial
│   ├── tables/                   # CSV tables for paper
│   ├── logs/                     # pipeline.log
│   └── artifacts/                # Model checkpoints
├── tests/
├── requirements.txt
└── README.md
```

---

## Setup

Clone the repository and set up a virtual environment.

```bash
git clone https://github.com/Hassan-Albattra/PhishZero-5G.git
cd PhishZero-5G
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, replace the activation command with `.\.venv\Scripts\Activate.ps1`.

## Dataset

Download the [EdgePhish-5G dataset](https://doi.org/10.5281/zenodo.19916344). Keep the prepared Parquet files together in a directory outside the repository.

| File | Split |
| --- | --- |
| `train.parquet` | Training |
| `val.parquet` | Validation |
| `test.parquet` | Test |
| `zero_day.parquet` | Zero-day evaluation |

Set `dataset.primary_path` in [configs/main_config.yaml](configs/main_config.yaml) to the directory on your machine. Keep the other dataset settings unchanged. For example, if the splits directory is next to the repository, use this relative path when running from the repository root.

```yaml
dataset:
  primary_path: "../primary_authoritative"
```

## Running the Pipeline

```bash
# Step 1: Full hybrid pipeline (BERT + TF-IDF)
python pipelines/run_pipeline.py --config configs/main_config.yaml

# Step 2: Generate paper figures & tables (after pipeline completes)
python pipelines/generate_figures.py
```

**Important:** The full hybrid pipeline requires `transformers` and GPU/CPU with
sufficient memory for DistilBERT (66M parameters + TF-IDF branch).

---

## Outputs

After running both scripts:

```
outputs/
├── metrics.json                          # All evaluation metrics
├── adversarial.json                      # 6 attacks × 4 rates results
├── latency.json                          # P50/P95/P99 benchmark
├── free5gc_validation.json               # 5G integration results
├── config_used.yaml                      # Config snapshot (reproducibility)
├── figures/
│   ├── fig1_adversarial_robustness.png   # F1 vs perturbation rate
│   ├── fig2_confusion_matrix.png         # Test confusion matrix
│   ├── fig3_test_vs_zeroday.png          # Bar chart comparison
│   ├── fig4_slice_radar.png              # eMBB/mMTC/URLLC radar
│   ├── fig5_calibration_curve.png        # Platt τ* search
│   └── fig6_latency_benchmark.png        # Latency bars
├── tables/
│   ├── table1_main_performance.csv       # Precision/Recall/F1/AUROC
│   ├── table2_5g_slice_performance.csv   # Per-slice metrics (Table IV)
│   ├── table3_latency_benchmark.csv      # Latency (Table III)
│   ├── table4_adversarial_robustness.csv # Adversarial sweep
│   └── calibration_threshold_sweep.csv  # Full τ sweep
├── logs/
│   └── pipeline.log
└── artifacts/
    ├── best.pt                           # Best checkpoint (by val F1)
    └── final_model.pt                    # Final model + TF-IDF pipeline
```

---

## Reproducibility

All experiments use `seed=42` (configurable in `training.seed`).

Each run saves `outputs/config_used.yaml` — the exact config snapshot.

---

## Key Fixes Applied (v3-aligned)

| Fix ID | Description | Location |
|--------|-------------|----------|
| C-1 | `normalize_url()` preserves URL scheme | `src/data/dataset.py` |
| C-2 | PhiUSIIL label flip (1=legit → 0=legit) | `src/data/dataset.py` |
| C-3 | Temporal split uses Zenodo v3 boundaries | `src/data/dataset.py` |
| C-4 | `platt_calibrate()` real CalibratedClassifierCV + τ sweep | `src/evaluation/metrics.py` |
| C-5 | `head_input_dim` = sum of all branch dims | `src/models/edgephish.py` |
| H-1 | Adversarial per-combo seed formula | `src/adversarial/evaluator.py` |
| H-3 | PhiUSIIL gets `slice` column | `src/data/dataset.py` |
| H-5 | Latency P99 = percentile(99), not max | `src/training/trainer.py` |
| M-2 | Attack functions preserve URL scheme | `src/adversarial/evaluator.py` |
| M-6 | Multi-seed CI uses `scipy.stats.t` | `src/evaluation/metrics.py` |
| PB-1 | Input-conditioned alpha gate | `src/models/edgephish.py` |

## Citation

If you use this dataset, please cite:

@dataset{albattra_2026_edgephish5g,
  title     = {EdgePhish-5G: A Hybrid Phishing URL Detection Dataset for 5G Edge Deployment},
  author    = {Hassan Albattra},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.19916344}
}

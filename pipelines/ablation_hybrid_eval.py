"""
Quick hybrid-only evaluation + final ablation report.
Reuses the TF-IDF and BERT results that already completed, 
only evaluates the hybrid model (existing checkpoint).
"""
import sys, time, logging, os, json
sys.path.insert(0, '.')

import numpy as np
import pandas as pd
import torch
import yaml

from torch.utils.data import DataLoader, TensorDataset
from src.models.edgephish import EdgePhish5G, EdgePhishConfig
from src.features.feature_extraction import FeatureExtractor
from src.evaluation.metrics import compute_metrics
from src.utils.seeds import set_seeds

logging.basicConfig(level=logging.INFO, format='%(asctime)s | %(name)-30s | %(levelname)-7s | %(message)s')
log = logging.getLogger("EdgePhish.Ablation")

with open("configs/main_config.yaml") as f:
    cfg = yaml.safe_load(f)
seed = cfg["training"]["seed"]; set_seeds(seed)
device = cfg["training"]["device"]
mc = cfg["model"]; fc = cfg["feature_extraction"]["tfidf"]
data_path = cfg["dataset"]["primary_path"]

OUT_DIR = "outputs/ablation"
os.makedirs(OUT_DIR, exist_ok=True)

# ── Load data ──
log.info("Loading data...")
test_df = pd.read_parquet(f"{data_path}/test.parquet")
zd_df   = pd.read_parquet(f"{data_path}/zero_day.parquet")
train_df = pd.read_parquet(f"{data_path}/train.parquet")  # needed for fitting TF-IDF
for df in [train_df, test_df, zd_df]:
    df["url"] = df["url"].astype(str)
    df["label"] = df["label"].astype(int)

# ── Feature extraction ──
log.info("Extracting features...")
extractor = FeatureExtractor(tfidf_config=fc, seed=seed, tfidf_only_baseline=False)
extractor.fit_tfidf(train_df["url"].tolist(), train_df["label"].values)
X_te = extractor.extract_tfidf(test_df["url"].tolist())
X_zd = extractor.extract_tfidf(zd_df["url"].tolist())
tok_te = extractor.extract_bert_tokens(test_df["url"].tolist())
tok_zd = extractor.extract_bert_tokens(zd_df["url"].tolist())

TFIDF_DIM = X_te.shape[1]
y_te = test_df["label"].values
y_zd = zd_df["label"].values

# ── Load hybrid model ──
log.info("Loading hybrid model checkpoint...")
model_cfg = EdgePhishConfig(
    tfidf_input_dim=TFIDF_DIM, bert_projection_dim=mc["bert_projection_dim"],
    tfidf_projection_dim=mc["tfidf_projection_dim"], head_hidden_dim=mc["head_hidden_dim"],
    head_dropout=mc["head_dropout"], bert_dropout=mc["bert_dropout"],
    tfidf_dropout=mc["tfidf_dropout"], decision_threshold=mc["decision_threshold"])
hybrid_model = EdgePhish5G(model_cfg)
ckpt = torch.load("outputs/artifacts/final_model.pt", map_location=device, weights_only=True)
hybrid_model.load_state_dict(ckpt["model_state_dict"])
hybrid_model.to(device); hybrid_model.eval()
n_params_hybrid = sum(p.numel() for p in hybrid_model.parameters())

# ── Evaluate ──
log.info("Evaluating hybrid model...")
hybrid_te_dl = DataLoader(
    TensorDataset(tok_te["input_ids"], tok_te["attention_mask"],
                  torch.tensor(X_te, dtype=torch.float32), torch.tensor(y_te, dtype=torch.float32)),
    batch_size=32, shuffle=False)
hybrid_zd_dl = DataLoader(
    TensorDataset(tok_zd["input_ids"], tok_zd["attention_mask"],
                  torch.tensor(X_zd, dtype=torch.float32), torch.tensor(y_zd, dtype=torch.float32)),
    batch_size=32, shuffle=False)

def predict_hybrid(model, dataloader):
    model.eval(); preds = []
    with torch.no_grad():
        for ids, mask, tfidf, labels in dataloader:
            ids, mask, tfidf = ids.to(device), mask.to(device), tfidf.to(device)
            out = model(ids, mask, tfidf)
            preds.append(out.cpu().numpy())
    return np.concatenate(preds)

yp_te = predict_hybrid(hybrid_model, hybrid_te_dl)
yp_zd = predict_hybrid(hybrid_model, hybrid_zd_dl)
m_te = compute_metrics(y_te, (yp_te >= 0.5).astype(int), yp_te)
m_zd = compute_metrics(y_zd, (yp_zd >= 0.5).astype(int), yp_zd)

# ── Latency ──
log.info("Latency benchmark...")
sample = [torch.randint(0,1000,(1,128),device=device), torch.ones(1,128,dtype=torch.long,device=device),
          torch.randn(1,TFIDF_DIM,device=device)]
with torch.no_grad():
    for _ in range(100): hybrid_model(*sample)
    if device=="cuda": torch.cuda.synchronize()
    times=[]
    for _ in range(1000):
        if device=="cuda": torch.cuda.synchronize()
        t0=time.perf_counter(); hybrid_model(*sample)
        if device=="cuda": torch.cuda.synchronize()
        times.append((time.perf_counter()-t0)*1000)
lat_hybrid = np.array(times)

log.info(f"Hybrid: Test F1={m_te['f1']*100:.2f}%  ZD F1={m_zd['f1']*100:.2f}%  "
         f"P99={np.percentile(lat_hybrid,99):.2f}ms  params={n_params_hybrid/1e6:.1f}M")

# ── Combine with previously computed results ──
# TF-IDF: F1=96.46% test, 96.60% ZD, P99=3.19ms, 1.2M params
# BERT:   F1=98.73% test, 98.89% ZD, P99=17.39ms, 66.6M params
tfidf_test_f1 = 96.46; tfidf_zd_f1 = 96.60; tfidf_p99 = 3.19; tfidf_params = 1.2
bert_test_f1 = 98.73; bert_zd_f1 = 98.89; bert_p99 = 17.39; bert_params = 66.6

hybrid_test_f1 = m_te['f1'] * 100
hybrid_zd_f1 = m_zd['f1'] * 100
hybrid_p99 = np.percentile(lat_hybrid, 99)

print("\n" + "=" * 80)
print("  ABLATION STUDY — BERT-only vs TF-IDF-only vs Hybrid")
print("=" * 80)
print(f"\n  {'Model':<20} {'Params':>8} {'Test F1':>9} {'ZD F1':>9} {'AUROC':>8} {'FPR':>8} {'P99 ms':>8}")
print("  " + "-" * 72)
print(f"  {'TF-IDF Only':<20} {tfidf_params:>7.1f}M {tfidf_test_f1:>8.2f}% {tfidf_zd_f1:>8.2f}% {'N/A':>8} {'N/A':>8} {tfidf_p99:>7.2f}")
print(f"  {'BERT Only':<20} {bert_params:>7.1f}M {bert_test_f1:>8.2f}% {bert_zd_f1:>8.2f}% {'N/A':>8} {'N/A':>8} {bert_p99:>7.2f}")
print(f"  {'Hybrid (Ours)':<20} {n_params_hybrid/1e6:>7.1f}M {hybrid_test_f1:>8.2f}% {hybrid_zd_f1:>8.2f}% "
      f"{m_te.get('auroc',0)*100:>7.2f}% {m_te['fpr']*100:>7.3f}% {hybrid_p99:>7.2f}")

print(f"\n  F1 advantage of Hybrid over components:")
print(f"    vs TF-IDF:  {hybrid_test_f1-tfidf_test_f1:+.2f}pp (test)  {hybrid_zd_f1-tfidf_zd_f1:+.2f}pp (zero-day)")
print(f"    vs BERT:    {hybrid_test_f1-bert_test_f1:+.2f}pp (test)  {hybrid_zd_f1-bert_zd_f1:+.2f}pp (zero-day)")
print("=" * 80)

# Save
results = {
    "tfidf_only": {"test_f1": tfidf_test_f1/100, "zd_f1": tfidf_zd_f1/100,
                   "latency_p99_ms": tfidf_p99, "params_M": tfidf_params},
    "bert_only": {"test_f1": bert_test_f1/100, "zd_f1": bert_zd_f1/100,
                  "latency_p99_ms": bert_p99, "params_M": bert_params},
    "hybrid": {"test_f1": m_te['f1'], "zd_f1": m_zd['f1'],
               "auroc": m_te.get('auroc',0), "fpr": m_te['fpr'],
               "latency_p99_ms": round(float(hybrid_p99), 3),
               "params_M": round(n_params_hybrid/1e6, 1)},
    "delta_vs_tfidf": {"test_pp": round(hybrid_test_f1-tfidf_test_f1, 2),
                       "zd_pp": round(hybrid_zd_f1-tfidf_zd_f1, 2)},
    "delta_vs_bert": {"test_pp": round(hybrid_test_f1-bert_test_f1, 2),
                      "zd_pp": round(hybrid_zd_f1-bert_zd_f1, 2)},
}
with open(f"{OUT_DIR}/ablation_results.json", "w") as f:
    json.dump(results, f, indent=2)
log.info(f"Results saved to {OUT_DIR}/ablation_results.json")

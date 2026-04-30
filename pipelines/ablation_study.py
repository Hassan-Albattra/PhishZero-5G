"""
EdgePhish-5G Ablation Study
============================
Trains and evaluates 3 model variants to justify the hybrid architecture:
  1. TF-IDF only   (MLP on TF-IDF features, no BERT)
  2. BERT only      (DistilBERT classifier, no TF-IDF)
  3. Hybrid         (full EdgePhish-5G architecture, already trained)

Uses the same data splits, seed, and evaluation for fair comparison.
Hybrid uses the existing checkpoint to avoid redundant retraining.
"""
import sys, time, logging, os, json
sys.path.insert(0, '.')

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
import joblib

from sklearn.metrics import f1_score, confusion_matrix, roc_auc_score
from src.features.feature_extraction import FeatureExtractor
from src.models.edgephish import EdgePhish5G, EdgePhishConfig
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
train_df = pd.read_parquet(f"{data_path}/train.parquet")
val_df   = pd.read_parquet(f"{data_path}/val.parquet")
test_df  = pd.read_parquet(f"{data_path}/test.parquet")
zd_df    = pd.read_parquet(f"{data_path}/zero_day.parquet")
for df in [train_df, val_df, test_df, zd_df]:
    df["url"] = df["url"].astype(str)
    df["label"] = df["label"].astype(int)

# ── Feature extraction (shared) ──
log.info("Extracting TF-IDF features...")
extractor = FeatureExtractor(tfidf_config=fc, seed=seed, tfidf_only_baseline=False)
extractor.fit_tfidf(train_df["url"].tolist(), train_df["label"].values)
X_tr = extractor.extract_tfidf(train_df["url"].tolist())
X_va = extractor.extract_tfidf(val_df["url"].tolist())
X_te = extractor.extract_tfidf(test_df["url"].tolist())
X_zd = extractor.extract_tfidf(zd_df["url"].tolist())

log.info("Extracting BERT tokens...")
tok_tr = extractor.extract_bert_tokens(train_df["url"].tolist())
tok_va = extractor.extract_bert_tokens(val_df["url"].tolist())
tok_te = extractor.extract_bert_tokens(test_df["url"].tolist())
tok_zd = extractor.extract_bert_tokens(zd_df["url"].tolist())

TFIDF_DIM = X_tr.shape[1]
y_tr = train_df["label"].values
y_va = val_df["label"].values
y_te = test_df["label"].values
y_zd = zd_df["label"].values

# ── Training utilities ──
from torch.utils.data import DataLoader, TensorDataset

def train_model(model, train_dl, val_dl, n_epochs, patience, lr, name, weight_decay=0.01):
    """Train a model and return best val_f1."""
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1e-6)
    loss_fn = nn.BCELoss()
    best_f1, best_state, no_improve = 0.0, None, 0
    
    for epoch in range(1, n_epochs+1):
        model.train()
        total_loss = 0
        for batch in train_dl:
            batch = [b.to(device) for b in batch]
            optimizer.zero_grad()
            out = model(*batch[:-1])
            loss = loss_fn(out, batch[-1])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()
        
        # Validate
        model.eval()
        preds, labels = [], []
        with torch.no_grad():
            for batch in val_dl:
                batch = [b.to(device) for b in batch]
                out = model(*batch[:-1])
                preds.append(out.cpu().numpy())
                labels.append(batch[-1].cpu().numpy())
        preds = np.concatenate(preds)
        labels = np.concatenate(labels)
        f1 = f1_score(labels, (preds >= 0.5).astype(int))
        
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        
        log.info(f"  [{name}] Epoch {epoch}/{n_epochs}  loss={total_loss/len(train_dl):.4f}  val_f1={f1*100:.2f}%  best={best_f1*100:.2f}%")
        if no_improve >= patience:
            log.info(f"  [{name}] Early stopping at epoch {epoch}")
            break
    
    if best_state:
        model.load_state_dict(best_state)
    model.to(device)
    return best_f1

def predict_proba(model, dataloader):
    """Get probabilities from model."""
    model.eval()
    preds = []
    with torch.no_grad():
        for batch in dataloader:
            batch = [b.to(device) for b in batch]
            out = model(*batch[:-1])
            preds.append(out.cpu().numpy())
    return np.concatenate(preds)

def bench_latency(model, sample_batch, n_warmup=100, n_measure=1000):
    """Benchmark latency."""
    model.eval()
    sample_batch = [b.to(device) for b in sample_batch]
    with torch.no_grad():
        for _ in range(n_warmup):
            model(*sample_batch[:-1])
        if device == "cuda": torch.cuda.synchronize()
        times = []
        for _ in range(n_measure):
            if device == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(*sample_batch[:-1])
            if device == "cuda": torch.cuda.synchronize()
            times.append((time.perf_counter()-t0)*1000)
    return np.array(times)

# ═══════════════════════════════════════════════════
# Variant 1: TF-IDF Only (MLP)
# ═══════════════════════════════════════════════════
log.info("=" * 60)
log.info("VARIANT 1: TF-IDF Only (MLP)")
log.info("=" * 60)

class TFIDFOnlyModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
    def forward(self, tfidf_features, labels=None):
        return torch.sigmoid(self.net(tfidf_features)).squeeze(-1)

# DataLoaders
tfidf_tr_dl = DataLoader(
    TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.float32)),
    batch_size=128, shuffle=True)
tfidf_va_dl = DataLoader(
    TensorDataset(torch.tensor(X_va, dtype=torch.float32), torch.tensor(y_va, dtype=torch.float32)),
    batch_size=128, shuffle=False)
tfidf_te_dl = DataLoader(
    TensorDataset(torch.tensor(X_te, dtype=torch.float32), torch.tensor(y_te, dtype=torch.float32)),
    batch_size=128, shuffle=False)
tfidf_zd_dl = DataLoader(
    TensorDataset(torch.tensor(X_zd, dtype=torch.float32), torch.tensor(y_zd, dtype=torch.float32)),
    batch_size=128, shuffle=False)

set_seeds(seed)
tfidf_model = TFIDFOnlyModel(TFIDF_DIM, hidden_dim=256, dropout=0.3)
train_model(tfidf_model, tfidf_tr_dl, tfidf_va_dl, n_epochs=20, patience=5, lr=1e-3, name="TF-IDF")
yp_te_tfidf = predict_proba(tfidf_model, tfidf_te_dl)
yp_zd_tfidf = predict_proba(tfidf_model, tfidf_zd_dl)
m_te_tfidf = compute_metrics(y_te, (yp_te_tfidf >= 0.5).astype(int), yp_te_tfidf)
m_zd_tfidf = compute_metrics(y_zd, (yp_zd_tfidf >= 0.5).astype(int), yp_zd_tfidf)

# Latency
sample = [torch.randn(1, TFIDF_DIM), torch.tensor([0.0])]
lat_tfidf = bench_latency(tfidf_model, sample)
n_params_tfidf = sum(p.numel() for p in tfidf_model.parameters())
log.info(f"  TF-IDF Only: Test F1={m_te_tfidf['f1']*100:.2f}%  ZD F1={m_zd_tfidf['f1']*100:.2f}%  "
         f"P99={np.percentile(lat_tfidf,99):.2f}ms  params={n_params_tfidf/1e6:.1f}M")

# ═══════════════════════════════════════════════════
# Variant 2: BERT Only
# ═══════════════════════════════════════════════════
log.info("=" * 60)
log.info("VARIANT 2: BERT Only (DistilBERT + classifier head)")
log.info("=" * 60)

class BERTOnlyModel(nn.Module):
    def __init__(self, hidden_dim=256, dropout=0.2):
        super().__init__()
        from transformers import DistilBertModel
        self.encoder = DistilBertModel.from_pretrained('distilbert-base-uncased')
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(768, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
    def forward(self, input_ids, attention_mask, labels=None):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]
        return torch.sigmoid(self.classifier(cls)).squeeze(-1)

# DataLoaders
bert_tr_dl = DataLoader(
    TensorDataset(tok_tr["input_ids"], tok_tr["attention_mask"], torch.tensor(y_tr, dtype=torch.float32)),
    batch_size=32, shuffle=True)
bert_va_dl = DataLoader(
    TensorDataset(tok_va["input_ids"], tok_va["attention_mask"], torch.tensor(y_va, dtype=torch.float32)),
    batch_size=32, shuffle=False)
bert_te_dl = DataLoader(
    TensorDataset(tok_te["input_ids"], tok_te["attention_mask"], torch.tensor(y_te, dtype=torch.float32)),
    batch_size=32, shuffle=False)
bert_zd_dl = DataLoader(
    TensorDataset(tok_zd["input_ids"], tok_zd["attention_mask"], torch.tensor(y_zd, dtype=torch.float32)),
    batch_size=32, shuffle=False)

set_seeds(seed)
bert_model = BERTOnlyModel(hidden_dim=256, dropout=0.2)
# Phase 1: freeze BERT, warm up head
for p in bert_model.encoder.parameters(): p.requires_grad = False
train_model(bert_model, bert_tr_dl, bert_va_dl, n_epochs=3, patience=3, lr=1e-3, name="BERT-warmup")
# Phase 2: unfreeze, fine-tune
for p in bert_model.encoder.parameters(): p.requires_grad = True
train_model(bert_model, bert_tr_dl, bert_va_dl, n_epochs=15, patience=5, lr=2e-5, name="BERT-finetune")

yp_te_bert = predict_proba(bert_model, bert_te_dl)
yp_zd_bert = predict_proba(bert_model, bert_zd_dl)
m_te_bert = compute_metrics(y_te, (yp_te_bert >= 0.5).astype(int), yp_te_bert)
m_zd_bert = compute_metrics(y_zd, (yp_zd_bert >= 0.5).astype(int), yp_zd_bert)

# Latency
sample_bert = [torch.randint(0,1000,(1,128)), torch.ones(1,128,dtype=torch.long), torch.tensor([0.0])]
lat_bert = bench_latency(bert_model, sample_bert)
n_params_bert = sum(p.numel() for p in bert_model.parameters())
log.info(f"  BERT Only: Test F1={m_te_bert['f1']*100:.2f}%  ZD F1={m_zd_bert['f1']*100:.2f}%  "
         f"P99={np.percentile(lat_bert,99):.2f}ms  params={n_params_bert/1e6:.1f}M")

# ═══════════════════════════════════════════════════
# Variant 3: Hybrid (existing checkpoint)
# ═══════════════════════════════════════════════════
log.info("=" * 60)
log.info("VARIANT 3: Hybrid (EdgePhish-5G — existing checkpoint)")
log.info("=" * 60)

model_cfg = EdgePhishConfig(
    tfidf_input_dim=TFIDF_DIM, bert_projection_dim=mc["bert_projection_dim"],
    tfidf_projection_dim=mc["tfidf_projection_dim"], head_hidden_dim=mc["head_hidden_dim"],
    head_dropout=mc["head_dropout"], bert_dropout=mc["bert_dropout"],
    tfidf_dropout=mc["tfidf_dropout"], decision_threshold=mc["decision_threshold"])
hybrid_model = EdgePhish5G(model_cfg)
ckpt = torch.load("outputs/artifacts/final_model.pt", map_location=device, weights_only=True)
hybrid_model.load_state_dict(ckpt["model_state_dict"])
hybrid_model.to(device); hybrid_model.eval()

# Need hybrid DataLoaders for prediction — use TensorDataset directly
hybrid_te_dl = DataLoader(
    TensorDataset(tok_te["input_ids"], tok_te["attention_mask"],
                  torch.tensor(X_te, dtype=torch.float32), torch.tensor(y_te, dtype=torch.float32)),
    batch_size=32, shuffle=False)
hybrid_zd_dl = DataLoader(
    TensorDataset(tok_zd["input_ids"], tok_zd["attention_mask"],
                  torch.tensor(X_zd, dtype=torch.float32), torch.tensor(y_zd, dtype=torch.float32)),
    batch_size=32, shuffle=False)

def predict_hybrid(model, dataloader):
    model.eval()
    preds = []
    with torch.no_grad():
        for batch in dataloader:
            ids, mask, tfidf, labels = [b.to(device) for b in batch]
            out = model(ids, mask, tfidf)
            preds.append(out.cpu().numpy())
    return np.concatenate(preds)

yp_te_hybrid = predict_hybrid(hybrid_model, hybrid_te_dl)
yp_zd_hybrid = predict_hybrid(hybrid_model, hybrid_zd_dl)
m_te_hybrid = compute_metrics(y_te, (yp_te_hybrid >= 0.5).astype(int), yp_te_hybrid)
m_zd_hybrid = compute_metrics(y_zd, (yp_zd_hybrid >= 0.5).astype(int), yp_zd_hybrid)

# Latency
sample_hybrid = [torch.randint(0,1000,(1,128)), torch.ones(1,128,dtype=torch.long),
                 torch.randn(1, TFIDF_DIM), torch.tensor([0.0])]
lat_hybrid = bench_latency(hybrid_model, sample_hybrid)
n_params_hybrid = sum(p.numel() for p in hybrid_model.parameters())
log.info(f"  Hybrid: Test F1={m_te_hybrid['f1']*100:.2f}%  ZD F1={m_zd_hybrid['f1']*100:.2f}%  "
         f"P99={np.percentile(lat_hybrid,99):.2f}ms  params={n_params_hybrid/1e6:.1f}M")

# ═══════════════════════════════════════════════════
# REPORT
# ═══════════════════════════════════════════════════
print("\n" + "=" * 80)
print("  ABLATION STUDY — BERT-only vs TF-IDF-only vs Hybrid")
print("=" * 80)
print(f"\n  {'Model':<20} {'Params':>8} {'Test F1':>9} {'ZD F1':>9} {'AUROC':>8} {'FPR':>8} {'P99 ms':>8}")
print("  " + "-" * 72)

for name, m_te, m_zd, lat, n_p in [
    ("TF-IDF Only", m_te_tfidf, m_zd_tfidf, lat_tfidf, n_params_tfidf),
    ("BERT Only",   m_te_bert,  m_zd_bert,  lat_bert,  n_params_bert),
    ("Hybrid",      m_te_hybrid,m_zd_hybrid, lat_hybrid, n_params_hybrid),
]:
    p99 = np.percentile(lat, 99)
    print(f"  {name:<20} {n_p/1e6:>7.1f}M {m_te['f1']*100:>8.2f}% {m_zd['f1']*100:>8.2f}% "
          f"{m_te.get('auroc',0)*100:>7.2f}% {m_te['fpr']*100:>7.3f}% {p99:>7.2f}")

# Deltas
print(f"\n  F1 advantage of Hybrid over components:")
print(f"    vs TF-IDF:  {(m_te_hybrid['f1']-m_te_tfidf['f1'])*100:+.2f}pp (test)  {(m_zd_hybrid['f1']-m_zd_tfidf['f1'])*100:+.2f}pp (zero-day)")
print(f"    vs BERT:    {(m_te_hybrid['f1']-m_te_bert['f1'])*100:+.2f}pp (test)  {(m_zd_hybrid['f1']-m_zd_bert['f1'])*100:+.2f}pp (zero-day)")
print("=" * 80)

# Save results
results = {
    "tfidf_only": {
        "test": {"f1": m_te_tfidf["f1"], "auroc": m_te_tfidf.get("auroc",0), "fpr": m_te_tfidf["fpr"]},
        "zero_day": {"f1": m_zd_tfidf["f1"], "auroc": m_zd_tfidf.get("auroc",0), "fpr": m_zd_tfidf["fpr"]},
        "latency_p99_ms": round(float(np.percentile(lat_tfidf, 99)), 3),
        "params_M": round(n_params_tfidf/1e6, 1),
    },
    "bert_only": {
        "test": {"f1": m_te_bert["f1"], "auroc": m_te_bert.get("auroc",0), "fpr": m_te_bert["fpr"]},
        "zero_day": {"f1": m_zd_bert["f1"], "auroc": m_zd_bert.get("auroc",0), "fpr": m_zd_bert["fpr"]},
        "latency_p99_ms": round(float(np.percentile(lat_bert, 99)), 3),
        "params_M": round(n_params_bert/1e6, 1),
    },
    "hybrid": {
        "test": {"f1": m_te_hybrid["f1"], "auroc": m_te_hybrid.get("auroc",0), "fpr": m_te_hybrid["fpr"]},
        "zero_day": {"f1": m_zd_hybrid["f1"], "auroc": m_zd_hybrid.get("auroc",0), "fpr": m_zd_hybrid["fpr"]},
        "latency_p99_ms": round(float(np.percentile(lat_hybrid, 99)), 3),
        "params_M": round(n_params_hybrid/1e6, 1),
    },
}
with open(f"{OUT_DIR}/ablation_results.json", "w") as f:
    json.dump(results, f, indent=2)
log.info(f"Results saved to {OUT_DIR}/ablation_results.json")

#!/usr/bin/env python3
"""
pipelines/run_pipeline.py — EdgePhish-5G End-to-End Pipeline
=============================================================
Default: Full Hybrid BERT + TF-IDF (AlphaGateFusion + KD).
Usage:   python pipelines/run_pipeline.py --config configs/main_config.yaml

Stages:
  1  Setup (dirs, logging, config)
  2  Reproducibility seeds
  3  Load data (parquet splits or CSV + temporal_split)
  4  Validate data (scheme, labels, nulls — fail fast)
  5  Feature extraction (TF-IDF fit + transform; BERT tokenise)
  6  Build DataLoaders
  7  Initialise EdgePhish5G model
  8  Phase 1 — Head warm-up (BERT frozen)
  9  Phase 2 — Full KD training (differential LR)
  10 Evaluate (test + zero-day + slice-stratified)
  11 Platt calibration (tau* threshold search)
  12 Adversarial robustness sweep
  13 Latency benchmark
  14 free5GC integration validation
  15 Save all artifacts + figures
"""
import sys, os, json, logging, argparse
from pathlib import Path

# ── Fail fast on missing transformers ────────────────────────────────────────
try:
    import transformers
except ImportError:
    print("\n[FATAL] HuggingFace Transformers is required.\n"
          "  pip install transformers\n"
          "The hybrid BERT+TF-IDF pipeline cannot run without it.", file=sys.stderr)
    sys.exit(1)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from src.data.dataset          import EdgePhishDatasetLoader, temporal_split
from src.features.feature_extraction import FeatureExtractor
from src.models.edgephish      import EdgePhish5G, EdgePhishConfig
from src.training.trainer      import Trainer, benchmark_latency
from src.evaluation.metrics    import (compute_metrics, platt_calibrate,
                                       slice_stratified_eval)
from src.adversarial.evaluator import AdversarialEvaluator
from src.utils.io              import save_json
from src.utils.seeds           import set_seeds


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def setup_logging(log_dir: str, level: str = "INFO") -> logging.Logger:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    log_file = str(Path(log_dir) / "pipeline.log")
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(name)-30s | %(levelname)-7s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout),
                  logging.FileHandler(log_file, mode="w")],
        force=True,
    )
    return logging.getLogger("EdgePhish.Pipeline")


def validate_df(df: pd.DataFrame, name: str) -> None:
    log = logging.getLogger("EdgePhish.Validate")
    log.info(f"[{name}] n={len(df):,}")
    nulls = df[["url", "label"]].isnull().sum()
    if nulls.any():
        raise ValueError(f"[{name}] Null values: {nulls.to_dict()}")
    bad_labels = df["label"][~df["label"].isin([0, 1])]
    if len(bad_labels):
        raise ValueError(f"[{name}] Non-binary labels: {bad_labels.unique()[:5].tolist()}")
    bad_urls = ~df["url"].str.match(r"^[a-zA-Z]{0,3}(https?|ftp)://", na=False)
    if bad_urls.sum():
        raise ValueError(
            f"[{name}] {bad_urls.sum():,} URLs missing http/https/ftp scheme. "
            f"Examples: {df['url'][bad_urls].head(3).tolist()}"
        )
    # FTP URLs are accepted but will be normalized to http:// downstream
    ftp_urls = df["url"].str.match(r"^ftp://", na=False)
    if ftp_urls.sum():
        log.warning(
            f"[{name}] {ftp_urls.sum():,} ftp:// URLs found — "
            f"will be normalized to http:// by normalize_url()"
        )
    log.info(f"[{name}] PASS  phish={df['label'].mean()*100:.1f}%")


def ensure_slice(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if "slice" not in df.columns:
        logging.getLogger("EdgePhish.Pipeline").warning(
            f"[{name}] No 'slice' column — deriving heuristically."
        )
        df = df.copy()
        df["slice"] = EdgePhishDatasetLoader._annotate_slices(df["url"])
    return df


def load_splits(dataset_cfg: dict, seed: int, log: logging.Logger):
    # Allow env var to override config (portability across machines)
    raw  = os.environ.get("EDGEPHISH_DATA") or str(dataset_cfg.get("primary_path", ""))
    path = Path(raw) if Path(raw).is_absolute() else ROOT / raw

    def _is_parquet_dir(d: Path) -> bool:
        return d.is_dir() and all(
            (d / f"{s}.parquet").exists()
            for s in ["train", "val", "test", "zero_day"]
        )

    if _is_parquet_dir(path):
        log.info(f"[DataLoad] Parquet splits: {path}")
        dfs = {s: pd.read_parquet(path / f"{s}.parquet")
               for s in ["train", "val", "test", "zero_day"]}
        for df in dfs.values():
            df["url"]   = df["url"].astype(str)
            df["label"] = df["label"].astype(int)
        log.info(
            f"  train={len(dfs['train']):,}  val={len(dfs['val']):,}  "
            f"test={len(dfs['test']):,}  zero_day={len(dfs['zero_day']):,}"
        )
        return dfs["train"], dfs["val"], dfs["test"], dfs["zero_day"]

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: '{path}'\n"
            "Set dataset.primary_path in configs/main_config.yaml to either:\n"
            "  - a directory with train/val/test/zero_day.parquet files, OR\n"
            "  - a CSV file with 'url' and 'label' columns."
        )
    log.info(f"[DataLoad] CSV: {path}")
    loader = EdgePhishDatasetLoader(seed=seed)
    df     = loader.load_primary(str(path))
    return temporal_split(df)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset & DataLoader
# ─────────────────────────────────────────────────────────────────────────────

class _HybridDataset(Dataset):
    def __init__(self, X, y, ids=None, mask=None):
        self.X, self.y, self.ids, self.mask = X, y, ids, mask

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        d = {"tfidf": self.X[i], "labels": self.y[i]}
        if self.ids is not None:
            d["input_ids"]      = self.ids[i]
            d["attention_mask"] = self.mask[i]
        return d


def make_loader(X, labels, tokens=None, batch_size=32, shuffle=False) -> DataLoader:
    tX  = torch.tensor(X,      dtype=torch.float32)
    ty  = torch.tensor(labels, dtype=torch.float32)
    ids = tokens["input_ids"]      if tokens else None
    msk = tokens["attention_mask"] if tokens else None
    return DataLoader(_HybridDataset(tX, ty, ids, msk),
                      batch_size=batch_size, shuffle=shuffle, num_workers=0)


# ─────────────────────────────────────────────────────────────────────────────
# Model wrapper (for Platt calibration — sklearn-compatible)
# ─────────────────────────────────────────────────────────────────────────────

class _ModelWrapper:
    """Wraps EdgePhish5G for sklearn-compatible predict_proba interface.
    
    Required by CalibratedClassifierCV(cv='prefit') which validates the
    estimator implements fit() + predict_proba() even though fit() is
    never called on the base estimator in prefit mode.
    """
    _estimator_type = "classifier"
    classes_ = np.array([0, 1])

    def __init__(self, model, tokens: dict, device: str):
        self._model, self._tok, self._dev = model, tokens, device

    def fit(self, X, y=None):
        """No-op: model is already trained. Required by sklearn interface."""
        return self

    def get_params(self, deep=True):
        """Required by sklearn's clone() / parameter validation."""
        return {"model": self._model, "tokens": self._tok, "device": self._dev}

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Hard predictions. Required by sklearn classifier interface."""
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self._model.eval(); probs = []
        with torch.no_grad():
            for s in range(0, len(X), 512):
                e   = min(s + 512, len(X))
                tf  = torch.tensor(X[s:e], dtype=torch.float32, device=self._dev)
                ids = self._tok["input_ids"][s:e].to(self._dev)
                msk = self._tok["attention_mask"][s:e].to(self._dev)
                p   = self._model(ids, msk, tf).cpu().numpy()
                probs.append(p)
        arr = np.concatenate(probs)
        return np.column_stack([1.0 - arr, arr])


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline(config_path: str = "configs/main_config.yaml") -> dict:

    # Stage 1 — Setup
    with open(config_path) as f:
        cfg = yaml.safe_load(f) or {}

    dc  = cfg.get("dataset",  {})
    mc  = cfg.get("model",    {})
    tc  = cfg.get("training", {})
    fc  = cfg.get("feature_extraction", {}).get("tfidf", {})
    ac  = cfg.get("adversarial", {})
    lc  = cfg.get("latency",  {})
    cc  = cfg.get("calibration", {})
    oc  = cfg.get("output",   {})

    log_dir  = str(oc.get("log_dir",        "outputs/logs"))
    ckpt_dir = str(oc.get("checkpoint_dir", "outputs/artifacts"))
    fig_dir  = "outputs/figures"
    tbl_dir  = "outputs/tables"
    for d in (log_dir, ckpt_dir, fig_dir, tbl_dir, "outputs"):
        Path(d).mkdir(parents=True, exist_ok=True)

    log = setup_logging(log_dir, str(oc.get("log_level", "INFO")))
    log.info("=" * 70)
    log.info("  EdgePhish-5G — Hybrid BERT+TF-IDF Pipeline (v3-aligned)")
    log.info(f"  Config: {config_path}")
    log.info("=" * 70)

    # Save config snapshot for reproducibility
    with open("outputs/config_used.yaml", "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)

    seed       = int(tc.get("seed", 42))
    bs         = int(tc.get("batch_size", 32))
    wbs        = int(tc.get("warmup_batch_size", 128))
    device     = str(tc.get("device", "cpu"))
    tfidf_only = bool(tc.get("tfidf_only_baseline", False))

    if tfidf_only:
        log.warning("[!] tfidf_only_baseline=true — ABLATION mode only. NOT the full EdgePhish-5G.")

    # Stage 2 — Seeds
    log.info(f"[Stage 2] Reproducibility seed = {seed}")
    set_seeds(seed)

    # Stage 3 — Load data
    log.info("[Stage 3] Loading dataset splits…")
    train_df, val_df, test_df, zd_df = load_splits(dc, seed, log)
    train_df = ensure_slice(train_df, "train")
    val_df   = ensure_slice(val_df,   "val")
    test_df  = ensure_slice(test_df,  "test")
    zd_df    = ensure_slice(zd_df,    "zero_day")

    # Stage 4 — Validate
    log.info("[Stage 4] Validating splits…")
    for name, df in [("train", train_df), ("val", val_df),
                     ("test", test_df), ("zero_day", zd_df)]:
        validate_df(df, name)

    # Stage 5 — Feature extraction
    log.info("[Stage 5] Feature extraction…")
    extractor = FeatureExtractor(tfidf_config=fc, seed=seed,
                                 tfidf_only_baseline=tfidf_only)
    log.info("  [5a] Fitting TF-IDF pipeline on training set ONLY…")
    extractor.fit_tfidf(train_df["url"].tolist(), train_df["label"].values)
    log.info("  [5b] Transforming all splits…")
    X_tr = extractor.extract_tfidf(train_df["url"].tolist())
    X_va = extractor.extract_tfidf(val_df["url"].tolist())
    X_te = extractor.extract_tfidf(test_df["url"].tolist())
    X_zd = extractor.extract_tfidf(zd_df["url"].tolist())
    log.info(f"  TF-IDF dims: train={X_tr.shape} val={X_va.shape} "
             f"test={X_te.shape} zero_day={X_zd.shape}")
    actual_tfidf_dim = X_tr.shape[1]

    if not tfidf_only:
        log.info("  [5c] DistilBERT tokenisation (hybrid mode)…")
        tok_tr = extractor.extract_bert_tokens(train_df["url"].tolist())
        tok_va = extractor.extract_bert_tokens(val_df["url"].tolist())
        tok_te = extractor.extract_bert_tokens(test_df["url"].tolist())
        tok_zd = extractor.extract_bert_tokens(zd_df["url"].tolist())
        log.info("  BERT tokenisation: COMPLETE")
    else:
        tok_tr = tok_va = tok_te = tok_zd = None

    # Stage 6 — DataLoaders
    log.info("[Stage 6] Building DataLoaders…")
    warmup_loader = make_loader(X_tr, train_df["label"].values, tok_tr, wbs, True)
    train_loader  = make_loader(X_tr, train_df["label"].values, tok_tr, bs,  True)
    val_loader    = make_loader(X_va, val_df["label"].values,   tok_va, bs,  False)
    test_loader   = make_loader(X_te, test_df["label"].values,  tok_te, bs,  False)
    zd_loader     = make_loader(X_zd, zd_df["label"].values,    tok_zd, bs,  False)

    # Stage 7 — Model
    log.info("[Stage 7] Initialising EdgePhish5G (Hybrid BERT+TF-IDF)…")
    model_cfg = EdgePhishConfig(
        tfidf_input_dim       = actual_tfidf_dim,
        bert_projection_dim   = int(mc.get("bert_projection_dim",   256)),
        tfidf_projection_dim  = int(mc.get("tfidf_projection_dim",  256)),
        head_hidden_dim       = int(mc.get("head_hidden_dim",        256)),
        head_dropout          = float(mc.get("head_dropout",         0.20)),
        bert_dropout          = float(mc.get("bert_dropout",         0.10)),
        tfidf_dropout         = float(mc.get("tfidf_dropout",        0.30)),
        input_conditioned_gate= bool(mc.get("input_conditioned_gate", True)),
        decision_threshold    = float(mc.get("decision_threshold",   0.50)),
        temperature           = float(mc.get("temperature",           4.0)),
        lambda_kd             = float(mc.get("lambda_kd",            0.70)),
        seed                  = seed,
    )
    model = EdgePhish5G(cfg=model_cfg)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"  tfidf_dim={actual_tfidf_dim}  head_in={model_cfg.head_input_dim}  "
             f"params={n_params/1e6:.1f}M  device={device}")

    # Stage 8 — Phase 1: Head warm-up (BERT frozen)
    we  = int(tc.get("warmup_epochs", 3))
    wlr = float(tc.get("warmup_lr",  1e-3))
    log.info(f"[Stage 8] Phase 1 — Warm-up  epochs={we}  lr={wlr}  (BERT frozen)")
    for p in model.bert.encoder.parameters():
        p.requires_grad = False
    w_opt = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=wlr, weight_decay=float(tc.get("weight_decay", 0.01)),
    )
    w_trainer = Trainer(model=model, cfg=model_cfg, optimizer=w_opt,
                        device=device, checkpoint_dir=ckpt_dir)
    w_trainer.train(warmup_loader, val_loader, n_epochs=we, patience=max(we, 3))
    for p in model.bert.encoder.parameters():
        p.requires_grad = True
    log.info("  BERT encoder unfrozen -> Phase 2")

    # Stage 9 — Phase 2: Full KD
    fke = int(tc.get("full_kd_epochs", 15))
    blr = float(tc.get("learning_rate",  2e-5))
    hlr = float(tc.get("head_lr",        1e-4))
    pat = int(tc.get("patience",         5))
    log.info(f"[Stage 9] Phase 2 — Full KD  epochs={fke}  bert_lr={blr}  head_lr={hlr}")
    optimizer = torch.optim.AdamW([
        {"params": model.bert.parameters(),   "lr": blr},
        {"params": model.tfidf.parameters(),  "lr": hlr},
        {"params": model.fusion.parameters(), "lr": hlr},
        {"params": model.head.parameters(),   "lr": hlr},
    ], weight_decay=float(tc.get("weight_decay", 0.01)))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=fke, eta_min=1e-6)
    trainer   = Trainer(model=model, cfg=model_cfg, optimizer=optimizer,
                        scheduler=scheduler, device=device, checkpoint_dir=ckpt_dir)
    trainer.train(train_loader, val_loader, n_epochs=fke, patience=pat)

    # Stage 10 — Evaluate
    log.info("[Stage 10] Evaluating…")
    thr      = model_cfg.decision_threshold
    yt_te    = test_df["label"].values
    yt_zd    = zd_df["label"].values
    yp_te    = trainer.predict_proba(test_loader)
    yp_zd    = trainer.predict_proba(zd_loader)
    ypred_te = (yp_te >= thr).astype(int)
    ypred_zd = (yp_zd >= thr).astype(int)
    m_te     = compute_metrics(yt_te, ypred_te, yp_te, thr)
    m_zd     = compute_metrics(yt_zd, ypred_zd, yp_zd, thr)
    log.info(f"  [TEST]     F1={m_te['f1']*100:.2f}%  AUROC={m_te.get('auroc',0)*100:.2f}%  FPR={m_te['fpr']*100:.3f}%")
    log.info(f"  [ZERO-DAY] F1={m_zd['f1']*100:.2f}%  AUROC={m_zd.get('auroc',0)*100:.2f}%  FPR={m_zd['fpr']*100:.3f}%")
    sl_te = slice_stratified_eval(yt_te, ypred_te, yp_te, test_df["slice"].values)
    sl_zd = slice_stratified_eval(yt_zd, ypred_zd, yp_zd, zd_df["slice"].values)

    # Stage 11 — Platt calibration
    log.info("[Stage 11] Platt calibration…")
    target_fpr = float(cc.get("target_fpr", 0.007))
    wrapper    = _ModelWrapper(trainer.model, tok_va, device)
    calib      = platt_calibrate(wrapper, X_va, val_df["label"].values, target_fpr)
    tau        = calib["recommended_tau"]
    m_te_cal   = compute_metrics(yt_te, (yp_te >= tau).astype(int), yp_te, tau)
    log.info(f"  tau*={tau:.3f}  FPR@tau*={calib['fpr_at_tau']*100:.3f}%  F1@tau*={calib['f1_at_tau']*100:.2f}%")
    if "threshold_table" in calib:
        tbl_path = "outputs/tables/calibration_threshold_sweep.csv"
        calib["threshold_table"].to_csv(tbl_path, index=False)
        log.info(f"  Threshold table saved -> {tbl_path}")

    all_metrics = {
        "test":          m_te,
        "test_calibrated": m_te_cal,
        "zero_day":      m_zd,
        "slice_test":    sl_te,
        "slice_zero_day":sl_zd,
        "calibration":   {"recommended_tau": tau,
                          "fpr_at_tau":  calib["fpr_at_tau"],
                          "f1_at_tau":   calib["f1_at_tau"],
                          "target_fpr":  target_fpr},
    }

    # Stage 12 — Adversarial
    log.info("[Stage 12] Adversarial robustness sweep…")
    atk_types = ac.get("attack_types")
    rates     = ac.get("rates", [0.05, 0.10, 0.20, 0.30])
    adv_n     = min(2000, len(test_df))
    rng       = np.random.default_rng(seed)
    pi, li    = np.where(yt_te == 1)[0], np.where(yt_te == 0)[0]
    ne        = adv_n // 2
    ai        = np.concatenate([rng.choice(pi, min(ne, len(pi)), replace=False),
                                 rng.choice(li, min(ne, len(li)), replace=False)])
    rng.shuffle(ai)
    adv_urls   = [test_df["url"].iloc[i] for i in ai]
    adv_labels = yt_te[ai]
    adv_tok    = {k: v[ai] for k, v in tok_te.items()} if tok_te else None

    def _adv_predict(Xp: np.ndarray, bert_tokens_new=None) -> np.ndarray:
        """Adversarial prediction function.
        
        Args:
            Xp: TF-IDF features re-extracted from perturbed URLs.
            bert_tokens_new: BERT tokens re-tokenised from perturbed URLs.
                If None, falls back to original (pre-perturbation) tokens.
        """
        # Use re-tokenised BERT tokens if available (Fix 7), else fallback
        tokens = bert_tokens_new if bert_tokens_new is not None else adv_tok
        if tokens is None:
            raise RuntimeError("BERT tokens required for adversarial evaluation in hybrid mode.")
        model.eval(); ps = []
        with torch.no_grad():
            for s in range(0, len(Xp), 512):
                e  = min(s + 512, len(Xp))
                tf = torch.tensor(Xp[s:e], dtype=torch.float32, device=device)
                ids= tokens["input_ids"][s:e].to(device)
                msk= tokens["attention_mask"][s:e].to(device)
                ps.append(model(ids, msk, tf).cpu().numpy())
        return np.concatenate(ps).astype(np.float32)

    adv_ev  = AdversarialEvaluator(attack_types=atk_types, rates=rates,
                                    seed=int(ac.get("base_seed", seed)))
    adv_res = adv_ev.evaluate_model(_adv_predict, adv_urls, adv_labels, extractor)

    # Stage 13 — Latency
    log.info("[Stage 13] Latency benchmark…")
    sla = float(lc.get("sla_p99_ms", 10.0))
    lat = benchmark_latency(
        model          = trainer.model,
        sample_tfidf   = X_te[:1],
        sample_tokens  = {k: v[:1] for k, v in tok_te.items()} if tok_te else None,
        n_warmup       = int(lc.get("n_warmup",  100)),
        n_measure      = int(lc.get("n_measure", 1000)),
        device         = device,
    )
    lat["sla_p99_ms"]  = sla
    lat["sla_p99_pass"]= lat["p99_ms"] < sla

    # Stage 14 — free5GC
    log.info("[Stage 14] free5GC integration validation…")
    f5r = {}
    try:
        from src.utils.free5gc_sim import Free5GCValidator
        v   = Free5GCValidator(output_dir="outputs/free5gc")
        f5r = v.run_full_validation(
            urls   = test_df["url"].iloc[:500].tolist(),
            labels = yt_te[:500],
        )
    except Exception as exc:
        log.warning(f"  free5GC validation non-fatal error: {exc}")
        f5r = {"error": str(exc)}

    # Stage 15 — Save
    log.info("[Stage 15] Saving artifacts…")
    save_json(all_metrics, "outputs/metrics.json")
    save_json(adv_res,     "outputs/adversarial.json")
    save_json(lat,         "outputs/latency.json")
    save_json(f5r,         "outputs/free5gc_validation.json")

    # Model checkpoint (torch tensors + plain dicts only — no sklearn objects)
    ckpt_path = Path(ckpt_dir) / "final_model.pt"
    torch.save({
        "model_state_dict": trainer.model.state_dict(),
        "model_config":     model_cfg.__dict__,
        "seed":             seed,
        "best_tau":         tau,
        "trainer_state":    trainer.state.__dict__,
    }, str(ckpt_path))
    log.info(f"  Model checkpoint -> {ckpt_path}")

    # Save TF-IDF pipeline separately via joblib (sklearn standard format)
    import joblib
    tfidf_path = Path(ckpt_dir) / "tfidf_pipeline.joblib"
    joblib.dump(extractor._tfidf_pipeline, str(tfidf_path))
    log.info(f"  TF-IDF pipeline  -> {tfidf_path}")

    # ── Summary ───────────────────────────────────────────────────────────────
    log.info("\n" + "=" * 65)
    log.info("  PIPELINE COMPLETE — RESULTS SUMMARY")
    log.info("=" * 65)
    log.info(f"  Architecture   : Hybrid BERT+TF-IDF (EdgePhish-5G)")
    log.info(f"  Test  F1       : {m_te['f1']*100:.2f}%")
    log.info(f"  Test  AUROC    : {m_te.get('auroc',0)*100:.2f}%")
    log.info(f"  Test  FPR      : {m_te['fpr']*100:.3f}%")
    log.info(f"  Test  F1@tau*   : {m_te_cal['f1']*100:.2f}%  (tau*={tau:.3f})")
    log.info(f"  Zero-Day F1    : {m_zd['f1']*100:.2f}%")
    log.info(f"  Latency P99    : {lat['p99_ms']:.3f} ms  SLA={'PASS' if lat['sla_p99_pass'] else 'FAIL'}")
    log.info(f"  Checkpoint     : {ckpt_path}")
    log.info(f"  Outputs        : outputs/")
    log.info("=" * 65)

    return {"metrics": all_metrics, "adversarial": adv_res, "latency": lat, "free5gc": f5r}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EdgePhish-5G Hybrid Pipeline")
    parser.add_argument("--config", default="configs/main_config.yaml",
                        help="Path to YAML config file")
    args = parser.parse_args()

    log = logging.getLogger("EdgePhish.Pipeline")
    try:
        run_pipeline(args.config)
    except FileNotFoundError as e:
        log.error(f"[FATAL — FileNotFound] {e}"); sys.exit(1)
    except ValueError as e:
        log.error(f"[FATAL — Validation] {e}"); sys.exit(2)
    except RuntimeError as e:
        log.error(f"[FATAL — Runtime] {e}"); sys.exit(3)
    except ImportError as e:
        log.error(f"[FATAL — Dependency] {e}"); sys.exit(1)
    except Exception as e:
        log.exception(f"[FATAL — Unexpected] {e}"); sys.exit(3)

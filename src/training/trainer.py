"""
trainer.py — EdgePhish-5G Training + Latency Benchmark (PATCHED v3-aligned)
=============================================================================
Implements Trainer (two-phase KD) and benchmark_latency().
All fixes from original train.py are preserved verbatim.
"""

import logging, time
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, field

logger = logging.getLogger("EdgePhish-5G.Train")


@dataclass
class TrainerState:
    epoch:              int   = 0
    best_val_f1:        float = 0.0
    best_epoch:         int   = 0
    val_f1_history:     List[float] = field(default_factory=list)
    train_loss_history: List[float] = field(default_factory=list)


class Trainer:
    """
    Trainer for EdgePhish-5G. Supports two-phase protocol (paper §IV-E):
      Phase 1: head warm-up (BERT frozen)
      Phase 2: full KD with differential LR

    Loss (paper §IV-B, Eq. 1):
      L = (1-λ)·BCE(y, ŷ_S) + λ·T²·KL(σ(z_T/T) ∥ σ(z_S/T))
    Falls back to pure BCE when teacher logits are absent.
    """

    def __init__(self, model, cfg, optimizer, scheduler=None,
                 device: str = "cpu", checkpoint_dir: str = "outputs/artifacts"):
        self.model          = model
        self.cfg            = cfg
        self.optimizer      = optimizer
        self.scheduler      = scheduler
        self.device         = device
        self.checkpoint_dir = checkpoint_dir
        self.state          = TrainerState()
        self.model.to(device)
        Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
        logger.info(f"[Trainer] device={device}  ckpt_dir={checkpoint_dir}")

    # ── Public API ────────────────────────────────────────────────────────────

    def train(self, train_loader, val_loader, n_epochs: int, patience: int = 5) -> None:
        logger.info(f"[Trainer] Starting  n_epochs={n_epochs}  patience={patience}")
        self._train_loop(train_loader, val_loader, n_epochs, patience)

    def predict_proba(self, loader) -> np.ndarray:
        if len(loader.dataset) == 0:
            raise RuntimeError("predict_proba() received empty DataLoader.")
        self.model.eval()
        all_probs: List[np.ndarray] = []
        with torch.no_grad():
            for batch in loader:
                all_probs.append(self._forward(batch).cpu().numpy())
        return np.concatenate(all_probs, axis=0).astype(np.float32)

    # ── Training loop ─────────────────────────────────────────────────────────

    def _train_loop(self, train_loader, val_loader, n_epochs, patience) -> None:
        for epoch in range(1, n_epochs + 1):
            self.state.epoch = epoch
            train_loss = self._train_epoch(train_loader)
            val_f1     = self._eval_epoch(val_loader)
            self.state.train_loss_history.append(train_loss)
            self.state.val_f1_history.append(val_f1)

            if val_f1 > self.state.best_val_f1:
                self.state.best_val_f1 = val_f1
                self.state.best_epoch  = epoch
                self._save_checkpoint("best")

            logger.info(
                f"[Epoch {epoch:>2}/{n_epochs}] "
                f"loss={train_loss:.4f}  val_f1={val_f1*100:.2f}%  "
                f"best={self.state.best_val_f1*100:.2f}% (ep {self.state.best_epoch})"
            )

            # FIX H-4: early stopping when best in patience window ≤ global best
            if len(self.state.val_f1_history) >= patience:
                recent = self.state.val_f1_history[-patience:]
                if max(recent) <= self.state.best_val_f1 and epoch > patience:
                    logger.info(f"[EarlyStopping] Stopped at epoch {epoch}.")
                    break

            if self.scheduler is not None:
                self.scheduler.step()

        best_path = Path(self.checkpoint_dir) / "best.pt"
        if best_path.exists():
            ckpt = torch.load(str(best_path), map_location=self.device, weights_only=True)
            self.model.load_state_dict(ckpt["model"])
            logger.info(f"[Trainer] Best checkpoint reloaded (epoch {self.state.best_epoch})")

    def _train_epoch(self, loader) -> float:
        self.model.train(); total_loss = 0.0
        for batch in loader:
            self.optimizer.zero_grad()
            loss = self._compute_loss(batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            total_loss += loss.item()
        return total_loss / max(len(loader), 1)

    def _eval_epoch(self, loader) -> float:
        from sklearn.metrics import f1_score as sk_f1
        self.model.eval(); preds, trues = [], []
        with torch.no_grad():
            for batch in loader:
                probs = self._forward(batch)
                preds.extend((probs >= self.cfg.decision_threshold).cpu().numpy().astype(int).tolist())
                trues.extend(batch["labels"].cpu().numpy().astype(int).tolist())
        return float(sk_f1(trues, preds, zero_division=0))

    # ── Forward + loss ────────────────────────────────────────────────────────

    def _forward(self, batch: Dict) -> torch.Tensor:
        return self.model(
            batch["input_ids"].to(self.device),
            batch["attention_mask"].to(self.device),
            batch["tfidf"].to(self.device),
        )

    def _compute_loss(self, batch: Dict) -> torch.Tensor:
        labels         = batch["labels"].to(self.device)
        y_prob_student = self._forward(batch)
        loss_bce       = F.binary_cross_entropy(y_prob_student, labels)

        if "teacher_logits" in batch:
            teacher_logits = batch["teacher_logits"].to(self.device)
            T, lam = self.cfg.temperature, self.cfg.lambda_kd
            p_teacher = torch.sigmoid(teacher_logits / T)
            eps = 1e-7
            student_logit = torch.log((y_prob_student + eps) / (1.0 - y_prob_student + eps))
            p_student     = torch.sigmoid(student_logit / T)
            loss_kd = (
                p_teacher * torch.log((p_teacher + eps) / (p_student + eps))
                + (1.0 - p_teacher) * torch.log((1.0 - p_teacher + eps) / (1.0 - p_student + eps))
            ).mean()
            return (1.0 - lam) * loss_bce + lam * (T ** 2) * loss_kd
        return loss_bce

    def _save_checkpoint(self, name: str) -> None:
        path = Path(self.checkpoint_dir) / f"{name}.pt"
        torch.save({"model": self.model.state_dict(), "state": self.state.__dict__}, str(path))
        logger.debug(f"[Checkpoint] Saved -> {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Latency benchmark
# ═══════════════════════════════════════════════════════════════════════════════

def benchmark_latency(
    model,
    tfidf_sample:  Optional[np.ndarray] = None,
    token_sample:  Optional[Dict]       = None,
    sample_tfidf:  Optional[np.ndarray] = None,
    sample_tokens: Optional[Dict]       = None,
    n_warmup:  int = 100,
    n_measure: int = 1000,
    device:    str = "cpu",
) -> Dict:
    """
    Per-URL inference latency benchmark for the full hybrid model.
    Accepts both naming conventions (tfidf_sample / sample_tfidf, etc.).
    Returns mean, median, p50, p95, p99, max, std (all in ms).
    FIX H-5: p99_ms = np.percentile(arr, 99)  (was arr.max()).
    """
    if tfidf_sample is None and sample_tfidf is not None:
        tfidf_sample = sample_tfidf
    if token_sample is None and sample_tokens is not None:
        token_sample = sample_tokens
    if tfidf_sample is None:
        raise ValueError("benchmark_latency() requires tfidf_sample (or sample_tfidf).")
    if token_sample is None:
        raise ValueError("benchmark_latency() requires token_sample (or sample_tokens).")

    model.eval(); model.to(device)
    t_tfidf = torch.tensor(tfidf_sample, dtype=torch.float32, device=device)
    t_ids   = token_sample["input_ids"].to(device)
    t_mask  = token_sample["attention_mask"].to(device)
    latencies: List[float] = []

    with torch.no_grad():
        for _ in range(n_warmup):
            model(t_ids, t_mask, t_tfidf)
        for _ in range(n_measure):
            t0 = time.perf_counter()
            model(t_ids, t_mask, t_tfidf)
            latencies.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies)
    result = {
        "mean_ms":      round(float(np.mean(arr)), 4),
        "median_ms":    round(float(np.median(arr)), 4),
        "p50_ms":       round(float(np.percentile(arr, 50)), 4),
        "p95_ms":       round(float(np.percentile(arr, 95)), 4),
        "p99_ms":       round(float(np.percentile(arr, 99)), 4),
        "max_ms":       round(float(np.max(arr)), 4),
        "std_ms":       round(float(np.std(arr)), 4),
        "n_warmup":     n_warmup,
        "n_measure":    n_measure,
        "sla_p99_pass": bool(float(np.percentile(arr, 99)) < 10.0),
    }
    logger.info(
        f"[Latency] mean={result['mean_ms']:.3f}ms  "
        f"P50={result['p50_ms']:.3f}ms  P95={result['p95_ms']:.3f}ms  "
        f"P99={result['p99_ms']:.3f}ms  "
        f"SLA({'PASS' if result['sla_p99_pass'] else 'FAIL'})"
    )
    return result

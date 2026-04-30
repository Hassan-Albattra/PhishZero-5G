"""
edgephish.py — EdgePhish-5G Hybrid Model Architecture (PATCHED v3-aligned)
===========================================================================
Architecture (paper §IV):
  BERT branch:  DistilBERT-base → Linear(768→256) → LayerNorm
  TF-IDF branch: Linear(2048→512) → GELU → Dropout → Linear(512→256) → LN
  Fusion gate:  α-gate: z_f = α·z_B + (1-α)·z_T  (input-conditioned MLP)
  Head:         concat([z_f, z_B, z_T]) → FC(768→256) → GELU → Drop → FC(256→1)

FIX C-5: head_input_dim is sum of all three branch dims (not bert_proj × 3).
"""

import logging
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

logger = logging.getLogger("EdgePhish-5G.Model")


@dataclass
class EdgePhishConfig:
    # BERT branch
    bert_hidden_dim:        int   = 768
    bert_projection_dim:    int   = 256
    bert_dropout:           float = 0.10
    # TF-IDF branch
    tfidf_input_dim:        int   = 2048
    tfidf_projection_dim:   int   = 256
    tfidf_dropout:          float = 0.30
    # Fusion & head
    fusion_strategy:        str   = 'alpha_gate'
    input_conditioned_gate: bool  = True
    head_hidden_dim:        int   = 256
    head_dropout:           float = 0.20
    # Training
    seed:                   int   = 42
    decision_threshold:     float = 0.50
    temperature:            float = 4.0
    lambda_kd:              float = 0.70

    @property
    def fused_dim(self) -> int:
        return self.bert_projection_dim

    @property
    def head_input_dim(self) -> int:
        """FIX C-5: correct sum of all three branch outputs."""
        return self.fused_dim + self.bert_projection_dim + self.tfidf_projection_dim


class BERTBranch(nn.Module):
    def __init__(self, cfg: EdgePhishConfig):
        super().__init__()
        from transformers import DistilBertModel
        self.encoder    = DistilBertModel.from_pretrained('distilbert-base-uncased')
        self.projection = nn.Linear(cfg.bert_hidden_dim, cfg.bert_projection_dim)
        self.dropout    = nn.Dropout(cfg.bert_dropout)
        self.norm       = nn.LayerNorm(cfg.bert_projection_dim)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]
        return self.norm(self.projection(self.dropout(cls)))


class TFIDFBranch(nn.Module):
    def __init__(self, cfg: EdgePhishConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.tfidf_input_dim, cfg.tfidf_projection_dim * 2),
            nn.GELU(),
            nn.Dropout(cfg.tfidf_dropout),
            nn.Linear(cfg.tfidf_projection_dim * 2, cfg.tfidf_projection_dim),
            nn.LayerNorm(cfg.tfidf_projection_dim),
        )

    def forward(self, x):
        return self.net(x)


class AlphaGateFusion(nn.Module):
    """Input-conditioned alpha gate (paper §IV-A, PB-1)."""
    def __init__(self, cfg: EdgePhishConfig):
        super().__init__()
        gate_in = (cfg.bert_projection_dim + cfg.tfidf_projection_dim
                   if cfg.input_conditioned_gate else 1)
        self.gate_net = nn.Sequential(
            nn.Linear(gate_in, cfg.bert_projection_dim),
            nn.Sigmoid(),
        )

    def forward(self, bert_feat, tfidf_feat):
        assert bert_feat.size(-1) == tfidf_feat.size(-1), (
            f"AlphaGateFusion: bert_feat dim {bert_feat.size(-1)} != "
            f"tfidf_feat dim {tfidf_feat.size(-1)}. "
            "Set bert_projection_dim == tfidf_projection_dim in config."
        )
        gate_input = torch.cat([bert_feat, tfidf_feat], dim=-1)
        alpha = self.gate_net(gate_input)
        return alpha * bert_feat + (1.0 - alpha) * tfidf_feat


class ClassificationHead(nn.Module):
    def __init__(self, cfg: EdgePhishConfig):
        super().__init__()
        in_dim = cfg.head_input_dim
        logger.debug(
            f"[ClassificationHead] in_dim={in_dim} "
            f"(fused={cfg.fused_dim}+bert={cfg.bert_projection_dim}+tfidf={cfg.tfidf_projection_dim})"
        )
        self.net = nn.Sequential(
            nn.Linear(in_dim, cfg.head_hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.head_dropout),
            nn.Linear(cfg.head_hidden_dim, 1),
        )

    def forward(self, x):
        return torch.sigmoid(self.net(x)).squeeze(-1)


class EdgePhish5G(nn.Module):
    """Full hybrid EdgePhish-5G model: BERT + TF-IDF + alpha fusion + head."""
    def __init__(self, cfg: Optional[EdgePhishConfig] = None):
        super().__init__()
        self.cfg    = cfg or EdgePhishConfig()
        self.bert   = BERTBranch(self.cfg)
        self.tfidf  = TFIDFBranch(self.cfg)
        self.fusion = AlphaGateFusion(self.cfg)
        self.head   = ClassificationHead(self.cfg)

    def forward(self, input_ids, attention_mask, tfidf_features):
        b = self.bert(input_ids, attention_mask)
        t = self.tfidf(tfidf_features)
        f = self.fusion(b, t)
        combined = torch.cat([f, b, t], dim=-1)
        return self.head(combined)

"""
feature_extraction.py — EdgePhish-5G Feature Extraction (v3-aligned)
======================================================================
TF-IDF pipeline: TfidfVectorizer(50K) → chi2(5K) → TruncatedSVD(2048)
BERT tokeniser:  DistilBertTokenizerFast (fail-fast if unavailable in hybrid mode)
"""

import logging
import numpy as np
from typing import List, Optional, Dict

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.decomposition import TruncatedSVD
from sklearn.pipeline import Pipeline

logger = logging.getLogger("EdgePhish-5G.FeatureExtraction")

_DEFAULT_TFIDF_CFG = {
    "ngram_range":    [2, 4],
    "analyzer":       "char_wb",
    "max_features":   50_000,
    "chi2_k":         5_000,
    "svd_components": 2_048,
}


class FeatureExtractor:
    """
    Dual-branch feature extractor.

    Parameters
    ----------
    tfidf_config : dict, optional — overrides any _DEFAULT_TFIDF_CFG key.
    seed         : int            — for TruncatedSVD reproducibility.
    tfidf_only_baseline : bool    — True only for ablation; disables BERT.
    """
    def __init__(
        self,
        tfidf_config: Optional[Dict] = None,
        seed: int = 42,
        tfidf_only_baseline: bool = False,
    ):
        cfg          = {**_DEFAULT_TFIDF_CFG, **(tfidf_config or {})}
        ngram_range  = tuple(cfg["ngram_range"])
        analyzer     = str(cfg["analyzer"])
        max_features = int(cfg["max_features"])
        chi2_k       = int(cfg["chi2_k"])
        svd_k        = int(cfg["svd_components"])

        self._seed               = seed
        self._fitted             = False
        self._tfidf_only_baseline = tfidf_only_baseline

        self._tfidf_pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                analyzer=analyzer, ngram_range=ngram_range,
                max_features=max_features, sublinear_tf=True, min_df=3,
            )),
            ("chi2", SelectKBest(chi2, k=chi2_k)),
            ("svd",  TruncatedSVD(n_components=svd_k, random_state=seed)),
        ])
        logger.info(
            f"[FeatureExtractor] TfidfVec({max_features})->chi2({chi2_k})->SVD({svd_k}) "
            f"ngram={ngram_range} analyzer={analyzer}"
        )

        self._tokenizer = None
        if not tfidf_only_baseline:
            self._load_tokenizer()

    # ── TF-IDF ────────────────────────────────────────────────────────────────

    def fit_tfidf(self, urls: List[str], labels: np.ndarray) -> None:
        """Fit TF-IDF→chi2→SVD on training URLs ONLY."""
        logger.info(f"[FeatureExtractor] Fitting on {len(urls):,} train URLs…")
        self._tfidf_pipeline.fit(urls, labels)
        self._fitted = True
        logger.info(
            f"[FeatureExtractor] Fit complete. "
            f"Output dim: {self._tfidf_pipeline.named_steps['svd'].n_components}"
        )

    def extract_tfidf(self, urls: List[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call fit_tfidf(train_urls, train_labels) before extract_tfidf().")
        return np.asarray(self._tfidf_pipeline.transform(urls), dtype=np.float32)

    # ── BERT tokeniser ────────────────────────────────────────────────────────

    def _load_tokenizer(self) -> None:
        try:
            from transformers import DistilBertTokenizerFast
            self._tokenizer = DistilBertTokenizerFast.from_pretrained(
                "distilbert-base-uncased"
            )
            logger.info("[FeatureExtractor] DistilBertTokenizerFast loaded.")
        except Exception as exc:
            logger.warning(f"[FeatureExtractor] Tokenizer load failed: {exc}")
            self._tokenizer = None

    def extract_bert_tokens(
        self,
        urls: List[str],
        max_length: int = 128,
        batch_size: int = 512,
    ) -> Optional[Dict]:
        """
        Tokenise URLs. Returns dict with 'input_ids' and 'attention_mask',
        or raises RuntimeError if tokenizer is unavailable in hybrid mode.
        """
        if self._tfidf_only_baseline:
            return None
        if self._tokenizer is None:
            raise RuntimeError(
                "DistilBERT tokenizer is not loaded. "
                "Install transformers: pip install transformers. "
                "The hybrid pipeline CANNOT run without it."
            )
        import torch
        logger.info(f"[FeatureExtractor] Tokenising {len(urls):,} URLs (max_length={max_length})…")
        all_ids, all_mask = [], []
        for start in range(0, len(urls), batch_size):
            enc = self._tokenizer(
                urls[start:start + batch_size],
                padding="max_length", truncation=True,
                max_length=max_length, return_tensors="pt",
            )
            all_ids.append(enc["input_ids"])
            all_mask.append(enc["attention_mask"])
        return {
            "input_ids":      torch.cat(all_ids,  dim=0),
            "attention_mask": torch.cat(all_mask, dim=0),
        }

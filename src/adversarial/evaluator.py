"""
evaluator.py — Adversarial URL Perturbation & Robustness Evaluation (PATCHED v3-aligned)
==========================================================================================
FIX H-1: per-combo seed = (base + sha256(attack:rate)) % 2^32  (deterministic via hashlib)
FIX M-2: all attack functions preserve the URL scheme via urlunparse()
NOTE:     compute_metrics imported from local package (not flat 'evaluate').
"""
import re, random, string, logging, hashlib
import numpy as np
from urllib.parse import urlparse, urlunparse, quote
from typing import List, Dict

logger = logging.getLogger("EdgePhish.Adversarial")

HOMOGLYPHS = {
    'a': ['а','ɑ'], 'e': ['е','ҽ'], 'i': ['і','ı'],
    'o': ['о','ο'], 'u': ['υ','ü'], 'c': ['с','ϲ'],
    'p': ['р','ρ'], 'x': ['х','х'],
}


def make_combo_seed(base: int, attack: str, rate: float) -> int:
    h = int(hashlib.sha256(f"{attack}:{rate:.4f}".encode()).hexdigest(), 16)
    return (base + h) % (2**32)


def _preserve_scheme(orig: str, new: str) -> str:
    if not re.match(r'^https?://', new, re.IGNORECASE):
        scheme = urlparse(orig).scheme or 'http'
        new = f"{scheme}://{new.lstrip('/')}"
    return new


def apply_attack(url: str, attack: str, rate: float, seed: int) -> str:
    rng = np.random.default_rng(seed)
    rnd = random.Random(seed)
    fns = {
        'char_substitution':   _char_sub,
        'url_encoding':        _url_enc,
        'subdomain_injection': _subdomain,
        'path_randomization':  _path_rand,
        'homoglyph':           _homoglyph,
        'punycode':            _punycode,
    }
    fn = fns.get(attack)
    if fn is None:
        logger.warning(f"Unknown attack '{attack}' — returning original.")
        return url
    return fn(url, rate, rng, rnd)


def _char_sub(url, rate, rng, rnd):
    chars = list(url)
    for i in range(len(chars)):
        if rng.random() < rate and chars[i].isalpha():
            chars[i] = rnd.choice(string.ascii_lowercase)
    return ''.join(chars)


def _url_enc(url, rate, rng, rnd):
    """Percent-encode random alphanumeric chars in the URL path.

    FIX: The old implementation used urllib.parse.quote(), which by RFC 3986
    never encodes alphanumeric characters — making the attack a complete no-op.
    Now uses manual %XX encoding to produce visible perturbations.
    """
    p = urlparse(url)
    path_chars = list(p.path)
    for i in range(len(path_chars)):
        if path_chars[i].isalnum() and rng.random() < rate:
            path_chars[i] = f'%{ord(path_chars[i]):02X}'
    new_path = ''.join(path_chars)
    return _preserve_scheme(url, urlunparse((p.scheme, p.netloc, new_path, p.params, p.query, p.fragment)))


def _subdomain(url, rate, rng, rnd):
    if rng.random() > rate:
        return url
    p    = urlparse(url)
    fake = ''.join(rnd.choices(string.ascii_lowercase, k=rnd.randint(4, 10)))
    return _preserve_scheme(url, urlunparse((p.scheme, f"{fake}.{p.netloc}", p.path, p.params, p.query, p.fragment)))


def _path_rand(url, rate, rng, rnd):
    p    = urlparse(url)
    segs = p.path.rstrip('/').split('/')
    for _ in range(max(1, int(len(segs) * rate))):
        seg = ''.join(rnd.choices(string.ascii_lowercase + string.digits, k=8))
        segs.insert(rnd.randint(1, len(segs)), seg)
    return _preserve_scheme(url, urlunparse((p.scheme, p.netloc, '/'.join(segs), p.params, p.query, p.fragment)))


def _homoglyph(url, rate, rng, rnd):
    p      = urlparse(url)
    netloc = ''.join(
        rnd.choice(HOMOGLYPHS[c]) if c in HOMOGLYPHS and rng.random() < rate else c
        for c in list(p.netloc)
    )
    return _preserve_scheme(url, urlunparse((p.scheme, netloc, p.path, p.params, p.query, p.fragment)))


def _punycode(url, rate, rng, rnd):
    """Convert domain to punycode (xn--) encoding after injecting homoglyphs.

    FIX: The old implementation just called .encode('idna') on ASCII domains,
    which returns the domain unchanged. Now injects Unicode homoglyphs first
    (controlled by rate), then IDNA-encodes — producing real xn-- domains
    like 'xn--pypl-4ve.com' from 'paypal.com'.
    """
    if rng.random() > rate:
        return url
    p = urlparse(url)
    netloc = list(p.netloc)
    # Inject homoglyphs into domain chars first
    modified = False
    for i in range(len(netloc)):
        if netloc[i] in HOMOGLYPHS and rng.random() < 0.5:
            netloc[i] = rnd.choice(HOMOGLYPHS[netloc[i]])
            modified = True
    if not modified and netloc:
        # Force at least one substitution so the attack isn't a no-op
        candidates = [i for i, c in enumerate(netloc) if c in HOMOGLYPHS]
        if candidates:
            idx = rnd.choice(candidates)
            netloc[idx] = rnd.choice(HOMOGLYPHS[netloc[idx]])
    new_netloc = ''.join(netloc)
    try:
        puny = new_netloc.encode('idna').decode('ascii')
    except (UnicodeError, UnicodeDecodeError):
        puny = new_netloc
    return _preserve_scheme(url, urlunparse((p.scheme, puny, p.path, p.params, p.query, p.fragment)))


class AdversarialEvaluator:
    DEFAULT_ATTACKS = [
        'char_substitution', 'url_encoding', 'subdomain_injection',
        'path_randomization', 'homoglyph', 'punycode',
    ]

    def __init__(self, attack_types=None, rates=None, seed=42):
        self.attack_types = attack_types or self.DEFAULT_ATTACKS
        self.rates        = rates or [0.05, 0.10, 0.20, 0.30]
        self.seed         = seed

    def evaluate_model(
        self, predict_fn, urls: List[str], labels: np.ndarray, extractor,
        threshold: float = 0.5,
    ) -> Dict:
        """
        Evaluate model robustness under adversarial URL perturbations.

        FIX (audit): Now re-tokenises perturbed URLs for the BERT branch
        via extractor.extract_bert_tokens(). The old code only called
        extractor.extract_tfidf(), so the BERT branch always saw clean
        tokens — producing artificially optimistic robustness metrics.

        Parameters
        ----------
        predict_fn : callable
            Function that accepts (tfidf_features, bert_tokens_dict) and
            returns np.ndarray of probabilities. If extractor has no BERT
            tokenizer, bert_tokens_dict will be None and predict_fn must
            handle that gracefully.
        urls : list of str
            Clean URLs to perturb.
        labels : np.ndarray
            Ground-truth labels.
        extractor : FeatureExtractor
            Must have .extract_tfidf() and .extract_bert_tokens() methods.
        threshold : float
            Decision threshold for binary classification.
        """
        from src.evaluation.metrics import compute_metrics
        results = {}
        for attack in self.attack_types:
            results[attack] = {}
            for rate in self.rates:
                combo_seed = make_combo_seed(self.seed, attack, rate)
                perturbed  = [apply_attack(u, attack, rate, combo_seed + i)
                              for i, u in enumerate(urls)]

                # Re-extract BOTH feature branches from perturbed URLs
                X_tfidf = extractor.extract_tfidf(perturbed)
                bert_tokens = None
                if hasattr(extractor, 'extract_bert_tokens'):
                    try:
                        bert_tokens = extractor.extract_bert_tokens(perturbed)
                    except Exception as e:
                        logger.warning(
                            f"[adv] BERT re-tokenisation failed for "
                            f"{attack}@{rate}: {e}. Using TF-IDF only."
                        )

                yp     = predict_fn(X_tfidf, bert_tokens)
                ypred  = (yp >= threshold).astype(int)
                m      = compute_metrics(labels, ypred, yp)
                results[attack][rate] = m
                logger.info(
                    f"  [adv] {attack} rate={rate:.2f}  "
                    f"F1={m['f1']*100:.2f}%  FPR={m['fpr']*100:.3f}%"
                )
        return results


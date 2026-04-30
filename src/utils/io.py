"""io.py — JSON serialisation utilities."""
import json
from pathlib import Path
from typing import Dict
import numpy as np
import pandas as pd


def make_json_serializable(obj):
    if isinstance(obj, dict):   return {str(k): make_json_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):   return [make_json_serializable(v) for v in obj]
    if isinstance(obj, np.integer):  return int(obj)
    if isinstance(obj, np.floating): return float(obj)
    if isinstance(obj, np.bool_):    return bool(obj)
    if isinstance(obj, np.ndarray):  return obj.tolist()
    if isinstance(obj, pd.DataFrame): return obj.to_dict(orient="records")
    return obj


def save_json(data: Dict, path: str) -> None:
    import logging
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(make_json_serializable(data), f, indent=2)
    logging.getLogger("EdgePhish-5G.IO").info(f"[Output] Saved -> {path}")

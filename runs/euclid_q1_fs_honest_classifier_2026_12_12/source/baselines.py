from __future__ import annotations

import numpy as np
from sklearn.metrics import precision_score, recall_score


def normalize_probabilities(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 3:
        raise ValueError("probabilities must be Nx3")
    valid = np.isfinite(raw).all(axis=1) & (raw >= 0).all(axis=1)
    total = raw.sum(axis=1)
    valid &= np.isfinite(total) & (total > 0)
    probabilities = np.zeros_like(raw)
    probabilities[valid] = raw[valid] / total[valid, None]
    return probabilities, valid


def bit_metrics(bits: np.ndarray, labels: np.ndarray) -> dict[str, object]:
    bits = np.asarray(bits, dtype=float)
    labels = np.asarray(labels, dtype=np.int64)
    if bits.shape != (len(labels),):
        raise ValueError("aligned PHZ bits and labels required")
    valid = np.isfinite(bits) & (bits >= 0)
    bits = np.where(valid, bits, -1).astype(np.int64)
    result: dict[str, object] = {"n_with_valid_bits": int(valid.sum()), "per_class": []}
    accepted_any = np.zeros(len(labels), dtype=bool)
    for target, name in enumerate(("STAR", "GALAXY", "QSO")):
        accepted = valid & ((bits & (1 << target)) != 0)
        accepted_any |= accepted
        result["per_class"].append(
            {
                "class": name,
                "accepted": int(accepted.sum()),
                "precision": float(precision_score(labels == target, accepted, zero_division=0)),
                "recall": float(recall_score(labels == target, accepted, zero_division=0)),
            }
        )
    result["accepted_any"] = int(accepted_any.sum())
    result["accepted_any_fraction"] = float(accepted_any.mean())
    result["multi_class"] = int((valid & ((bits & (bits - 1)) != 0)).sum())
    result["no_class"] = int((valid & (bits == 0)).sum())
    return result

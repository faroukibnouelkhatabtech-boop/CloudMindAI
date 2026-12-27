"""Évaluation point par point, événementielle, et PA séparé."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score


def threshold_from_calibration(scores: np.ndarray, quantile: float) -> float:
    if not 0 < quantile < 1 or len(scores) == 0 or not np.isfinite(scores).all():
        raise ValueError("Scores de calibration ou quantile invalides")
    return float(np.quantile(scores, quantile))


def segments(binary: np.ndarray) -> list[tuple[int, int]]:
    bits = np.asarray(binary, dtype=np.int8).reshape(-1)
    starts = np.flatnonzero(np.diff(np.r_[0, bits]) == 1)
    ends = np.flatnonzero(np.diff(np.r_[bits, 0]) == -1) + 1
    return list(zip(starts.tolist(), ends.tolist()))


def point_adjust(labels: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    adjusted = np.asarray(predictions, dtype=np.int8).copy()
    for start, end in segments(labels):
        if adjusted[start:end].any():
            adjusted[start:end] = 1
    return adjusted


def evaluate(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    labels = np.asarray(labels, dtype=np.int8).reshape(-1)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if not np.isfinite(scores).all() or not np.isfinite(threshold):
        raise ValueError("Score non fini")
    if len(labels) != len(scores) or not len(labels):
        raise ValueError("Prédictions et étiquettes incompatibles")
    pred = (scores > threshold).astype(np.int8)
    adjusted = point_adjust(labels, pred)
    true_segments = segments(labels)
    hits, delays = 0, []
    for start, end in true_segments:
        detections = np.flatnonzero(pred[start:end])
        if len(detections):
            hits += 1
            delays.append(int(detections[0]))
    fp = int(((labels == 0) & (pred == 1)).sum())
    tn = int(((labels == 0) & (pred == 0)).sum())
    positives = int(labels.sum())
    return {
        "precision": float(precision_score(labels, pred, zero_division=0)),
        "recall": float(recall_score(labels, pred, zero_division=0)),
        "f1": float(f1_score(labels, pred, zero_division=0)),
        "average_precision": float(average_precision_score(labels, scores)) if positives else float("nan"),
        "roc_auc": float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else float("nan"),
        "f1_point_adjusted": float(f1_score(labels, adjusted, zero_division=0)),
        "event_recall": float(hits / len(true_segments)) if true_segments else float("nan"),
        "mean_detection_delay_steps": float(np.mean(delays)) if delays else float("nan"),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else float("nan"),
        "false_positives": fp,
        "true_positives": int(((labels == 1) & (pred == 1)).sum()),
        "test_anomaly_points": positives,
        "predicted_anomaly_points": int(pred.sum()),
        "test_events": len(true_segments),
        "detected_events": hits,
        "test_points": len(labels),
    }

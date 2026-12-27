"""Modèles partageant l'interface fit / score; score élevé = anomalie."""
from __future__ import annotations
import random
import numpy as np
from sklearn.ensemble import IsolationForest

MODEL_NAMES = ("isolation_forest", "dense_ae", "lstm_ae")


class IFDetector:
    def __init__(self, seed: int, trees: int, threads: int):
        self.model = IsolationForest(n_estimators=trees, max_samples="auto", contamination="auto", random_state=seed, n_jobs=threads)

    def fit(self, x: np.ndarray):
        self.model.fit(x.reshape(len(x), -1))
        return []

    def score(self, x: np.ndarray, batch_size: int = 512):
        chunks = []
        for pos in range(0, len(x), batch_size * 4):
            batch = np.ascontiguousarray(x[pos:pos + batch_size * 4], dtype=np.float32)
            chunks.append(-self.model.score_samples(batch.reshape(len(batch), -1)))
        return np.concatenate(chunks), None


def make_detector(name: str, width: int, n_features: int, *, seed: int = 42, trees: int = 100, threads: int = 4, epochs: int = 8, batch_size: int = 256):
    if name == "isolation_forest":
        return IFDetector(seed, trees, threads)
    if name not in MODEL_NAMES:
        raise ValueError(f"Modèle inconnu : {name}")
    # Import différé pour autoriser les tests des données sans PyTorch.
    from .neural import NeuralDetector
    return NeuralDetector(name, width, n_features, seed, epochs, batch_size, threads)

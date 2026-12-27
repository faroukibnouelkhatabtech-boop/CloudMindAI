"""Collecteur hôte, autoencodeur local et historique temps réel."""
from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Callable

import numpy as np
import psutil

METRICS = ("cpu", "ram", "disk", "network")
METRIC_LABELS = {"cpu": "CPU", "ram": "Mémoire", "disk": "Disque I/O", "network": "Réseau I/O"}
UNITS = {"cpu": "%", "ram": "%", "disk": "MB/s", "network": "MB/s"}
LOG = logging.getLogger("cloudmind.live")


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class HostCollector:
    """I/O = delta des compteurs cumulés par seconde, en mégaoctets décimaux."""
    def __init__(self):
        self.last_time = time.monotonic()
        self.last_disk = self.disk_bytes()
        self.last_net = self.network_bytes()
        psutil.cpu_percent(interval=None)  # Amorçage.

    @staticmethod
    def disk_bytes():
        c = psutil.disk_io_counters()
        return None if c is None else int(c.read_bytes + c.write_bytes)

    @staticmethod
    def network_bytes():
        c = psutil.net_io_counters()
        return None if c is None else int(c.bytes_sent + c.bytes_recv)

    def __call__(self):
        now = time.monotonic()
        elapsed = max(0.001, now - self.last_time)
        disk, net = self.disk_bytes(), self.network_bytes()
        def speed(current, prior):
            return 0.0 if current is None or prior is None else max(0.0, (current - prior) / elapsed / 1e6)
        values = [
            psutil.cpu_percent(interval=None),
            psutil.virtual_memory().percent,
            speed(disk, self.last_disk),
            speed(net, self.last_net),
        ]
        self.last_time, self.last_disk, self.last_net = now, disk, net
        return np.asarray(values, dtype=np.float32)


class LiveAutoencoder:
    """Modèle indépendant du benchmark SMD, ajusté sur les métriques nommées de l'hôte."""
    def __init__(self, width=5, epochs=25, quantile=.98, seed=42):
        self.width, self.epochs, self.quantile, self.seed = width, epochs, quantile, seed
        self.model = None
        self.mean = None
        self.scale = None
        self.threshold = None
        self.losses = []

    @staticmethod
    def _windowed(a, width):
        if len(a) < width:
            raise ValueError("Historique insuffisant")
        return np.lib.stride_tricks.sliding_window_view(a, width, axis=0).transpose(0, 2, 1)

    def fit(self, values):
        import torch
        from torch import nn
        torch.set_num_threads(1)
        torch.manual_seed(self.seed)
        values = np.asarray(values, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != 4 or not np.isfinite(values).all():
            raise ValueError("Données live invalides")
        split = int(len(values)*.7)
        if split < self.width or len(values)-split < self.width:
            raise ValueError("Calibration trop courte")
        fit, cal = values[:split], values[split:]
        self.mean = fit.mean(axis=0)
        # v1.3 : planchers empiriques choisis après audit pour limiter la sensibilité au bruit.
        self.scale = np.maximum(fit.std(axis=0), np.array([10.0, 3.0, 2.0, 1.0], dtype=np.float32))
        f = self._windowed((fit-self.mean)/self.scale, self.width)
        c = self._windowed((cal-self.mean)/self.scale, self.width)
        dims = self.width * 4
        self.model = nn.Sequential(nn.Linear(dims, 24), nn.ReLU(), nn.Linear(24, 6), nn.ReLU(),
                                   nn.Linear(6, 24), nn.ReLU(), nn.Linear(24, dims))
        self.model.train()
        opt = torch.optim.AdamW(self.model.parameters(), lr=.003)
        train = torch.from_numpy(np.array(f, copy=True, dtype=np.float32)).flatten(1)
        self.losses = []
        for _ in range(self.epochs):
            opt.zero_grad(set_to_none=True)
            loss = (self.model(train)-train).square().mean()
            loss.backward()
            opt.step()
            self.losses.append(float(loss.item()))
        self.model.eval()
        scores, _ = self._score_windows(c)
        # Le plancher évite un seuil nul avec une baseline parfaitement constante.
        self.threshold = max(.5, float(np.quantile(scores, self.quantile)))
        return self

    def _score_windows(self, x):
        import torch
        with torch.inference_mode():
            t = torch.from_numpy(np.array(x, copy=True, dtype=np.float32)).flatten(1)
            errors = (self.model(t)-t).square().reshape(len(t), self.width, 4).mean(dim=1).numpy()
        return errors.mean(axis=1), errors

    def score(self, values):
        if self.threshold is None:
            raise RuntimeError("Modèle non calibré")
        x = np.asarray(values, dtype=np.float32)
        if x.shape != (self.width, 4):
            raise ValueError("Fenêtre live incorrecte")
        scores, errors = self._score_windows(((x-self.mean)/self.scale)[None])
        parts = np.asarray(errors[0], dtype=float)
        total = parts.sum()
        contribution = (parts / total * 100) if total > 0 else np.zeros(4)
        return {
            "score": float(scores[0]), "threshold": float(self.threshold),
            "anomaly": bool(scores[0] > self.threshold),
            "contributions": dict(zip(METRICS, map(float, contribution))),
            "top_metric": METRICS[int(np.argmax(parts))],
        }


class Monitor:
    """Une boucle d'échantillonnage, une baseline et un historique de session borné."""
    def __init__(self, collector: Callable | None = None, *, interval=1.0, baseline_size=90, width=5,
                 model_factory=None, max_history=1800, allow_load=True):
        if baseline_size < max(20, width*4):
            raise ValueError("Baseline insuffisante")
        self.collector = collector
        self.interval = interval
        self.baseline_size = baseline_size
        self.width = width
        self.model_factory = model_factory or (lambda: LiveAutoencoder(width=width))
        self.allow_load = allow_load
        self.history = deque(maxlen=max_history)
        self.recent = deque(maxlen=width)
        self.baseline = []
        self.alerts = deque(maxlen=250)
        self.model = None
        self.state = "calibration"
        self.error = None
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.thread = None
        self.load_process = None
        self.last_alert = 0.0
        self.previous_anomaly = False
        self.generation = 0
        self.started_at = now_utc()

    def start(self):
        if self.thread and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.thread = threading.Thread(target=self._loop, daemon=True, name="cloudmind-sampler")
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=5)
        # Le processus de charge a une durée finie; pas d'arrêt brutal des autres processus.
        if self.load_process and self.load_process.poll() is None:
            try:
                self.load_process.wait(timeout=25)
            except subprocess.TimeoutExpired:
                self.load_process.terminate()

    def _loop(self):
        try:
            if self.collector is None:
                self.collector = HostCollector()
        except Exception as exc:
            LOG.exception("Initialisation du collecteur")
            with self.lock:
                self.error = str(exc)
                self.state = "error"
            return
        while not self.stop_event.is_set():
            start = time.monotonic()
            try:
                self.ingest(self.collector())
            except Exception as e:
                LOG.exception("Collecte/inférence live")
                with self.lock:
                    self.error = str(e)
                    self.state = "error"
            self.stop_event.wait(max(0.0, self.interval-(time.monotonic()-start)))

    def ingest(self, values):
        values = np.asarray(values, dtype=np.float32)
        if values.shape != (4,) or not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("Échantillon live invalide")
        training = None
        with self.lock:
            sample = {"timestamp": now_utc(), "values": dict(zip(METRICS, map(float, values))),
                      "score": None, "threshold": None, "anomaly": False, "contributions": {}, "top_metric": None}
            self.recent.append(values.copy())
            if self.state == "calibration":
                self.baseline.append(values.copy())
                if len(self.baseline) >= self.baseline_size:
                    self.state = "training"
                    training = (self.generation, np.array(self.baseline, dtype=np.float32))
            elif self.state == "ready" and len(self.recent) == self.width:
                sample.update(self.model.score(np.asarray(self.recent)))
                if sample["anomaly"] and (not self.previous_anomaly or time.monotonic()-self.last_alert >= 20):
                    self.alerts.appendleft({"timestamp": sample["timestamp"], "score": sample["score"],
                                         "threshold": sample["threshold"], "top_metric": sample["top_metric"],
                                         "contributions": sample["contributions"].copy()})
                    self.last_alert = time.monotonic()
                self.previous_anomaly = sample["anomaly"]
            self.history.append(sample)
        if training is not None:
            generation, data = training
            model = self.model_factory().fit(data)
            with self.lock:
                if self.generation == generation:
                    self.model = model
                    self.state = "ready"

    def load_active(self):
        return self.load_process is not None and self.load_process.poll() is None

    def recalibrate(self):
        with self.lock:
            if self.load_active():
                raise RuntimeError("Attendre la fin du test de charge.")
            self.generation += 1
            self.baseline.clear()
            self.recent.clear()
            self.history.clear()
            self.alerts.clear()
            self.model = None
            self.state = "calibration"
            self.error = None
            self.previous_anomaly = False
            self.last_alert = 0.0
            self.started_at = now_utc()

    def trigger_load(self):
        with self.lock:
            if not self.allow_load:
                raise RuntimeError("Test de charge désactivé.")
            if self.state != "ready":
                raise RuntimeError("Le modèle doit être calibré avant le test.")
            if self.load_active():
                raise RuntimeError("Un test de charge est déjà en cours.")
            workers = min(12, max(1, (os.cpu_count() or 2)*3//4))
            self.load_process = subprocess.Popen([sys.executable, "-m", "cloudmind.stress", "--seconds", "20",
                                                   "--workers", str(workers)], stdout=subprocess.DEVNULL,
                                                  stderr=subprocess.DEVNULL)
            return {"seconds": 20, "workers": workers}

    def snapshot(self, limit=180):
        with self.lock:
            return {
                "state": self.state, "error": self.error, "started_at": self.started_at,
                "baseline_count": len(self.baseline), "baseline_target": self.baseline_size,
                "sample_interval_seconds": self.interval, "window": self.width,
                "metrics": list(METRICS), "model": "Dense Autoencoder — live",
                "threshold": None if self.model is None else self.model.threshold,
                "latest": self.history[-1] if self.history else None,
                "history": list(self.history)[-limit:], "alerts": list(self.alerts),
                "load_active": self.load_active(), "load_allowed": self.allow_load,
            }

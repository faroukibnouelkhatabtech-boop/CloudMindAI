"""Acquisition SMD et préparation des données sans fuite temporelle."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
from sklearn.preprocessing import StandardScaler

SOURCE = "https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset"
PILOT = ("machine-1-1", "machine-2-1", "machine-3-2")
MACHINES = tuple(f"machine-{g}-{i}" for g, count in [(1, 8), (2, 9), (3, 11)] for i in range(1, count + 1))
PARTS = ("train", "test", "test_label")
N_FEATURES = 38


def machine_names(mode: str, selection: str | None = None) -> list[str]:
    if selection:
        names = list(dict.fromkeys(x.strip() for x in selection.split(",") if x.strip()))
        if not names or any(x not in MACHINES for x in names):
            raise ValueError("Machine SMD inconnue. Exemple : machine-1-1,machine-2-1")
        return names
    return list(PILOT if mode == "pilot" else MACHINES)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _fetch(folder: Path, part: str, machine: str) -> Path:
    if part not in PARTS or machine not in MACHINES:
        raise ValueError("Chemin de données invalide")
    target = folder / part / f"{machine}.txt"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size > 0:
        return target
    tmp = target.with_suffix(".partial")
    url = f"{SOURCE}/{part}/{machine}.txt"
    for attempt in range(3):
        try:
            req = Request(url, headers={"User-Agent": "CloudMindAI-academic-benchmark/1.0"})
            with urlopen(req, timeout=60) as response, tmp.open("wb") as f:
                while block := response.read(1024 * 1024):
                    f.write(block)
            if tmp.stat().st_size == 0:
                raise OSError("Fichier vide")
            os.replace(tmp, target)
            return target
        except (OSError, TimeoutError, ValueError) as error:
            tmp.unlink(missing_ok=True)
            if attempt == 2:
                raise RuntimeError(f"Téléchargement impossible : {url} ({error})") from error
            time.sleep(2 ** attempt)
    raise RuntimeError("Téléchargement interrompu")


def download_data(folder: Path, names: list[str], workers: int = 4) -> None:
    """Télécharge uniquement les fichiers nécessaires, avec reprise et empreintes."""
    folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = [executor.submit(_fetch, folder, part, name) for name in names for part in PARTS]
        for future in as_completed(futures):
            p = future.result()
            print(f"  Données OK : {p.parent.name}/{p.name}", flush=True)


def read_arrays(folder: Path, machine: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Le benchmark officiel sépare train/test et labels de test."""
    paths = [folder / part / f"{machine}.txt" for part in PARTS]
    try:
        train, test, labels = (np.loadtxt(p, delimiter=",", dtype=np.float32, ndmin=2) for p in paths)
    except (OSError, ValueError) as e:
        raise ValueError(f"Données SMD illisibles pour {machine}. Vérifier {paths}. {e}") from e
    labels = labels.reshape(-1)
    if train.shape[1] != N_FEATURES or test.shape[1] != N_FEATURES:
        raise ValueError(f"{machine} : 38 dimensions attendues, obtenu {train.shape}, {test.shape}")
    if len(labels) != len(test) or not np.isin(labels, [0, 1]).all():
        raise ValueError(f"{machine} : étiquettes incompatibles ou non binaires")
    if not np.isfinite(train).all() or not np.isfinite(test).all():
        raise ValueError(f"{machine} : valeurs NaN/inf")
    return train, test, labels.astype(np.int8)


def split_and_scale(train: np.ndarray, test: np.ndarray, fraction: float = 0.8):
    if not 0.5 <= fraction < 1:
        raise ValueError("La fraction train doit être dans [0.5, 1[")
    split = int(len(train) * fraction)
    fit, calibration = train[:split], train[split:]
    scaler = StandardScaler().fit(fit)  # Ni calibration ni test dans fit().
    return (
        scaler.transform(fit).astype(np.float32),
        scaler.transform(calibration).astype(np.float32),
        scaler.transform(test).astype(np.float32),
        scaler,
        split,
    )


def windows(data: np.ndarray, width: int) -> np.ndarray:
    """Vue [N-width+1, width, features]. Chaque score correspond à la fin de fenêtre."""
    if data.ndim != 2 or width < 1 or len(data) < width:
        raise ValueError(f"Fenêtres impossibles : shape={data.shape}, width={width}")
    return np.lib.stride_tricks.sliding_window_view(data, width, axis=0).transpose(0, 2, 1)


def training_subset(x: np.ndarray, stride: int, limit: int) -> np.ndarray:
    if stride < 1 or limit < 1:
        raise ValueError("stride et limit positifs requis")
    indices = np.arange(0, len(x), stride, dtype=int)
    if len(indices) > limit:
        indices = indices[np.linspace(0, len(indices) - 1, limit, dtype=int)]
    return np.ascontiguousarray(x[indices], dtype=np.float32)


def data_manifest(folder: Path, names: list[str]) -> dict:
    records = []
    for name in names:
        for part in PARTS:
            path = folder / part / f"{name}.txt"
            records.append({"machine": name, "split": part, "file": str(path.relative_to(folder)), "bytes": path.stat().st_size, "sha256": _sha256(path), "source": f"{SOURCE}/{part}/{name}.txt"})
    return {"source_repository": "https://github.com/NetManAIOps/OmniAnomaly", "files": records}

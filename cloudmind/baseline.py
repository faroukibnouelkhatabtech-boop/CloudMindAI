"""Baseline SMD déterministe : énergie moyenne des valeurs standardisées."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from contextlib import nullcontext
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .data import MACHINES, PARTS, split_and_scale
from .metrics import evaluate, threshold_from_calibration

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "public_results" / "full"
MODEL = "zero_reconstruction"


def window_scores(x: np.ndarray, width: int) -> np.ndarray:
    """Moyenne de z² sur les dimensions et le temps, chaque score en fin de fenêtre."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or width < 1 or len(x) < width or not np.isfinite(x).all():
        raise ValueError("Fenêtres invalides")
    return np.convolve(np.mean(x ** 2, axis=1), np.ones(width) / width, mode="valid")


def run(data: Path, reference: Path, output: Path) -> pd.DataFrame:
    cfg = json.loads((reference / "config.json").read_text(encoding="utf-8"))
    manifest = json.loads((reference / "data_manifest.json").read_text(encoding="utf-8"))
    entries = {(r["machine"], r["split"]): r for r in manifest["files"]}
    expected = {(m, p) for m in MACHINES for p in PARTS}
    if set(cfg["machines"]) != set(MACHINES) or set(entries) != expected or len(manifest["files"]) != 84:
        raise ValueError("Le protocole complet et les 84 empreintes SMD sont requis.")
    width, fraction, quantile = cfg["window"], cfg["train_fraction"], cfg["quantile"]
    if (width, fraction, quantile) != (30, 0.8, 0.99):
        raise ValueError("Protocole incompatible avec le benchmark v1.2.")
    original = pd.read_csv(reference / "results.csv")
    rows = []
    with (ZipFile(data) if data.is_file() else nullcontext(None)) as archive:
        names = archive.namelist() if archive else []
        for machine in cfg["machines"]:
            arrays = []
            for part in PARTS:
                suffix = f"{part}/{machine}.txt"
                if archive:
                    matches = [n for n in names if n == suffix or n.endswith("/" + suffix)]
                    if len(matches) != 1:
                        raise ValueError(f"Fichier SMD absent ou ambigu : {suffix}")
                    raw = archive.read(matches[0])
                else:
                    raw = (data / suffix).read_bytes()
                record = entries[machine, part]
                if hashlib.sha256(raw).hexdigest() != record["sha256"] or len(raw) != record["bytes"]:
                    raise ValueError(f"Empreinte SMD différente : {suffix}")
                arrays.append(np.loadtxt(io.BytesIO(raw), delimiter=",", dtype=np.float32, ndmin=2))
            train, test, labels = arrays
            labels = labels.reshape(-1)
            if train.shape[1] != 38 or test.shape[1] != 38 or len(labels) != len(test) or not np.isin(labels, [0, 1]).all():
                raise ValueError(f"Dimensions ou labels invalides : {machine}")
            fit, cal, test_z, _, split = split_and_scale(train, test, fraction)
            cal_scores = window_scores(cal, width)
            test_scores = window_scores(test_z, width)
            y = labels[width - 1:].astype(np.int8)
            threshold = threshold_from_calibration(cal_scores, quantile)
            metrics = evaluate(y, test_scores, threshold)
            previous = original[original.machine == machine]
            if len(previous) != 3 or not previous.test_points.eq(len(y)).all() or not previous.test_anomaly_points.eq(int(y.sum())).all():
                raise ValueError(f"Alignement incompatible avec les évaluations initiales : {machine}")
            rows.append({
                "machine": machine, "model": MODEL, "threshold": threshold,
                "calibration_alert_rate": float(np.mean(cal_scores > threshold)),
                "fit_points": split, "calibration_points": len(cal),
                "ignored_test_prefix_points": width - 1, **metrics,
            })
            print(f"{machine}: OK", flush=True)
    frame = pd.DataFrame(rows)
    fields = ["precision", "recall", "f1", "average_precision", "roc_auc",
              "f1_point_adjusted", "event_recall", "mean_detection_delay_steps", "false_positive_rate"]
    summary = frame.groupby("model")[fields].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.insert(0, "n_machines", len(frame))
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "results.csv", index=False)
    summary.to_csv(output / "summary.csv")
    protocol = {
        "method": MODEL, "score": "mean(z**2) over causal window and features",
        "train_fraction": fraction, "window": width, "quantile": quantile,
        "scaler": "StandardScaler fitted on training prefix only",
        "learned_detector": False, "manifest_files_verified": len(entries),
        "data_manifest_sha256_normalized_lf": hashlib.sha256((reference / "data_manifest.json").read_text(encoding="utf-8").encode("utf-8")).hexdigest(),
        "test_labels_used_for": "evaluation only",
        "machines": cfg["machines"],
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Dossier ServerMachineDataset ou ZIP contenant les données SMD")
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output", type=Path, default=REFERENCE / "baseline")
    args = parser.parse_args()
    print(run(args.data, args.reference, args.output).to_string())

"""Entraînement reproductible et comparaison sur splits officiels SMD."""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from .data import data_manifest, download_data, machine_names, read_arrays, split_and_scale, windows, training_subset
from .metrics import evaluate, threshold_from_calibration
from .models import MODEL_NAMES, make_detector

ROOT = Path(__file__).resolve().parents[1]


def atomic_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def cleaned(d):
    return {k: (None if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v) for k, v in d.items()}


def summaries(rows: list[dict], output: Path):
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "results.csv", index=False)
    columns = ["precision", "recall", "f1", "average_precision", "roc_auc", "f1_point_adjusted", "event_recall", "mean_detection_delay_steps", "false_positive_rate", "train_seconds", "inference_ms_per_window"]
    for column in columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    grouped = frame.groupby("model", sort=False)
    summary = grouped[columns].agg(["mean", "std"])
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.insert(0, "n_machines", grouped["machine"].nunique())
    summary.to_csv(output / "summary.csv")
    return summary


def save_model(detector, name, path: Path, config: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    if name == "isolation_forest":
        joblib.dump(detector.model, path.with_suffix(".joblib"), compress=3)
    else:
        import torch
        torch.save({"model": name, "window": config["window"], "n_features": config["n_features"], "state_dict": detector.model.state_dict()}, path.with_suffix(".pt"))


def make_plots(rows: list[dict], output: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.DataFrame(rows)
    plots = output / "figures"
    plots.mkdir(exist_ok=True)
    titles = {"isolation_forest": "Isolation Forest", "dense_ae": "Dense AE", "lstm_ae": "LSTM AE"}
    models = [m for m in MODEL_NAMES if m in set(df["model"])]
    groups = df.groupby("model")
    palette = ["#3b82f6", "#0d9488", "#8b5cf6"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True)
    for ax, metric, title in zip(axes, ["f1", "average_precision", "f1_point_adjusted"], ["F1 brut", "Average precision", "F1 ajusté (secondaire)"]):
        means = [pd.to_numeric(groups.get_group(m)[metric], errors="coerce").mean() for m in models]
        stds = [pd.to_numeric(groups.get_group(m)[metric], errors="coerce").std(ddof=1) for m in models]
        bars = ax.bar([titles[m] for m in models], means, color=[palette[MODEL_NAMES.index(m)] for m in models], yerr=np.nan_to_num(stds, nan=0), capsize=4)
        ax.set_title(title)
        ax.set_ylim(0, 1.03)
        ax.tick_params(axis="x", labelrotation=24)
        ax.grid(axis="y", alpha=.18)
        for bar, value in zip(bars, means):
            if np.isfinite(value):
                ax.annotate(f"{value:.3f}", (bar.get_x()+bar.get_width()/2, value), xytext=(9, 5), textcoords="offset points", ha="left", fontsize=9, bbox={"facecolor":"white","alpha":.8,"edgecolor":"none","pad":.4})
    fig.suptitle("CloudMind AI — comparaison (moyenne ± écart type entre machines)")
    fig.savefig(plots / "model_comparison.png", dpi=170)
    plt.close(fig)

    # Même machine et axe temporel pour les trois modèles.
    machine = rows[0]["machine"]
    fig, axes = plt.subplots(len(models), 1, figsize=(12, 2.8 * len(models)), sharex=True, squeeze=False, constrained_layout=True)
    for ax, name in zip(axes[:, 0], models):
        path = output / "scores" / machine / f"{name}.npz"
        if not path.exists():
            ax.set_visible(False)
            continue
        with np.load(path, allow_pickle=False) as data:
            idx, scores, labels = data["index"], data["score"], data["label"]
            threshold = float(data["threshold"])
            divisor = threshold if threshold > 0 else 1.0
            ax.plot(idx, scores / divisor, lw=.7, color=palette[MODEL_NAMES.index(name)], label="Score / seuil" if threshold > 0 else "Score")
            ax.axhline(threshold / divisor, ls="--", color="#ea580c", label="Seuil calibré")
            ax.set_yscale("symlog", linthresh=1.0)
            ax.set_ylim(bottom=0)
            from .metrics import segments
            for start, end in segments(labels):
                ax.axvspan(idx[start], idx[end - 1] + 1, color="#ef4444", alpha=.14)
            ax.set_title(titles[name])
            ax.legend(loc="upper right", fontsize=8)
            ax.set_ylabel("Score relatif\n(échelle symlog)")
    axes[-1, 0].set_xlabel("Index temporel du test (fin de fenêtre)")
    fig.suptitle(f"{machine} — scores, seuils et anomalies annotées (rouge)")
    fig.savefig(plots / "scores_example.png", dpi=170)
    plt.close(fig)


def run(args):
    names = machine_names(args.mode, args.machines)
    output = Path(args.output) if args.output else ROOT / "results" / args.mode
    data_dir = Path(args.data_dir)
    output.mkdir(parents=True, exist_ok=True)
    config = {
        "mode": args.mode, "machines": names, "models": args.models,
        "window": args.window, "train_fraction": 0.8, "quantile": args.quantile,
        "epochs": args.epochs, "batch_size": args.batch_size, "train_stride": args.stride,
        "max_train_windows": args.max_train_windows, "seed": args.seed, "trees": args.trees,
        "threads": args.threads, "n_features": 38, "scoring": "window_mean_reconstruction_error_or_negative_if_score",
        "protocol_version": "1.0.0",
    }
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise SystemExit(f"Configuration différente dans {output}. Utiliser --output pour un nouveau run.")
    if not args.skip_download:
        print(f"Acquisition SMD — {len(names)} machine(s).", flush=True)
        download_data(data_dir, names)
    manifest = data_manifest(data_dir, names)
    manifest_path = output / "data_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise SystemExit("Les données ont changé : utiliser un nouveau dossier --output.")
    atomic_json(config_path, config)
    atomic_json(manifest_path, manifest)
    env = {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__, "joblib": joblib.__version__}
    if any(m != "isolation_forest" for m in args.models):
        import torch
        env["torch"] = torch.__version__
    atomic_json(output / "environment.json", env)
    results = []
    for ix, machine in enumerate(names, 1):
        print(f"\n[{ix}/{len(names)}] {machine}", flush=True)
        train, test, labels = read_arrays(data_dir, machine)
        fit, cal, scaled_test, scaler, split = split_and_scale(train, test, config["train_fraction"])
        fit_windows = training_subset(windows(fit, args.window), args.stride, args.max_train_windows)
        cal_windows = windows(cal, args.window)
        test_windows = windows(scaled_test, args.window)
        aligned_labels = labels[args.window - 1:]
        index = np.arange(args.window - 1, len(test))
        machine_dir = output / "models" / machine
        machine_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, machine_dir / "scaler.joblib", compress=3)
        for model in args.models:
            record_path = output / "records" / machine / f"{model}.json"
            scores_path = output / "scores" / machine / f"{model}.npz"
            model_file = machine_dir / (model + (".joblib" if model == "isolation_forest" else ".pt"))
            if record_path.exists() and scores_path.exists() and model_file.exists():
                row = json.loads(record_path.read_text(encoding="utf-8"))["metrics"]
                results.append(row)
                print(f"  {model}: déjà terminé, reprise.", flush=True)
                continue
            print(f"  {model}: entraînement sur {len(fit_windows)} fenêtres.", flush=True)
            model_start = time.perf_counter()
            detector = make_detector(model, args.window, train.shape[1], seed=args.seed, trees=args.trees, threads=args.threads, epochs=args.epochs, batch_size=args.batch_size)
            losses = detector.fit(fit_windows)
            train_seconds = time.perf_counter() - model_start
            cal_scores, _ = detector.score(cal_windows)
            threshold = threshold_from_calibration(cal_scores, args.quantile)
            # À partir d'ici uniquement, évaluation contre les vérités terrain.
            start = time.perf_counter()
            test_scores, contributions = detector.score(test_windows)
            infer_seconds = time.perf_counter() - start
            scores_path.parent.mkdir(parents=True, exist_ok=True)
            score_data = {"index": index, "label": aligned_labels, "score": test_scores, "prediction": (test_scores > threshold).astype(np.int8), "threshold": np.array(threshold)}
            if contributions is not None:
                top = np.argsort(-contributions, axis=1)[:, :3]
                score_data["top_feature_indices"] = top.astype(np.int16)
                score_data["top_contributions"] = np.take_along_axis(contributions, top, axis=1).astype(np.float32)
            np.savez_compressed(scores_path, **score_data)
            metrics = cleaned({"machine": machine, "model": model, "threshold": threshold,
                "calibration_alert_rate": float((cal_scores > threshold).mean()),
                "fit_points": len(fit), "calibration_points": len(cal), "train_windows": len(fit_windows),
                "ignored_test_prefix_points": args.window - 1,
                "train_seconds": train_seconds, "inference_seconds": infer_seconds,
                "inference_ms_per_window": infer_seconds * 1000 / len(test_windows), **evaluate(aligned_labels, test_scores, threshold),
            })
            save_model(detector, model, machine_dir / model, config)
            atomic_json(record_path, {"metrics": metrics, "train_loss_by_epoch": losses})
            results.append(metrics)
            summaries(results, output)
            print(f"  {model}: F1={metrics['f1']:.4f} | AP={metrics['average_precision'] if metrics['average_precision'] is not None else 'NA'} | F1-PA={metrics['f1_point_adjusted']:.4f} | train={train_seconds:.1f}s", flush=True)
    summary = summaries(results, output)
    make_plots(results, output)
    print("\n=== RÉSULTATS CLOUDMIND AI ===", flush=True)
    display = summary[["n_machines", "f1_mean", "average_precision_mean", "f1_point_adjusted_mean", "train_seconds_mean"]]
    print(display.round(4).to_string(), flush=True)
    print(f"\nRésultats, graphiques et modèles : {output.resolve()}", flush=True)
    print("FIN DU BENCHMARK — résultats à conserver sans sélectionner le seuil à partir du test.", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    parser.add_argument("--machines", help="Liste séparée par virgules, option de diagnostic.")
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "ServerMachineDataset"))
    parser.add_argument("--output", help="Dossier indépendant de résultats")
    parser.add_argument("--models", nargs="+", choices=list(MODEL_NAMES), default=list(MODEL_NAMES))
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--quantile", type=float, default=0.99)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--max-train-windows", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args(argv)
    if any(getattr(args, key) < 1 for key in ("window", "epochs", "batch_size", "stride", "max_train_windows", "threads", "trees")) or not 0 < args.quantile < 1:
        parser.error("Paramètres numériques invalides")
    if len(set(args.models)) != len(args.models):
        parser.error("Modèles dupliqués")
    run(args)


if __name__ == "__main__":
    main()

"""Crée un petit ZIP à transmettre pour l'analyse et le rapport."""
from __future__ import annotations
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]


def export(mode: str) -> Path:
    source = ROOT / "results" / mode
    required = ["results.csv", "summary.csv", "config.json", "environment.json", "data_manifest.json"]
    for name in required:
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)
    destination = ROOT / f"L1_resultats_{mode}.zip"
    with ZipFile(destination, "w", ZIP_DEFLATED, compresslevel=6) as z:
        for name in required:
            z.write(source / name, name)
        for sub in ["figures", "records"]:
            for path in sorted((source / sub).rglob("*")):
                if path.is_file():
                    z.write(path, str(path.relative_to(source)))
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["pilot", "full"], default="full")
    args = parser.parse_args()
    print("Archive de resultats :", export(args.mode))

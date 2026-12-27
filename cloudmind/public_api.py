"""API de benchmark en lecture seule, sans accès aux métriques privées ni aux actions live."""
from __future__ import annotations

import csv
from pathlib import Path
from fastapi import FastAPI

ROOT = Path(__file__).resolve().parents[1] / "public_results" / "full"
app = FastAPI(title="CloudMind AI — Public Benchmark API", version="1.0.0",
              description="Résultats expérimentaux SMD enregistrés, sans accès à un poste local.")


def csv_rows(name):
    with (ROOT/name).open(encoding="utf-8",newline="") as f:
        rows=[]
        for row in csv.DictReader(f):
            converted={}
            for k,v in row.items():
                if v == "":
                    converted[k]=None
                elif k in {"machine","model"}:
                    converted[k]=v
                else:
                    converted[k]=float(v)
            rows.append(converted)
    return rows


@app.get("/health")
def health():
    return {"status":"ok","service":"cloudmind-benchmark","mode":"recorded_smd"}


@app.get("/v1/benchmark/summary")
def summary():
    return {"data":csv_rows("summary.csv")}


@app.get("/v1/benchmark/results")
def results():
    return {"data":csv_rows("results.csv")}


@app.get("/v1/benchmark/baseline/summary")
def baseline_summary():
    return {"data": csv_rows("baseline/summary.csv")}


@app.get("/v1/benchmark/baseline/results")
def baseline_results():
    return {"data": csv_rows("baseline/results.csv")}

"""API locale de monitoring. À lancer sur 127.0.0.1, jamais exposer publiquement le test CPU."""
from contextlib import asynccontextmanager
import os

from fastapi import FastAPI, HTTPException, Query, Header
from .live import Monitor


def create_app(monitor=None):
    monitor = monitor or Monitor(allow_load=os.getenv("CLOUDMIND_ALLOW_LOAD", "1") == "1")

    @asynccontextmanager
    async def lifespan(app):
        monitor.start()
        yield
        monitor.stop()

    app = FastAPI(title="CloudMind AI — Monitoring API", version="1.0.0", lifespan=lifespan,
                  description="Collecte de métriques, score et attribution d'anomalies du poste surveillé.")

    @app.get("/health")
    def health():
        return {"status": "ok", "service": "cloudmind-live", "version": "1.0.0"}

    @app.get("/v1/snapshot")
    def snapshot(limit: int = Query(180, ge=1, le=1800)):
        return monitor.snapshot(limit)

    @app.get("/v1/alerts")
    def alerts():
        return {"alerts": monitor.snapshot(1)["alerts"]}

    @app.post("/v1/recalibrate")
    def recalibrate(x_cloudmind_action: str | None = Header(default=None)):
        if x_cloudmind_action != "local":
            raise HTTPException(403, "Action locale uniquement")
        try:
            monitor.recalibrate()
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"status": "calibration"}

    @app.post("/v1/demo/load")
    def load(x_cloudmind_action: str | None = Header(default=None)):
        if x_cloudmind_action != "local":
            raise HTTPException(403, "Action locale uniquement")
        try:
            return monitor.trigger_load()
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    return app


app = create_app()

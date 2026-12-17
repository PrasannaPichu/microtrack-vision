"""FastAPI application factory for MicroTrack Vision."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from microtrack import __version__
from microtrack.api.live_routes import live_router
from microtrack.api.routes import router
from microtrack.api.worker import BoundedRunWorker
from microtrack.config import PipelineConfig
from microtrack.live.session_manager import LiveSessionManager
from microtrack.telemetry.live_store import LiveReplayStore
from microtrack.telemetry.storage import RunMetadataStore


def create_app(
    data_dir: Path | None = None,
    weights_dir: Path | None = None,
    frontend_dist: Path | None = None,
) -> FastAPI:
    resolved_data = data_dir or Path(os.getenv("MICROTRACK_DATA_DIR", "data"))
    resolved_weights = weights_dir or Path(os.getenv("MICROTRACK_WEIGHTS_DIR", "weights"))
    db_path = Path(os.getenv("MICROTRACK_DB_PATH", str(resolved_data / "microtrack.db")))

    store = RunMetadataStore(db_path)
    worker = BoundedRunWorker(store)
    base_cfg = PipelineConfig(data_dir=resolved_data, weights_dir=resolved_weights)
    live_store = LiveReplayStore(store, media_dir=resolved_data / "media")
    live_store.reconcile_on_startup()
    live_manager = LiveSessionManager(base_cfg, live_store)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        camera_id = os.getenv("MICROTRACK_AUTO_CAMERA_ID", "").strip()
        _app.state.default_live = {"camera_id": camera_id or None, "session_id": None, "error": None}
        if camera_id:
            camera = live_store.get_camera(camera_id)
            if not camera or camera["source_type"] not in ("rtsp", "public_hls"):
                _app.state.default_live["error"] = "Configured default camera is not an authorized stream."
            else:
                try:
                    session = live_manager.start_session(
                        camera_id, recording_enabled=os.getenv("MICROTRACK_AUTO_RECORD") == "1",
                    )
                    _app.state.default_live["session_id"] = session["session_id"]
                except ValueError as exc:
                    _app.state.default_live["error"] = str(exc)
        try:
            yield
        finally:
            live_manager.shutdown()
            worker.shutdown()

    app = FastAPI(
        title="MicroTrack Vision API",
        version=__version__,
        description="Small moving vehicle detection, custom Kalman/Hungarian tracking, and telemetry API.",
        lifespan=lifespan,
    )
    app.state.data_dir = resolved_data
    app.state.weights_dir = resolved_weights
    app.state.base_cfg = base_cfg
    app.state.store = store
    app.state.worker = worker
    app.state.live_store = live_store
    app.state.live_manager = live_manager

    origins_raw = os.getenv("MICROTRACK_CORS_ORIGINS", "http://127.0.0.1:5173,http://localhost:5173")
    origins = [o.strip() for o in origins_raw.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["*"],
    )

    app.include_router(router)
    app.include_router(live_router)

    dist_path = frontend_dist or Path("frontend/dist")
    if dist_path.exists() and (dist_path / "index.html").exists():
        app.mount("/", StaticFiles(directory=str(dist_path), html=True), name="spa")

    return app


app = create_app()

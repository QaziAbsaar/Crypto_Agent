"""FastAPI server for Crypto Agent Web UI.

Usage:
    python -m crypto_agent.web.server
    # or
    uvicorn crypto_agent.web.server:app --reload
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from crypto_agent.config import load_config
from crypto_agent.web.routes import router
from crypto_agent.web.task_manager import TaskManager
from crypto_agent.web.websocket import ConnectionManager

log = logging.getLogger(__name__)

# WebSocket manager (singleton — also imported by routes.py)
ws_manager = ConnectionManager()


def create_app(config_path: str | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Crypto Agent",
        version="0.2.0",
        description="Web UI for Multi-timeframe ML Crypto Prediction Agent",
    )

    # CORS
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Load config
    config = load_config(config_path)

    # Shared state
    app.state.config = config
    app.state.task_manager = TaskManager()
    app.state.ws_manager = ws_manager

    # API routes (must come before static catch-all)
    app.include_router(router, prefix="/api")

    # Serve frontend: API routes at /api/*, everything else → index.html
    # IMPORTANT: StaticFiles mount at "/" would intercept POST/PUT to
    # /api/ask and similar endpoints, returning 405 Method Not Allowed.
    # Instead we use a catch-all GET route that skips /api/ paths.
    templates_dir = Path(__file__).parent / "templates"
    templates_dir.mkdir(parents=True, exist_ok=True)

    async def _serve_index():
        index = templates_dir / "index.html"
        if not index.exists():
            return HTMLResponse(content="<h1>Frontend not found</h1>", status_code=500)
        content = index.read_bytes()
        return HTMLResponse(content=content, media_type="text/html")

    @app.get("/{full_path:path}")
    async def serve_frontend(full_path: str):
        """Catch-all: serve index.html for all non-API paths."""
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404)
        return await _serve_index()

    @app.get("/")
    async def serve_root():
        return await _serve_index()

    # Lifespan: cleanup stale tasks periodically
    @app.on_event("startup")
    async def startup():
        log.info("Crypto Agent Web UI starting up")

        async def _cleanup_loop():
            while True:
                await asyncio.sleep(300)  # every 5 min
                cleaned = app.state.task_manager.cleanup_stale()
                if cleaned:
                    log.info("Cleaned %d stale tasks", cleaned)

        asyncio.create_task(_cleanup_loop())

    return app


# Create the app instance
app = create_app()


def main() -> None:
    """Run the server via uvicorn."""
    import uvicorn
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )
    uvicorn.run(
        "crypto_agent.web.server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    main()

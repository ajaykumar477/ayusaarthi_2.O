
"""FastAPI entry point.

Serves the frontend locally when enabled.
The frontend can be deployed separately in production.
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from backend.app.api.routes import router
from backend.app.core.config import get_settings
from backend.app.core.db import close_pool
from backend.app.core.logging import configure_logging
from backend.app.services.audit import init_db
from backend.app.services.ingestion_registry import init_ingestion_db
from backend.app.services.drive_scheduler import DriveSyncScheduler


configure_logging()

settings = get_settings()
drive_scheduler = DriveSyncScheduler()

# Repository root:
# Enterprise-IT-Support-Agentic-RAG-Copilot/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

FRONTEND_DIR = PROJECT_ROOT / "frontend"
STATIC_DIR = FRONTEND_DIR / "static"
TEMPLATES_DIR = FRONTEND_DIR / "templates"

# Local development: serve the frontend from FastAPI.
# Production: default to a separately deployed frontend.
app_env = os.getenv("APP_ENV", "development").lower()
serve_frontend = os.getenv(
    "SERVE_FRONTEND",
    "false" if app_env == "production" else "true",
).lower() in {"true", "1", "yes"}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        init_db()
        init_ingestion_db()
        drive_scheduler.start()
        yield
    finally:
        drive_scheduler.stop()
        close_pool()


# IMPORTANT: Create the FastAPI application before mounting static files.
app = FastAPI(
    title=settings.app_name,
    version="2.0.0",
    lifespan=lifespan,
)

# Configure CORS for your separately hosted frontend.
allowed_origins = [
    item.strip()
    for item in settings.frontend_origins.split(",")
    if item.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=[
        "Content-Type",
        "Authorization",
        "X-Admin-Key",
    ],
)

# Register API routes.
app.include_router(router)

# Configure the frontend only after app has been created.
if serve_frontend:
    if not STATIC_DIR.is_dir():
        raise RuntimeError(
            f"Frontend static directory not found: {STATIC_DIR}"
        )

    if not TEMPLATES_DIR.is_dir():
        raise RuntimeError(
            f"Frontend templates directory not found: {TEMPLATES_DIR}"
        )

    app.mount(
        "/static",
        StaticFiles(directory=str(STATIC_DIR)),
        name="static",
    )

    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))


@app.get("/")
def root(request: Request):
    if serve_frontend:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
        )

    return {
        "service": settings.app_name,
        "status": "ok",
        "api_docs": "/docs",
    }


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return FileResponse(STATIC_DIR / "img" / "ayusaarthi-centered.png", media_type="image/png")

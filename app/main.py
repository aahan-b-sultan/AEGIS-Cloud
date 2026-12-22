"""FastAPI application entry point."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.api.endpoints import auth, health, radar
from app.core.config import get_settings
from app.db.bootstrap import bootstrap
from app.services.catalog import catalog_summary
from app.services.inference import get_engine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger("aegis")
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.ensure_directories()
    bootstrap()
    app.state.started_at = time.time()
    try:
        summary = catalog_summary()
        app.state.dataset_summary = summary
        logger.info(
            "Dataset ready: %s recordings, %s frames",
            summary["recordings"],
            summary["frames"],
        )
    except Exception:
        logger.exception("Dataset catalog failed")
        app.state.dataset_summary = {"recordings": 0, "frames": 0}

    try:
        engine = get_engine()
        app.state.engine_info = engine.info()
        logger.info(
            "Classifier ready: %s on %s",
            app.state.engine_info.get("model_version"),
            app.state.engine_info.get("provider"),
        )
    except Exception as exc:
        logger.exception("Classifier unavailable at startup")
        app.state.engine_info = {
            "loaded": False,
            "model_version": None,
            "provider": None,
            "metadata": {},
            "error": str(exc),
        }
    yield


app = FastAPI(
    title=settings.project_name,
    version="2.0.0",
    description=(
        "Range-Doppler digital-twin simulation and classification API for the "
        "AEGIS final-year engineering project."
    ),
    lifespan=lifespan,
)

if settings.cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "same-origin")
    response.headers.setdefault(
        "Permissions-Policy", "geolocation=(), microphone=(), camera=()"
    )
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline' 'unsafe-eval' "
        "https://cdn.plot.ly https://cdn.tailwindcss.com https://cdn.jsdelivr.net; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com "
        "https://cdn.jsdelivr.net; "
        "font-src 'self' https://fonts.gstatic.com data:; "
        "img-src 'self' data: blob:; connect-src 'self'; "
        "frame-ancestors 'self' https://huggingface.co https://*.huggingface.co "
        "https://hf.co https://*.hf.space",
    )
    if settings.is_production:
        response.headers.setdefault(
            "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
        )
    return response


app.mount(
    "/static",
    StaticFiles(directory=settings.base_dir / "static"),
    name="static",
)
templates = Jinja2Templates(directory=settings.base_dir / "templates")

app.include_router(auth.router, prefix=f"{settings.api_v1_str}/auth")
app.include_router(radar.router, prefix=f"{settings.api_v1_str}/radar")
app.include_router(health.router, prefix=settings.api_v1_str)


@app.get("/", response_class=HTMLResponse)
def welcome(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="welcome.html",
        context={"request": request},
    )


@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="login.html",
        context={
            "request": request,
            "show_demo_credentials": settings.show_demo_credentials
            and not settings.is_production,
            "demo_username": settings.admin_username,
            "demo_password": settings.resolved_admin_password
            if not settings.is_production
            else "",
        },
    )


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"request": request},
    )


@app.get("/health")
def health_alias():
    return RedirectResponse(url=f"{settings.api_v1_str}/health")

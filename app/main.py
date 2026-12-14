"""
Sabha AI - Main Application Gateway
Government-Grade Offline Meeting Intelligence Platform
"""

from pathlib import Path
from fastapi import FastAPI, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

from app.config import APP_NAME, APP_VERSION, APP_SUBTITLE
from app.database import init_db
from app.api import (
    routes_meetings,
    routes_insights,
    routes_audio,
    routes_system,
    routes_export,
    routes_search
)

# Initialize Database and seeded registries on startup
init_db()

app = FastAPI(
    title=APP_NAME,
    description=APP_SUBTITLE,
    version=APP_VERSION,
    docs_url="/docs",
    redoc_url=None
)

# CORS restricted strictly to local localhost desktop origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8765", "http://localhost:8765"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API Routers
app.include_router(routes_meetings.router)
app.include_router(routes_insights.router)
app.include_router(routes_audio.router)
app.include_router(routes_system.router)
app.include_router(routes_export.router)
app.include_router(routes_search.router)

# Mount Static UI Assets
STATIC_DIR = Path(__file__).resolve().parent / "static"
if not STATIC_DIR.exists():
    STATIC_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-Sabha-Offline-Policy"] = "LOCAL_AIR_GAPPED"
    response.headers["X-Sabha-Telemetry"] = "DISABLED"
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, private"
    response.headers["Pragma"] = "no-cache"
    return response

@app.get("/")
def serve_desktop_app():
    """Serve the primary desktop application HTML interface"""
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return {
        "status": "ONLINE_OFFLINE_READY",
        "app": APP_NAME,
        "version": APP_VERSION,
        "message": "Desktop UI building..."
    }

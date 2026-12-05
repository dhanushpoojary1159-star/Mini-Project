"""
Quantum Cancer Therapeutics Discovery - FastAPI Backend Application
Entrypoint for starting the web application & REST API server:
    python main_api.py
or
    uvicorn main_api:app --host 0.0.0.0 --port 8000
"""

import os
import tempfile
import threading
import warnings
from contextlib import asynccontextmanager

warnings.filterwarnings('ignore')
os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib_qml")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.sessions import SessionMiddleware

try:
    from authlib.integrations.starlette_client import OAuth
except ImportError:
    OAuth = None

from api.routes import router, warmup_preset_predictions
from core.database import init_db, upsert_user
from core.models import model_manager

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

SECRET_KEY = (
    os.environ.get("SECRET_KEY", "").strip()
    or "quantum-cancer-therapeutics-persistent-session-secret-v2"
)
GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID", "").strip()
GOOGLE_CLIENT_SECRET = os.environ.get("GOOGLE_CLIENT_SECRET", "").strip()

oauth = None
if OAuth is not None and GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET:
    oauth = OAuth()
    oauth.register(
        name="google",
        client_id=GOOGLE_CLIENT_ID,
        client_secret=GOOGLE_CLIENT_SECRET,
        server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
        client_kwargs={"scope": "openid email profile"},
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initializes SQLite tables, ML/QSVM models, ChEMBL datasets, and background preset cache."""
    print("[API] Initializing database, models, and ChEMBL cancer datasets...")
    init_db()
    model_manager.initialize()
    print("[API] Models and database initialized successfully.")
    threading.Thread(target=warmup_preset_predictions, daemon=True).start()
    yield


app = FastAPI(
    title="Quantum Enhanced Machine Learning for Cancer Therapeutics Discovery API",
    description=(
        "Full-stack FastAPI web platform supporting early-stage candidate screening, "
        "RDKit Morgan fingerprint extraction, physicochemical property calculation, "
        "Classical SVM, Random Forest, and QSVM quantum kernel inference, "
        "SQLite researcher analytics, and PDF/CSV report exports. "
        "Developed under Visvesvaraya Technological University (VTU) / Canara Engineering College."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

# Persistent 14-day signed cookie session middleware for Google OAuth 2.0 researcher sessions
app.add_middleware(
    SessionMiddleware,
    secret_key=SECRET_KEY,
    session_cookie="qct_session",
    max_age=60 * 60 * 24 * 14,
    same_site="lax",
    https_only=os.getenv("RENDER") is not None,
)

# Hardened CORS policy restricted to trusted local development and UI hosts
ALLOWED_ORIGINS = [
    "http://localhost:8501",
    "http://127.0.0.1:8501",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "Accept", "Origin", "User-Agent"],
)

if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _build_oauth_redirect_uri(request: Request) -> str:
    """Builds HTTPS-aware callback URI when running behind Render/reverse proxies."""
    redirect_uri = str(request.url_for("oauth2callback"))
    forwarded_proto = request.headers.get("x-forwarded-proto", "").lower()
    host = request.headers.get("host", "").lower()
    is_local = host.startswith("localhost") or host.startswith("127.0.0.1")
    if forwarded_proto == "https" and not is_local and redirect_uri.startswith("http://"):
        redirect_uri = "https://" + redirect_uri[len("http://"):]
    return redirect_uri


@app.get("/", include_in_schema=False)
def serve_spa_index():
    """Serves the lightweight Single-Page Application HTML entrypoint."""
    index_path = os.path.join(STATIC_DIR, "index.html")
    if not os.path.exists(index_path):
        raise HTTPException(status_code=404, detail="Frontend bundle static/index.html not found.")
    return FileResponse(
        index_path,
        media_type="text/html",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@app.get("/auth/login")
async def auth_login(request: Request):
    """Initiates Google OAuth 2.0 Authorization Code flow."""
    if oauth is None:
        raise HTTPException(
            status_code=503,
            detail="Google OAuth 2.0 is not configured on this server (missing GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET or Authlib).",
        )
    redirect_uri = _build_oauth_redirect_uri(request)
    return await oauth.google.authorize_redirect(request, redirect_uri)


@app.get("/oauth2callback", name="oauth2callback")
async def oauth2callback(request: Request):
    """Handles Google OAuth 2.0 callback, upserts researcher into SQLite, and stores session."""
    if oauth is None:
        raise HTTPException(status_code=503, detail="Google OAuth 2.0 is not configured.")
    token = await oauth.google.authorize_access_token(request)
    user_info = token.get("userinfo")
    if not user_info:
        user_info = await oauth.google.userinfo(token=token)

    email = (user_info or {}).get("email", "").strip()
    if not email:
        raise HTTPException(status_code=400, detail="Google account did not return a verified email address.")

    name = (user_info or {}).get("name") or email.split("@")[0]
    picture = (user_info or {}).get("picture") or ""

    init_db()
    upsert_user(email=email, name=name, picture_url=picture)
    request.session["user"] = {
        "email": email,
        "name": name,
        "picture": picture,
    }
    return RedirectResponse(url="/", status_code=302)


@app.get("/auth/logout")
def auth_logout_get(request: Request):
    """Clears the researcher session cookie and redirects to login."""
    request.session.pop("user", None)
    return RedirectResponse(url="/", status_code=302)


@app.post("/auth/logout")
def auth_logout_post(request: Request):
    """Clears the researcher session cookie via JSON API."""
    request.session.pop("user", None)
    return {"status": "success", "authenticated": False}


@app.get("/api/me")
def get_current_user(request: Request):
    """Returns current authenticated researcher profile or unauthenticated state."""
    user = request.session.get("user")
    return {
        "authenticated": bool(user),
        "user": user,
        "oauth_configured": oauth is not None,
    }


# Register REST API routes
app.include_router(router)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("main_api:app", host="0.0.0.0", port=port, reload=False)

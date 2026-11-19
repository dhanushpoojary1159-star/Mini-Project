"""
Quantum Cancer Therapeutics Discovery - FastAPI Backend Application
Entrypoint for starting the REST API server:
    python main_api.py
or
    uvicorn main_api:app --host 127.0.0.1 --port 8000 --reload
"""

import os
import tempfile
import warnings
from contextlib import asynccontextmanager

warnings.filterwarnings('ignore')
os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib_qml")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.routes import router
from core.models import model_manager


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initializes models and ChEMBL cancer datasets upon launch."""
    print("[API] Initializing models and ChEMBL cancer datasets...")
    model_manager.initialize()
    print("[API] Models initialized successfully.")
    yield


app = FastAPI(
    title="Quantum Enhanced Machine Learning for Cancer Therapeutics Discovery API",
    description=(
        "Full RESTful API supporting early-stage candidate screening, RDKit Morgan fingerprint extraction, "
        "physicochemical property calculation, Classical SVM, Random Forest, and QSVM quantum kernel inference, "
        "Table-RAG exploratory analysis, and PDF/CSV report exports. "
        "Developed under Visvesvaraya Technological University (VTU) / Canara Engineering College."
    ),
    version="1.0.0",
    lifespan=lifespan
)

# Hardened CORS policy restricted to trusted local development and UI hosts
ALLOWED_ORIGINS = [
    "http://localhost:8501",
    "http://127.0.0.1:8501",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://localhost:3000",
    "http://127.0.0.1:3000"
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "Accept", "Origin", "User-Agent"],
)

# Register routes
app.include_router(router)


if __name__ == "__main__":
    uvicorn.run("main_api:app", host="127.0.0.1", port=8000, reload=False)

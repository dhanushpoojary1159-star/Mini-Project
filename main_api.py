"""
Quantum Cancer Therapeutics Discovery - FastAPI Backend Application
Entrypoint for starting the REST API server:
    python main_api.py
or
    uvicorn main_api:app --host 0.0.0.0 --port 8000 --reload
"""

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.routes import router
from core.models import model_manager

app = FastAPI(
    title="Quantum Enhanced Machine Learning for Cancer Therapeutics Discovery API",
    description=(
        "Full RESTful API supporting early-stage candidate screening, RDKit Morgan fingerprint extraction, "
        "physicochemical property calculation, Classical SVM, Random Forest, and QSVM quantum kernel inference, "
        "Table-RAG exploratory analysis, and PDF/CSV report exports. "
        "Developed under Visvesvaraya Technological University (VTU) / Canara Engineering College."
    ),
    version="1.0.0"
)

# Enable CORS for cross-origin frontend or external integrations
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routes
app.include_router(router)


@app.on_event("startup")
def startup_event():
    """Initializes models and datasets upon API launch."""
    print("[API] Initializing models and ChEMBL cancer datasets...")
    model_manager.initialize()
    print("[API] Models initialized successfully.")


if __name__ == "__main__":
    uvicorn.run("main_api:app", host="0.0.0.0", port=8000, reload=False)

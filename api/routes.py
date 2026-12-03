"""
Quantum Cancer Therapeutics Discovery - REST API Endpoints
Provides high-performance RESTful endpoints for:
- SMILES validation, 2D structure rendering, and physicochemical calculation
- Classical SVM, Random Forest, and QSVM inferences
- Table-RAG exploratory scientific question answering
- Dataset retrieval & CSV/PDF exports
- Hardened security: batch size cap, model parameter validation, PDF filename sanitization
"""

import re
import inspect
from typing import List, Optional, Dict, Any
from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field

from core.chemistry import (
    validate_smiles,
    verify_molecule_and_smiles,
    get_molecular_properties,
    generate_morgan_fingerprint,
    generate_2d_structure_base64,
    compute_normalized_lipinski_radar_data,
    compute_fingerprint_activation_summary,
    fetch_external_compound_intel,
    SAMPLE_MOLECULES
)
from core.models import model_manager
from core.rag_engine import rag_engine
from core.pdf_generator import generate_cancer_discovery_pdf

router = APIRouter()

MAX_BATCH_SIZE = 100
VALID_MODELS = {"svm", "rf", "qsvm", "all"}


# ----------------- Request / Response Models ----------------- #

class PredictionRequest(BaseModel):
    smiles: str = Field(..., example="CC1=CC2=C(C=C1C(=C)C3=CC=C(C=C3)C(=O)O)C(C)(C)CCC2(C)C", description="Molecular SMILES string")
    model: str = Field("all", example="all", description="Model choice: 'svm', 'rf', 'qsvm', or 'all'")
    compound_name: str = Field(..., example="Bexarotene", description="Recognized molecule name")


class BatchPredictionRequest(BaseModel):
    compounds: List[PredictionRequest]


class RAGQueryRequest(BaseModel):
    query: str = Field(..., example="Show top active candidates with high confidence", description="Exploratory scientific query")


class PDFExportRequest(BaseModel):
    smiles: str
    compound_name: str
    model: str = "all"


# ----------------- Helper Functions ----------------- #

def sanitize_filename(name: str, suffix: str = "_report.pdf") -> str:
    """Sanitizes filename against path traversal, header injection, and illegal characters."""
    if not name:
        name = "screening"
    # Allow alphanumeric, underscore, hyphen
    cleaned = re.sub(r'[^a-zA-Z0-9_\-]', '_', name.strip())
    # Collapse multiple underscores
    cleaned = re.sub(r'_+', '_', cleaned).strip('_')
    if not cleaned:
        cleaned = "screening"
    return f"{cleaned[:60]}{suffix}"


# ----------------- Endpoints ----------------- #

@router.get("/")
def get_system_status():
    """Health check & project academic metadata."""
    metrics = model_manager.get_benchmark_metrics()
    if model_manager.dataset_df is None:
        model_manager.initialize()
    dataset_count = int(len(model_manager.dataset_df)) if model_manager.dataset_df is not None else 0
    return {
        "status": "online",
        "project": "Quantum Enhanced Machine Learning for Accelerated Cancer Therapeutics Discovery",
        "institution": "Canara Engineering College, Visvesvaraya Technological University (VTU)",
        "department": "Department of Information Science and Engineering",
        "investigators": ["Adithya Alva (Team Leader)", "Dhanush", "Jnanesh M", "Kaushal V"],
        "guide": "Ms. Sadhana B",
        "models_available": [
            f"Classical SVM ({metrics.get('svm', {}).get('accuracy', 0.857)*100:.1f}% 5-fold CV)",
            f"Random Forest ({metrics.get('rf', {}).get('accuracy', 0.820)*100:.1f}% 5-fold CV)",
            f"Quantum SVM (QSVM {metrics.get('qsvm', {}).get('accuracy', 0.613)*100:.1f}% 5-fold CV)"
        ],
        "dataset_compounds": dataset_count,
        "evaluation_source": "data/metrics.json (Real Stratified 5-Fold CV & Stratified Hold-Out Split)"
    }


@router.post("/predict")
@router.post("/api/predict")
def predict_compound(req: PredictionRequest):
    """
    Strictly verifies that BOTH the molecule name and the SMILES string are chemically valid
    and correspond to each other, then calculates properties and predicts cancer activity.
    Returns per-molecule metrics, radar profile data, and fingerprint activation summary.
    """
    model_choice = req.model.lower().strip()
    if model_choice not in VALID_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid model choice '{req.model}'. Must be one of: {sorted(list(VALID_MODELS))}."
        )

    # 1. Strict Molecule Name and SMILES cross-verification
    is_verified, verification_msg, mol, details = verify_molecule_and_smiles(
        req.compound_name,
        req.smiles
    )
    if not is_verified or mol is None:
        raise HTTPException(status_code=400, detail=verification_msg)

    canonical_smi = details.get("canonical_smiles", req.smiles)

    # 2. Extract properties, radar data, & fingerprints
    props = get_molecular_properties(mol)
    fp = generate_morgan_fingerprint(mol)
    fp_summary = compute_fingerprint_activation_summary(mol, fp)
    radar_data = compute_normalized_lipinski_radar_data(props)
    structure_img_b64 = generate_2d_structure_base64(mol, width=320, height=280)

    # 3. Model Inference, Applicability Domain & External Reference Lookup
    predictions = model_manager.predict_molecule(mol, model_key=model_choice)
    ad_status = model_manager.check_applicability_domain(fp, threshold=0.35)
    ext_intel = fetch_external_compound_intel(canonical_smi)

    # 4. Consensus & Storage in Table-RAG
    stored_record = rag_engine.add_inference_record(
        smiles=canonical_smi,
        compound_name=req.compound_name.strip(),
        props=props,
        predictions=predictions,
        source="REST API Inference"
    )

    is_active = (stored_record["consensus"] == "Active")
    cancer_verdict = "ACTIVE AGAINST CANCER" if is_active else "INACTIVE AGAINST CANCER"

    return {
        "status": "success",
        "compound_name": req.compound_name.strip(),
        "input_smiles": req.smiles,
        "canonical_smiles": canonical_smi,
        "verification": verification_msg,
        "overall_cancer_activity_result": cancer_verdict,
        "properties": props,
        "predictions": predictions,
        "in_domain": ad_status["in_domain"],
        "max_similarity": ad_status["max_similarity"],
        "external_intel": ext_intel,
        "radar_data": radar_data,
        "fingerprint_summary": fp_summary,
        "consensus": stored_record["consensus"],
        "structure_2d_base64": structure_img_b64,
        "record_id": stored_record["compound_id"],
        "timestamp": stored_record["timestamp"]
    }


@router.post("/api/batch-predict")
def batch_predict_compounds(req: BatchPredictionRequest):
    """
    Screens multiple molecular compounds in a single batch request.
    Hardened with a maximum batch cap (100 compounds) and per-item model validation.
    """
    if len(req.compounds) > MAX_BATCH_SIZE:
        raise HTTPException(
            status_code=400,
            detail=f"Batch size {len(req.compounds)} exceeds maximum limit of {MAX_BATCH_SIZE} compounds."
        )

    results = []
    for item in req.compounds:
        model_choice = (item.model or "all").lower().strip()
        if model_choice not in VALID_MODELS:
            results.append({
                "compound_name": item.compound_name,
                "smiles": item.smiles,
                "status": "error",
                "error": f"Invalid model '{item.model}'. Must be one of: {sorted(list(VALID_MODELS))}."
            })
            continue

        valid, canonical_smi, mol = validate_smiles(item.smiles)
        if not valid or mol is None:
            results.append({
                "compound_name": item.compound_name,
                "smiles": item.smiles,
                "status": "error",
                "error": canonical_smi
            })
            continue

        props = get_molecular_properties(mol)
        fp = generate_morgan_fingerprint(mol)
        preds = model_manager.predict_molecule(mol, model_key=model_choice)
        ad_status = model_manager.check_applicability_domain(fp, threshold=0.35)
        rec = rag_engine.add_inference_record(
            smiles=canonical_smi,
            compound_name=item.compound_name or "Candidate Molecule",
            props=props,
            predictions=preds,
            source="REST API Batch"
        )
        results.append({
            "compound_name": item.compound_name,
            "canonical_smiles": canonical_smi,
            "status": "success",
            "properties": props,
            "predictions": preds,
            "in_domain": ad_status["in_domain"],
            "max_similarity": ad_status["max_similarity"],
            "consensus": rec["consensus"]
        })

    return {"status": "success", "count": len(results), "results": results}


@router.get("/api/models")
def get_model_benchmarks():
    """Returns dynamic evaluation metrics loaded from data/metrics.json."""
    metrics = model_manager.get_benchmark_metrics()
    return {
        "status": "success",
        "target_benchmarks": metrics,
        "feature_representation": "2048-bit Morgan Fingerprints (RDKit radius=2, zero metadata leakage)",
        "quantum_feature_map": "6-qubit ZZFeatureMap (reps=2, linear entanglement) into 64-D Hilbert Space via PennyLane",
        "evaluation_methodology": "Stratified 5-Fold Cross Validation & 80/20 Stratified Hold-Out Split"
    }


@router.post("/api/rag/query")
def query_table_rag(req: RAGQueryRequest):
    """Executes a Table-RAG query against the screening repository and returns evidence-grounded summary."""
    result = rag_engine.query_rag(req.query)
    return {
        "status": "success",
        "data": result
    }


@router.get("/api/samples")
def get_sample_molecules():
    """Returns library of cancer therapeutic presets and ChEMBL benchmark controls."""
    return {
        "status": "success",
        "samples": SAMPLE_MOLECULES
    }


@router.get("/api/export/csv")
def export_screening_csv():
    """Exports screening history as a downloadable CSV."""
    df = rag_engine.get_table_df()
    csv_str = df.to_csv(index=False)
    return Response(
        content=csv_str,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=cancer_screening_results.csv"}
    )


@router.post("/api/export/pdf")
def export_screening_pdf(req: PDFExportRequest):
    """
    Generates and downloads a scientific screening report in PDF format.
    Sanitizes filename against path traversal and response header injection.
    """
    is_verified, msg, mol, details = verify_molecule_and_smiles(req.compound_name, req.smiles)
    if not is_verified or mol is None:
        raise HTTPException(status_code=400, detail=msg)

    canonical_smi = details.get("canonical_smiles", req.smiles)
    props = get_molecular_properties(mol)
    fp = generate_morgan_fingerprint(mol)
    fp_summary = compute_fingerprint_activation_summary(mol, fp)
    preds = model_manager.predict_molecule(mol, model_key="all")
    ad_status = model_manager.check_applicability_domain(fp, threshold=0.35)
    ext_intel = fetch_external_compound_intel(canonical_smi)

    # Generate RAG summary for this molecule
    rag_res = rag_engine.query_rag(f"Summary for {req.compound_name} with smiles {canonical_smi}")

    pdf_kwargs = {
        "smiles": canonical_smi,
        "compound_name": req.compound_name.strip(),
        "properties": props,
        "predictions": preds,
        "rag_summary": rag_res.get("summary"),
        "in_domain": ad_status["in_domain"],
        "max_similarity": ad_status["max_similarity"],
    }
    sig_params = inspect.signature(generate_cancer_discovery_pdf).parameters
    if "external_intel" in sig_params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
    ):
        pdf_kwargs["external_intel"] = ext_intel
    if "fp_summary" in sig_params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
    ):
        pdf_kwargs["fp_summary"] = fp_summary

    pdf_bytes = generate_cancer_discovery_pdf(**pdf_kwargs)

    safe_filename = sanitize_filename(req.compound_name, suffix="_report.pdf")

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{safe_filename}"'}
    )

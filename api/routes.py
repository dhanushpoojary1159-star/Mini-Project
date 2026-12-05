"""
Quantum Cancer Therapeutics Discovery - REST API Endpoints
Provides high-performance RESTful endpoints for:
- SMILES validation, 2D structure rendering, and physicochemical calculation
- Classical SVM, Random Forest, and QSVM inferences
- Table-RAG exploratory scientific question answering
- Dataset retrieval & CSV/PDF exports
- Hardened security: batch size cap, model parameter validation, PDF filename sanitization
"""

import copy
import csv
import io
import json
import re
import inspect
from functools import lru_cache
from typing import List, Optional, Dict, Any
from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field
from rdkit import Chem

from core.chemistry import (
    validate_smiles,
    verify_molecule_and_smiles,
    get_molecular_properties,
    generate_morgan_fingerprint,
    generate_2d_structure_base64,
    generate_2d_structure_svg,
    compute_normalized_lipinski_radar_data,
    compute_fingerprint_activation_summary,
    fetch_external_compound_intel,
    SAMPLE_MOLECULES
)
from core.database import (
    format_ist_timestamp,
    get_cached_prediction,
    get_user_analytics,
    log_screening_result,
    set_cached_prediction,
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
    report_timestamp: Optional[str] = None
    client_timestamp: Optional[str] = None


class ScreenRequest(BaseModel):
    smiles: str = Field(..., description="Molecular SMILES string")
    compound_name: str = Field("", description="Compound label or empty for Custom Candidate")
    model: str = Field("all", description="Model choice: 'svm', 'rf', 'qsvm', or 'all'")
    client_timestamp: Optional[str] = None
    record_history: bool = True


class CSVExportRequest(BaseModel):
    timeframe: str = Field("all", description="Timeframe filter: week, month, year, or all")
    current_result: Optional[Dict[str, Any]] = None


def _clean_preset_description(desc: str) -> str:
    """Strips '(ChEMBL Phase ...)' clinical tags from preset description strings."""
    cleaned = re.sub(r"\s*\(ChEMBL Phase[^)]*\)", "", str(desc or ""), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+\.", ".", cleaned).strip()
    return cleaned


BALANCED_PRESETS: Dict[str, Dict[str, Any]] = {
    name: {**meta, "description": _clean_preset_description(meta.get("description", ""))}
    for name, meta in {
        "Bexarotene": SAMPLE_MOLECULES["Bexarotene"],
        "Gefitinib": SAMPLE_MOLECULES["Gefitinib"],
        "Imatinib": SAMPLE_MOLECULES["Imatinib"],
        "Erlotinib": SAMPLE_MOLECULES["Erlotinib"],
        "Fluorouracil": SAMPLE_MOLECULES["Fluorouracil"],
        "Loperamide": SAMPLE_MOLECULES["Loperamide"],
        "Atropine": SAMPLE_MOLECULES["Atropine"],
        "Aspirin": {
            "smiles": "CC(=O)Oc1ccccc1C(=O)O",
            "description": "Cyclooxygenase (COX) NSAID reference control with negative antineoplastic baseline.",
            "indication": "Non-Oncology NSAID Control",
            "clinical_phase": 4,
            "true_activity": "Inactive",
        },
        "Caffeine": {
            "smiles": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
            "description": "Methylxanthine CNS stimulant benchmark used as non-cytotoxic baseline control.",
            "indication": "Non-Oncology Reference Control",
            "clinical_phase": 4,
            "true_activity": "Inactive",
        },
        "Ibuprofen": {
            "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
            "description": "Propionic acid NSAID control compound outside primary kinase oncology targets.",
            "indication": "Non-Oncology Analgesic Control",
            "clinical_phase": 4,
            "true_activity": "Inactive",
        },
    }.items()
}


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

@router.get("/api/status")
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
    """Returns balanced 10-compound preset library (oncology actives + benchmark controls)."""
    return {
        "status": "success",
        "samples": BALANCED_PRESETS
    }


@lru_cache(maxsize=256)
def _cached_screen_inference(canonical_smiles: str, model_choice: str) -> Dict[str, Any]:
    """
    Two-tier cached inference pipeline keyed by (canonical_smiles, model_choice):
    1) In-process LRU cache (sub-millisecond)
    2) Persistent SQLite prediction_cache table (< 10 ms across Render restarts)
    """
    db_hit = get_cached_prediction(canonical_smiles, model_choice)
    if db_hit is not None:
        return db_hit

    mol = Chem.MolFromSmiles(canonical_smiles)
    props = get_molecular_properties(mol)
    fp = generate_morgan_fingerprint(mol)
    fp_summary = compute_fingerprint_activation_summary(mol, fp)
    radar_data = compute_normalized_lipinski_radar_data(props)
    structure_svg = generate_2d_structure_svg(mol, width=360, height=240)
    structure_b64 = generate_2d_structure_base64(mol, width=320, height=260)
    predictions = model_manager.predict_molecule(mol, model_key=model_choice)
    ad_status = model_manager.check_applicability_domain(fp, threshold=0.35)
    ext_intel = fetch_external_compound_intel(canonical_smiles)

    svm_res = predictions.get("svm", {})
    rf_res = predictions.get("rf", {})
    qsvm_res = predictions.get("qsvm", {})
    available_models = [m for m in (svm_res, rf_res, qsvm_res) if m]
    active_votes = sum(1 for m in available_models if m.get("prediction") == "Active")
    total_models = len(available_models)
    consensus = "Active" if (active_votes >= 2 or (total_models == 1 and active_votes == 1)) else "Inactive"
    consensus_conf_pct = (
        round((sum(float(m.get("confidence", 0.0)) for m in available_models) / total_models) * 100.0, 1)
        if total_models > 0
        else 0.0
    )

    result = {
        "canonical_smiles": canonical_smiles,
        "properties": props,
        "predictions": predictions,
        "in_domain": ad_status["in_domain"],
        "max_similarity": ad_status["max_similarity"],
        "external_intel": ext_intel,
        "radar_data": radar_data,
        "fingerprint_summary": fp_summary,
        "structure_svg": structure_svg,
        "structure_2d_base64": structure_b64,
        "consensus": consensus,
        "consensus_confidence": consensus_conf_pct,
        "active_votes": active_votes,
        "total_models": total_models,
        "benchmarks": model_manager.get_benchmark_metrics(),
    }
    set_cached_prediction(canonical_smiles, model_choice, result)
    return result


def warmup_preset_predictions() -> int:
    """Precomputes and caches inference results for all curated presets into SQLite + LRU memory."""
    warmed = 0
    for name, meta in BALANCED_PRESETS.items():
        smi = str((meta or {}).get("smiles", "")).strip()
        if not smi:
            continue
        valid, canonical_smi, mol = validate_smiles(smi)
        if not valid or mol is None:
            continue
        try:
            _cached_screen_inference(canonical_smi, "all")
            warmed += 1
        except Exception as exc:
            print(f"[Warmup] Skipped {name}: {exc}")
    print(f"[Warmup] Cached {warmed}/{len(BALANCED_PRESETS)} curated presets.")
    return warmed


@router.post("/api/screen")
def screen_compound(req: ScreenRequest, request: Request):
    """
    Validates SMILES, executes LRU + SQLite cached SVM/RF/QSVM inference, persists screening log
    to SQLite for authenticated researchers, and returns full verdicts, Lipinski/Veber metrics,
    RDKit 2D structure SVG, radar coordinates, and diagnostics.
    """
    model_choice = (req.model or "all").lower().strip()
    if model_choice not in VALID_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid model choice '{req.model}'. Must be one of: {sorted(list(VALID_MODELS))}."
        )

    is_verified, verification_msg, mol, details = verify_molecule_and_smiles(
        req.compound_name,
        req.smiles
    )
    if not is_verified or mol is None:
        raise HTTPException(status_code=400, detail=verification_msg)

    canonical_smi = details.get("canonical_smiles", req.smiles)
    resolved_name = details.get("input_name") or req.compound_name.strip() or "Custom Candidate"

    payload = copy.deepcopy(_cached_screen_inference(canonical_smi, model_choice))
    payload["compound_name"] = resolved_name
    props = payload["properties"]
    predictions = payload["predictions"]

    stored_record = rag_engine.add_inference_record(
        smiles=canonical_smi,
        compound_name=resolved_name,
        props=props,
        predictions=predictions,
        source="Web Workstation"
    )

    is_active = (payload["consensus"] == "Active")
    verdict_banner = "ACTIVE AGAINST CANCER" if is_active else "INACTIVE AGAINST CANCER"
    actual_ts = format_ist_timestamp(req.client_timestamp)

    response_payload = {
        "status": "success",
        "compound_name": resolved_name,
        "input_smiles": req.smiles,
        "canonical_smiles": canonical_smi,
        "architecture": model_choice,
        "verification": verification_msg,
        "overall_cancer_activity_result": verdict_banner,
        "consensus": payload["consensus"],
        "consensus_confidence": payload["consensus_confidence"],
        "active_votes": payload["active_votes"],
        "total_models": payload["total_models"],
        "properties": props,
        "predictions": predictions,
        "in_domain": payload["in_domain"],
        "max_similarity": payload["max_similarity"],
        "external_intel": payload["external_intel"],
        "radar_data": payload["radar_data"],
        "fingerprint_summary": payload["fingerprint_summary"],
        "structure_svg": payload["structure_svg"],
        "structure_2d_base64": payload["structure_2d_base64"],
        "benchmarks": payload["benchmarks"],
        "record_id": stored_record["compound_id"],
        "timestamp": actual_ts,
        "screened_at": actual_ts,
    }

    session_obj = request.scope.get("session") or {}
    session_user = session_obj.get("user") if isinstance(session_obj, dict) else None
    if session_user and session_user.get("email") and req.record_history:
        log_screening_result(
            user_email=str(session_user["email"]).strip().lower(),
            compound_name=resolved_name,
            canonical_smiles=canonical_smi,
            verdict="ACTIVE" if is_active else "INACTIVE",
            consensus_confidence=payload["consensus_confidence"],
            svm_conf=predictions.get("svm", {}).get("confidence"),
            rf_conf=predictions.get("rf", {}).get("confidence"),
            qsvm_conf=predictions.get("qsvm", {}).get("confidence"),
            mw=props.get("molecular_weight"),
            logp=props.get("alogp"),
            tpsa=props.get("polar_surface_area"),
            lipinski_compliant=bool(props.get("is_druglike", True)),
            screened_at=actual_ts,
            model_breakdown_json=json.dumps(predictions),
            architecture=model_choice,
            result_payload_json=json.dumps(response_payload),
        )

    return response_payload


@router.get("/api/history")
def get_researcher_history(
    request: Request,
    timeframe: str = Query("all", description="Timeframe filter: week, month, year, or all"),
):
    """Returns the signed-in researcher's SQLite screening history and analytics KPIs."""
    session_obj = request.scope.get("session") or {}
    session_user = session_obj.get("user") if isinstance(session_obj, dict) else None
    if not session_user or not session_user.get("email"):
        raise HTTPException(
            status_code=401,
            detail="Authentication required to access personal screening history.",
        )

    analytics = get_user_analytics(user_email=session_user["email"], timeframe=timeframe)
    return {
        "status": "success",
        **analytics,
    }


@router.get("/api/export/csv")
def export_screening_csv():
    """Exports session table screening history as a downloadable CSV."""
    df = rag_engine.get_table_df()
    csv_str = df.to_csv(index=False)
    return Response(
        content=csv_str,
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=cancer_screening_results.csv"}
    )


@router.post("/api/export/csv")
def export_screening_csv_post(request: Request, req: Optional[CSVExportRequest] = None):
    """Streams SQLite researcher screening history (or current screening result) as CSV download."""
    session_obj = request.scope.get("session") or {}
    session_user = session_obj.get("user") if isinstance(session_obj, dict) else None
    timeframe = req.timeframe if req else "all"

    rows: List[Dict[str, Any]] = []
    if session_user and session_user.get("email"):
        analytics = get_user_analytics(user_email=session_user["email"], timeframe=timeframe)
        rows = analytics.get("records", [])

    if rows:
        fieldnames = [
            "id", "compound_name", "canonical_smiles", "architecture", "verdict", "consensus_confidence",
            "svm_conf", "rf_conf", "qsvm_conf", "mw", "logp", "tpsa", "lipinski_compliant", "screened_at"
        ]
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
        csv_str = buf.getvalue()
    elif req and req.current_result:
        res = req.current_result
        props = res.get("properties") or {}
        preds = res.get("predictions") or {}
        buf = io.StringIO()
        fieldnames = [
            "compound_name", "canonical_smiles", "verdict", "consensus_confidence",
            "svm_conf", "rf_conf", "qsvm_conf", "mw", "logp", "tpsa", "lipinski_compliant", "screened_at"
        ]
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow({
            "compound_name": res.get("compound_name", ""),
            "canonical_smiles": res.get("canonical_smiles", ""),
            "verdict": str(res.get("consensus", "")).upper(),
            "consensus_confidence": res.get("consensus_confidence", ""),
            "svm_conf": (preds.get("svm") or {}).get("confidence", ""),
            "rf_conf": (preds.get("rf") or {}).get("confidence", ""),
            "qsvm_conf": (preds.get("qsvm") or {}).get("confidence", ""),
            "mw": props.get("molecular_weight", ""),
            "logp": props.get("alogp", ""),
            "tpsa": props.get("polar_surface_area", ""),
            "lipinski_compliant": bool(props.get("is_druglike", True)),
            "screened_at": res.get("timestamp") or res.get("screened_at") or format_ist_timestamp(),
        })
        csv_str = buf.getvalue()
    else:
        df = rag_engine.get_table_df()
        csv_str = df.to_csv(index=False)

    return Response(
        content=csv_str,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="cancer_screening_history.csv"'},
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
    if "report_timestamp" in sig_params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
    ):
        pdf_kwargs["report_timestamp"] = req.report_timestamp or format_ist_timestamp(req.client_timestamp)

    pdf_bytes = generate_cancer_discovery_pdf(**pdf_kwargs)

    safe_filename = sanitize_filename(req.compound_name, suffix="_report.pdf")

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{safe_filename}"'}
    )

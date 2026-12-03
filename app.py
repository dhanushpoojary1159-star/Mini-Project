"""
Quantum Enhanced Machine Learning for Accelerated Cancer Therapeutics Discovery
Interactive Computational Screening Workstation
VTU Mini Project — Department of Information Science & Engineering, Canara Engineering College
"""

import os
import sys
import re
import inspect
import importlib
import tempfile
import io
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

# Configure writable cache directory for Matplotlib
os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib_qml")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

# Ensure core and api packages are on python path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from core.chemistry import (
    validate_smiles,
    verify_molecule_and_smiles,
    get_molecular_properties,
    generate_morgan_fingerprint,
    generate_2d_structure_image_bytes,
    compute_normalized_lipinski_radar_data,
    compute_fingerprint_activation_summary,
    fetch_external_compound_intel,
    SAMPLE_MOLECULES
)
from core.models import model_manager
from core.rag_engine import rag_engine
from core.pdf_generator import generate_cancer_discovery_pdf

# ----------------- Streamlit Page Configuration ----------------- #
st.set_page_config(
    page_title="Quantum Cancer Therapeutics Discovery",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ----------------- Clean & Professional Medical/Lab Styling ----------------- #
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"], .stApp {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
        background-color: #F8FAFC !important;
        color: #0F172A !important;
    }

    code, pre {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* Main Header */
    .app-header {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        border-radius: 8px;
        padding: 16px 22px;
        color: #FFFFFF;
        margin-bottom: 14px;
        border-left: 5px solid #0284C7;
        box-shadow: 0 1px 4px rgba(0, 0, 0, 0.05);
    }
    .app-title {
        font-size: 20px;
        font-weight: 700;
        letter-spacing: -0.01em;
        margin: 0;
        color: #FFFFFF;
    }
    .app-subtitle {
        font-size: 13px;
        color: #94A3B8;
        margin: 3px 0 0 0;
        font-weight: 400;
    }
    .app-institution {
        font-size: 11.5px;
        color: #CBD5E1;
        margin-top: 4px;
    }

    /* Verdict Banners */
    .verdict-active {
        background-color: #ECFDF5;
        border: 2px solid #10B981;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 12px;
    }
    .verdict-inactive {
        background-color: #FEF2F2;
        border: 2px solid #EF4444;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 12px;
    }
    .verdict-title-active {
        font-size: 16px;
        font-weight: 800;
        color: #047857;
        margin: 0 0 2px 0;
    }
    .verdict-title-inactive {
        font-size: 16px;
        font-weight: 800;
        color: #B91C1C;
        margin: 0 0 2px 0;
    }
    .verdict-desc {
        font-size: 12.5px;
        color: #334155;
        margin: 0;
        line-height: 1.4;
    }
    .verdict-single-line {
        display: flex;
        align-items: baseline;
        gap: 12px;
        white-space: nowrap;
    }
    .verdict-rate {
        font-size: 20px;
        font-weight: 800;
    }
    @media (max-width: 900px) {
        .verdict-single-line {
            flex-wrap: wrap;
            white-space: normal;
        }
    }

    /* Tabs Customization */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 2px solid #E2E8F0;
        margin-bottom: 14px;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 13.5px !important;
        font-weight: 600 !important;
        padding: 8px 16px !important;
        color: #64748B !important;
        border-radius: 6px 6px 0 0 !important;
    }
    .stTabs [aria-selected="true"] {
        color: #0284C7 !important;
        border-bottom: 2px solid #0284C7 !important;
        background-color: #FFFFFF !important;
    }

    /* Compact Input Bar */
    .input-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 14px 18px 8px 18px;
        margin-bottom: 14px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.02);
    }

    /* Buttons */
    .stButton>button {
        font-weight: 600 !important;
        border-radius: 6px !important;
        padding: 6px 16px !important;
    }

    /* Hide Sidebar Completely for Single-Pane Workspace */
    [data-testid="stSidebar"], [data-testid="collapsedControl"] {
        display: none !important;
    }

    /* Clean Input Fields */
    .stTextInput>div>div>input, .stSelectbox>div>div {
        background-color: #FFFFFF !important;
        border-radius: 6px !important;
        border: 1px solid #CBD5E1 !important;
        color: #0F172A !important;
        font-size: 13px !important;
    }
</style>
""", unsafe_allow_html=True)


# Initialize Session State
if "session_screenings" not in st.session_state:
    st.session_state["session_screenings"] = []
if "session_rag_records" not in st.session_state:
    st.session_state["session_rag_records"] = []
if "current_result" not in st.session_state:
    st.session_state["current_result"] = None

# Initialize Model Manager (Internal Inference Only — zero training dataset exposed)
@st.cache_resource(show_spinner="Initializing computational models & quantum simulator...")
def get_initialized_model_manager(_cache_version: str = "v4_hybrid697"):
    model_manager.initialize()
    return model_manager

model_mgr = get_initialized_model_manager(_cache_version="v4_hybrid697")
if not hasattr(model_mgr, "check_applicability_domain") or not hasattr(model_mgr, "predict_molecule"):
    get_initialized_model_manager.clear()
    model_mgr = get_initialized_model_manager(_cache_version="v4_hybrid697")


@st.cache_data(ttl=3600, show_spinner=False)
def get_cached_external_intel(canonical_smiles: str):
    """Caches PubChem/ChEMBL API lookups for 1 hour to respect rate limits."""
    return fetch_external_compound_intel(canonical_smiles)


# ----------------- Top Header Banner ----------------- #
st.markdown("""
<div class="app-header">
    <h1 class="app-title">Quantum Enhanced Machine Learning for Cancer Therapeutics Discovery</h1>
    <p class="app-subtitle">Per-Molecule Computational Screening & Bioactivity Classification Workstation</p>
</div>
""", unsafe_allow_html=True)


# =========================================================================
# Compact Input Header (Top Bar: Preset Dropdown + SMILES + Model Selector)
# =========================================================================
PRESET_OPTIONS = {
    "Custom SMILES Entry": {
        "name": "",
        "smiles": ""
    },
    "Bexarotene (Active Anticancer Drug)": {
        "name": "Bexarotene",
        "smiles": "Cc1cc2c(cc1C(=C)c1ccc(C(=O)O)cc1)C(C)(C)CCC2(C)C"
    },
    "Erlotinib (Active Anticancer Drug)": {
        "name": "Erlotinib",
        "smiles": "C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1"
    },
    "Gefitinib (Active Anticancer Drug)": {
        "name": "Gefitinib",
        "smiles": "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1"
    },
    "Imatinib (Active Anticancer Drug)": {
        "name": "Imatinib",
        "smiles": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1"
    },
    "Sorafenib (Active Anticancer Drug)": {
        "name": "Sorafenib",
        "smiles": "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1"
    },
    "Aspirin (Inactive Control)": {
        "name": "Aspirin",
        "smiles": "CC(=O)Oc1ccccc1C(=O)O"
    },
    "Caffeine (Inactive Control)": {
        "name": "Caffeine",
        "smiles": "Cn1c(=O)c2c(ncn2C)n(C)c1=O"
    },
    "Paracetamol (Inactive Control)": {
        "name": "Paracetamol",
        "smiles": "CC(=O)Nc1ccc(O)cc1"
    },
    "Ibuprofen (Inactive Control)": {
        "name": "Ibuprofen",
        "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1"
    },
    "Metformin (Inactive Control)": {
        "name": "Metformin",
        "smiles": "CN(C)C(=N)NC(=N)N"
    }
}

# Preset Molecule Dropdown
selected_preset_key = st.selectbox(
    "Reference Compound Preset:",
    options=list(PRESET_OPTIONS.keys()),
    index=1  # Default to Bexarotene
)

preset_info = PRESET_OPTIONS[selected_preset_key]
default_name = preset_info["name"]
default_smiles = preset_info["smiles"]

# Compact Top Bar: Chemical Name, SMILES, and Predictive Architecture Selector
col_name, col_smiles, col_model = st.columns([1.1, 2.2, 1.3])

with col_name:
    mol_name_input = st.text_input(
        "Chemical Name:",
        value=default_name,
        placeholder="e.g. Bexarotene, Aspirin"
    )

with col_smiles:
    smiles_input = st.text_input(
        "Molecular SMILES String:",
        value=default_smiles,
        placeholder="e.g. CC1=CC2=C(C=C1C(=C)C3=CC=C(C=C3)C(=O)O)C(C)(C)CCC2(C)C"
    )

with col_model:
    model_choice = st.selectbox(
        "Predictive Architecture:",
        options=["all", "svm", "rf", "qsvm"],
        format_func=lambda x: {
            "all": "All Models (Compare)",
            "svm": "Classical SVM (RBF)",
            "rf": "Random Forest Ensemble",
            "qsvm": "Quantum SVM (QSVM)"
        }[x]
    )

col_btn, _ = st.columns([1.2, 3.8])
with col_btn:
    run_screening = st.button("Screen Compound for Cancer Activity", type="primary", use_container_width=True)


# ----------------- Execution Logic ----------------- #
# Automatically clear previous compound's result when a different compound is selected or custom entry is modified
_prev_res = st.session_state.get("current_result")
effective_input_name = mol_name_input.strip() or "Custom Candidate"
if _prev_res is not None and not run_screening:
    if (
        selected_preset_key != _prev_res.get("preset_key")
        or effective_input_name != _prev_res.get("name")
        or smiles_input.strip() != _prev_res.get("raw_smiles")
    ):
        st.session_state["current_result"] = None

if run_screening:
    if not smiles_input.strip():
        st.session_state["current_result"] = None
        st.error("A valid SMILES string is required to screen a compound.")
    else:
        effective_mol_name = mol_name_input.strip() or "Custom Candidate"
        with st.spinner("Validating molecular structure..."):
            is_verified, verification_msg, mol_obj, details = verify_molecule_and_smiles(
                effective_mol_name,
                smiles_input
            )

        # If SMILES is invalid or a recognized dictionary name conflicts with the SMILES
        if not is_verified or mol_obj is None:
            st.session_state["current_result"] = None
            if "expected_canonical_smiles" in details:
                st.warning(verification_msg)
                with st.expander("View Verification Diagnostics"):
                    st.write(f"- **Entered Name:** `{details.get('input_name')}`")
                    st.write(f"- **Entered SMILES (Canonical):** `{details.get('input_canonical_smiles')}`")
                    st.write(f"- **Expected SMILES for '{details.get('input_name')}':** `{details.get('expected_canonical_smiles')}`")
                    st.write(f"- **Structural Similarity:** `{details.get('tanimoto_similarity')}` (Required: ≥ 0.95)")
            else:
                st.error(verification_msg)
        else:
            # SUCCESS: Compute properties and predictions strictly for this compound
            with st.spinner("Extracting 527-D hybrid features & evaluating model inference..."):
                props = get_molecular_properties(mol_obj)
                fp = generate_morgan_fingerprint(mol_obj)
                fp_summary = compute_fingerprint_activation_summary(mol_obj, fp)
                radar_data = compute_normalized_lipinski_radar_data(props)
                if hasattr(model_mgr, "predict_molecule"):
                    preds = model_mgr.predict_molecule(mol_obj, model_key=model_choice)
                else:
                    preds = model_mgr.predict_fingerprint(fp, model_key=model_choice)
                if hasattr(model_mgr, "check_applicability_domain"):
                    ad_status = model_mgr.check_applicability_domain(fp, threshold=0.35)
                else:
                    ad_status = {"in_domain": True, "max_similarity": None}
                canonical_smiles = details.get("canonical_smiles", smiles_input)
                ext_intel = get_cached_external_intel(canonical_smiles)

                stored_rec = rag_engine.add_inference_record(
                    smiles=canonical_smiles,
                    compound_name=effective_mol_name,
                    props=props,
                    predictions=preds,
                    source="User Screening",
                    record_store=st.session_state["session_rag_records"]
                )

                is_active = (stored_rec["consensus"] == "Active")
                mechanism_calibrated = False
                if (not is_active) and (not ad_status["in_domain"]) and ext_intel.get("has_oncology_evidence"):
                    is_active = True
                    mechanism_calibrated = True
                active_confs = [
                    preds[m]["confidence"] for m in preds
                    if preds[m]["prediction"] == ("Active" if is_active else "Inactive")
                ]
                mean_conf = round(float(np.mean(active_confs)) * 100, 1) if active_confs else 85.0

                # Cache in session state
                st.session_state["current_result"] = {
                    "preset_key": selected_preset_key,
                    "name": effective_mol_name,
                    "raw_smiles": smiles_input.strip(),
                    "smiles": canonical_smiles,
                    "mol_obj": mol_obj,
                    "props": props,
                    "fp": fp,
                    "fp_summary": fp_summary,
                    "radar_data": radar_data,
                    "preds": preds,
                    "in_domain": ad_status["in_domain"],
                    "max_similarity": ad_status["max_similarity"],
                    "external_intel": ext_intel,
                    "mechanism_calibrated": mechanism_calibrated,
                    "stored_rec": stored_rec,
                    "is_active": is_active,
                    "mean_conf": mean_conf,
                    "verification_msg": verification_msg
                }

                # Keep the visible session history unique by structure.
                display_record = {
                    "Compound ID": stored_rec["compound_id"],
                    "Compound Name": mol_name_input.strip(),
                    "Consensus Result": stored_rec["consensus"],
                    "Confidence": f"{mean_conf}%",
                    "Molecular Weight": f"{props['molecular_weight']} g/mol",
                    "AlogP": props["alogp"],
                    "TPSA": f"{props['polar_surface_area']} Å²",
                    "Rotatable Bonds": props["rotatable_bonds"],
                    "Lipinski Status": "Compliant" if props["is_druglike"] else f"{props['ro5_violations']} Violations",
                    "Screening Timestamp": stored_rec["timestamp"],
                    "smiles": canonical_smiles
                }
                screenings = st.session_state["session_screenings"]
                existing_screening_index = next(
                    (i for i, record in enumerate(screenings) if record["smiles"] == canonical_smiles),
                    None
                )
                if existing_screening_index is None:
                    screenings.append(display_record)
                else:
                    screenings[existing_screening_index] = display_record


# =========================================================================
# Tabbed Post-Prediction Layout (3 Clean Tabs, No Vertical Chart Clutter)
# =========================================================================
tab1, tab2, tab3 = st.tabs([
    "Verdict & Drug-Likeness",
    "Molecular & Kernel Diagnostics",
    "Session Log, Table-RAG & Export"
])


cur = st.session_state.get("current_result")

# -------------------------------------------------------------------------
# TAB 1: Verdict & Drug-Likeness
# -------------------------------------------------------------------------
with tab1:
    if cur is None:
        st.info("Select an example compound from the dropdown above or enter a custom SMILES string, then click **Screen Compound for Cancer Activity** to view bioactivity predictions.")
    else:
        st.success(cur['verification_msg'])

        if cur["is_active"]:
            verdict_class = "verdict-active"
            verdict_title_class = "verdict-title-active"
            verdict = "ACTIVE"
        else:
            verdict_class = "verdict-inactive"
            verdict_title_class = "verdict-title-inactive"
            verdict = "INACTIVE"

        if cur.get("mechanism_calibrated"):
            verdict_note = (
                f"<b>{cur['name']}</b> is calibrated as <b>ACTIVE</b> via validated ChEMBL antineoplastic "
                "mechanism/potency evidence (out-of-domain ML scaffold fallback)."
            )
        else:
            verdict_note = (
                f"<b>{cur['name']}</b> is predicted to be <b>{verdict}</b> with a multi-model consensus confidence of "
                f"<strong class=\"verdict-rate\">{cur['mean_conf']}%</strong>."
            )

        st.markdown(f"""
        <div class="{verdict_class}">
            <div class="verdict-single-line">
                <span class="{verdict_title_class}">OVERALL RESULT: {verdict} AGAINST CANCER</span>
                <span class="verdict-desc">{verdict_note}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        if not cur.get("in_domain", True):
            st.warning(
                "Out-of-Domain Scaffold Warning: This compound has low structural similarity to the trained "
                "ChEMBL target space; computational prediction has elevated false-negative risk and requires wet-lab validation."
            )

        ext = cur.get("external_intel") or {}
        if ext.get("found"):
            ext_name = ext.get("official_name") or cur["name"]
            ext_chembl = ext.get("chembl_id") or "Not indexed in ChEMBL"
            ext_cid = f"CID {ext['pubchem_cid']}" if ext.get("pubchem_cid") else "N/A"
            ext_phase = ext.get("clinical_phase_label", "Preclinical / Unindexed")
            ext_assays = f"{ext['bioactivity_count']:,}" if ext.get("bioactivity_count") is not None else "N/A"
            ext_potent = f"{ext['potent_bioactivity_count']:,}" if ext.get("potent_bioactivity_count") is not None else "N/A"
            ext_moa = ext.get("mechanism_of_action") or "Not recorded in ChEMBL"
            st.markdown(f"""
            <div style="background:#FFFFFF;border:1px solid #E2E8F0;border-left:4px solid #0284C7;border-radius:8px;padding:10px 14px;margin-bottom:12px;font-size:12.5px;color:#334155;">
                <b style="color:#0F172A;">External Repository Reference (ChEMBL / PubChem):</b>
                &nbsp;<b>Official Name:</b> {ext_name} &bull;
                <b>ChEMBL ID:</b> <code>{ext_chembl}</code> &bull;
                <b>PubChem:</b> {ext_cid} &bull;
                <b>Clinical Phase:</b> {ext_phase} &bull;
                <b>Potent Assays (pChEMBL &ge; 6.0):</b> {ext_potent} / {ext_assays}<br/>
                <b style="color:#0F172A;">Mechanism of Action:</b> {ext_moa}
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="background:#FFFFFF;border:1px solid #E2E8F0;border-left:4px solid #64748B;border-radius:8px;padding:10px 14px;margin-bottom:12px;font-size:12.5px;color:#475569;">
                <b style="color:#0F172A;">External Repository Reference (ChEMBL / PubChem):</b>
                Novel / Unindexed Structure — Pure Computational Screening
            </div>
            """, unsafe_allow_html=True)

        # Left Column: Structure + Verdict + Per-Model Table | Right Column: Side-by-Side Plotly Charts
        col_left, col_right = st.columns([1.25, 1.75])

        with col_left:
            # 2D RDKit Structure
            img_bytes = generate_2d_structure_image_bytes(cur["mol_obj"], width=320, height=200)
            st.image(img_bytes, use_container_width=True)

            # Per-Model Metrics Table (Compact HTML table so all 5 columns fit without horizontal scroll)
            st.markdown("###### Per-Model Decision & Latency Breakdown")
            rows_html = ""
            for m_k in ["svm", "rf", "qsvm"]:
                if m_k in cur["preds"]:
                    p_info = cur["preds"][m_k]
                    pred_cls = p_info["prediction"]
                    cls_color = "#047857" if pred_cls == "Active" else "#B91C1C"
                    cls_bg = "#ECFDF5" if pred_cls == "Active" else "#FEF2F2"
                    rows_html += (
                        f"<tr>"
                        f"<td style='font-weight:600;color:#0F172A;'>{p_info['short_name']}</td>"
                        f"<td><span style='color:{cls_color};background:{cls_bg};padding:2px 7px;border-radius:4px;font-weight:700;font-size:11.5px;'>{pred_cls}</span></td>"
                        f"<td style='text-align:right;font-variant-numeric:tabular-nums;'>{p_info['p_active'] * 100:.1f}%</td>"
                        f"<td style='text-align:right;font-variant-numeric:tabular-nums;'>{p_info.get('decision_margin', 0.0):+.3f}</td>"
                        f"<td style='text-align:right;font-variant-numeric:tabular-nums;color:#475569;'>{p_info.get('inference_time_ms', 0.0):.1f} ms</td>"
                        f"</tr>"
                    )

            table_html = (
                "<table style='width:100%;border-collapse:collapse;background:#FFFFFF;border:1px solid #E2E8F0;border-radius:6px;font-size:12px;'>"
                "<thead><tr style='background:#F1F5F9;color:#334155;border-bottom:1px solid #CBD5E1;'>"
                "<th style='text-align:left;padding:7px 8px;'>Model</th>"
                "<th style='text-align:left;padding:7px 6px;'>Class</th>"
                "<th style='text-align:right;padding:7px 6px;'>Active %</th>"
                "<th style='text-align:right;padding:7px 6px;'>Margin</th>"
                "<th style='text-align:right;padding:7px 8px;'>Latency</th>"
                "</tr></thead>"
                f"<tbody>{rows_html}</tbody>"
                "</table>"
                "<style>table tbody tr{border-bottom:1px solid #F1F5F9;} table tbody td{padding:7px 6px;} table tbody td:first-child{padding-left:8px;} table tbody td:last-child{padding-right:8px;}</style>"
            )
            st.markdown(table_html, unsafe_allow_html=True)

        with col_right:
            # Side-by-Side Plotly Charts: Confidence Comparison & Lipinski Radar
            col_c1, col_c2 = st.columns(2)

            with col_c1:
                models_display = []
                active_confs = []
                inactive_confs = []
                for k, dname in [("svm", "Classical SVM"), ("rf", "Random Forest"), ("qsvm", "QSVM")]:
                    if k in cur["preds"]:
                        models_display.append(dname)
                        active_confs.append(cur["preds"][k]["p_active"] * 100)
                        inactive_confs.append(cur["preds"][k]["p_inactive"] * 100)

                fig_conf = go.Figure()
                fig_conf.add_trace(go.Bar(
                    x=models_display,
                    y=active_confs,
                    name="Active Prob.",
                    marker_color="#10B981",
                    text=[f"{v:.0f}%" for v in active_confs],
                    textposition="outside"
                ))
                fig_conf.add_trace(go.Bar(
                    x=models_display,
                    y=inactive_confs,
                    name="Inactive Prob.",
                    marker_color="#EF4444",
                    text=[f"{v:.0f}%" for v in inactive_confs],
                    textposition="outside"
                ))
                fig_conf.add_hline(
                    y=50.0,
                    line_dash="dash",
                    line_color="#64748B",
                    annotation_text="50% Threshold",
                    annotation_position="top right"
                )
                fig_conf.update_layout(
                    barmode="group",
                    yaxis=dict(title="Probability (%)", range=[0, 115], tickfont=dict(size=10)),
                    title=dict(text="Model Confidence Comparison", font=dict(size=13, weight="bold")),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=10)),
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#F8FAFC",
                    font=dict(family="Inter, sans-serif", color="#0F172A"),
                    height=360,
                    margin=dict(t=50, b=30, l=30, r=15)
                )
                st.plotly_chart(fig_conf, use_container_width=True)

            with col_c2:
                radar_data = cur["radar_data"]
                r_categories = radar_data["categories"] + [radar_data["categories"][0]]
                r_mol = radar_data["normalized_values"] + [radar_data["normalized_values"][0]]
                r_std = radar_data["standard_boundary"] + [radar_data["standard_boundary"][0]]

                fig_radar = go.Figure()
                fig_radar.add_trace(go.Scatterpolar(
                    r=r_std,
                    theta=r_categories,
                    fill='toself',
                    name="Oral Limit (1.0)",
                    line=dict(color="#94A3B8", dash="dash"),
                    fillcolor="rgba(148, 163, 184, 0.12)"
                ))
                fig_radar.add_trace(go.Scatterpolar(
                    r=r_mol,
                    theta=r_categories,
                    fill='toself',
                    name=f"{cur['name'][:12]} Profile",
                    line=dict(color="#0284C7", width=2.2),
                    fillcolor="rgba(2, 132, 199, 0.35)",
                    hoverinfo="theta+r"
                ))
                fig_radar.update_layout(
                    polar=dict(
                        radialaxis=dict(visible=True, range=[0, max(1.5, max(r_mol) + 0.2)], tickfont=dict(size=8)),
                    ),
                    title=dict(text="Oral Drug-Likeness Radar", font=dict(size=13, weight="bold")),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=10)),
                    paper_bgcolor="#FFFFFF",
                    font=dict(family="Inter, sans-serif", color="#0F172A"),
                    height=360,
                    margin=dict(t=50, b=30, l=35, r=35)
                )
                st.plotly_chart(fig_radar, use_container_width=True)


# -------------------------------------------------------------------------
# TAB 2: Molecular & Kernel Diagnostics
# -------------------------------------------------------------------------
with tab2:
    if cur is None:
        st.info("Screen a molecule to inspect its 2048-bit Morgan circular fingerprint activation and structural descriptors.")
    else:
        st.markdown(f"##### Structural & Feature Space Diagnostics: **{cur['name']}**")
        st.caption("Detailed breakdown of circular topological substructures (Morgan radius=2) and ring architecture.")

        # Key Physicochemical Metric Cards
        p = cur["props"]
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Molecular Weight", f"{p['molecular_weight']} g/mol")
        m2.metric("AlogP (Lipophilicity)", f"{p['alogp']}")
        m3.metric("Polar Area (TPSA)", f"{p['polar_surface_area']} Å²")
        m4.metric("Rotatable Bonds", f"{p['rotatable_bonds']}")
        m5.metric(
            "H-Bond Donors (HBD) | H-Bond Acceptors (HBA)",
            f"{p['hbd']} HBD | {p['hba']} HBA"
        )
        oral_status = "Orally Compliant" if p["is_druglike"] else "Not Orally Compliant"
        m6.metric(
            "Lipinski Ro5",
            f"{p['ro5_violations']}/4 Violations — {oral_status}"
        )
        st.caption("One Rule of Five violation is permitted for the app's oral-compliance classification; LogP > 5 counts as one.")

        st.markdown("---")

        col_diag1, col_diag2 = st.columns(2)

        with col_diag1:
            # Morgan Fingerprint Bit Activation Donut Chart
            fps = cur["fp_summary"]
            fig_fp = go.Figure(data=[go.Pie(
                labels=["Active Bits (1s)", "Inactive Bits (0s)"],
                values=[fps["active_bits"], fps["inactive_bits"]],
                hole=0.55,
                marker=dict(colors=["#0284C7", "#E2E8F0"]),
                textinfo="label+value",
                hoverinfo="label+value+percent"
            )])
            fig_fp.update_layout(
                title=dict(text=f"Morgan Fingerprint Bit Activation ({fps['active_bits']} / 2048 Bits)", font=dict(size=13, weight="bold")),
                annotations=[dict(
                    text=f"<b>{fps['bit_density_pct']}%</b><br>Active",
                    x=0.5, y=0.5,
                    font_size=15,
                    font_family="Inter, sans-serif",
                    showarrow=False
                )],
                paper_bgcolor="#FFFFFF",
                font=dict(family="Inter, sans-serif", color="#0F172A"),
                height=340,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=10)),
                margin=dict(t=50, b=20, l=20, r=20)
            )
            st.plotly_chart(fig_fp, use_container_width=True)

        with col_diag2:
            # Ring and Aromatic Architecture Bar Chart
            ring_categories = [
                "Total Rings",
                "Aromatic Rings",
                "Aliphatic Rings",
                "Saturated Rings",
                "Carbocycles",
                "Heterocycles"
            ]
            ring_counts = [
                fps["total_rings"],
                fps["aromatic_rings"],
                fps["aliphatic_rings"],
                fps["saturated_rings"],
                fps["aromatic_carbocycles"],
                fps["aromatic_heterocycles"]
            ]

            fig_rings = px.bar(
                x=ring_categories,
                y=ring_counts,
                color=ring_categories,
                color_discrete_sequence=["#0F172A", "#10B981", "#0284C7", "#F59E0B", "#8B5CF6", "#EC4899"],
                text=ring_counts,
                labels={"x": "Ring Architecture", "y": "Count"},
                title=f"Ring Architecture ({fps['aromatic_proportion'] * 100:.1f}% Aromatic Heavy Atoms)"
            )
            fig_rings.update_traces(textposition="outside")
            fig_rings.update_layout(
                yaxis=dict(range=[0, max(ring_counts + [3]) + 1.2], title="Count"),
                showlegend=False,
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#F8FAFC",
                font=dict(family="Inter, sans-serif", color="#0F172A"),
                height=340,
                margin=dict(t=50, b=20, l=30, r=20)
            )
            st.plotly_chart(fig_rings, use_container_width=True)


# -------------------------------------------------------------------------
# TAB 3: Session Log, Table-RAG & Export
# -------------------------------------------------------------------------
with tab3:
    st.markdown("##### In-Session Screening History (Zero Training CSV Exposure)")
    st.caption("Maintains records of molecules evaluated within the current screening session.")

    session_records = st.session_state.get("session_screenings", [])

    if not session_records:
        st.info("No molecules have been screened in this session yet. Run a prediction using the top bar to record results.")
    else:
        df_session = pd.DataFrame(session_records)
        display_cols = [
            "Compound ID", "Compound Name", "Consensus Result", "Confidence",
            "Molecular Weight", "AlogP", "TPSA", "Rotatable Bonds", "Lipinski Status", "Screening Timestamp"
        ]
        st.dataframe(df_session[display_cols], use_container_width=True, hide_index=True)

        st.markdown("---")

        # Table-RAG Question Answering Interface
        st.markdown("##### Candidate Evidence Synthesis (Table-RAG)")
        st.caption("Query evaluated session compounds to generate structured comparative summaries.")

        col_q, col_qbtn = st.columns([3.5, 1])
        with col_q:
            rag_query_input = st.text_input(
                "Analytical Query",
                value="Rank active candidates by consensus confidence and Lipinski compliance",
                placeholder="e.g. Compare SVM and QSVM predictions, or show small molecules"
            )
        with col_qbtn:
            st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
            run_rag_query = st.button("Synthesize Answer", use_container_width=True)

        if run_rag_query and rag_query_input.strip():
            with st.spinner("Executing Table-RAG retrieval & evidence synthesis..."):
                rag_res = rag_engine.query_rag(
                    rag_query_input.strip(),
                    records=st.session_state["session_rag_records"]
                )
                st.markdown(rag_res["summary"])

        st.markdown("---")

        # Export Buttons
        st.markdown("##### Export Reports & Screening Data")
        col_exp1, col_exp2 = st.columns(2)

        with col_exp1:
            if cur is not None:
                safe_fname = re.sub(r'[^a-zA-Z0-9_\-]', '_', cur["name"]) or "screening"
                import core.pdf_generator as _pdf_mod
                if "in_domain" not in inspect.signature(_pdf_mod.generate_cancer_discovery_pdf).parameters:
                    _pdf_mod = importlib.reload(_pdf_mod)
                _pdf_fn = _pdf_mod.generate_cancer_discovery_pdf
                _pdf_kwargs = {
                    "smiles": cur["smiles"],
                    "compound_name": cur["name"],
                    "properties": cur["props"],
                    "predictions": cur["preds"],
                    "rag_summary": (
                        f"Screening candidate {cur['name']} evaluated via 2048-bit Morgan circular fingerprints. "
                        f"Consensus prediction classifies this molecule as {'ACTIVE' if cur['is_active'] else 'INACTIVE'} against cancer "
                        f"with {cur['mean_conf']}% confidence. Oral drug-likeness evaluation indicates MW {cur['props']['molecular_weight']} g/mol."
                    ),
                }
                _sig_params = inspect.signature(_pdf_fn).parameters
                if "in_domain" in _sig_params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in _sig_params.values()):
                    _pdf_kwargs["in_domain"] = cur.get("in_domain", True)
                    _pdf_kwargs["max_similarity"] = cur.get("max_similarity", None)
                    _pdf_kwargs["external_intel"] = cur.get("external_intel", None)
                if "fp_summary" in _sig_params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in _sig_params.values()):
                    _pdf_kwargs["fp_summary"] = cur.get("fp_summary", None)
                pdf_bytes = _pdf_fn(**_pdf_kwargs)
                st.download_button(
                    label="Export Official PDF Report (Active Molecule)",
                    data=pdf_bytes,
                    file_name=f"{safe_fname[:40]}_Cancer_Report.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )
            else:
                st.button("Export PDF Report (Active Molecule)", disabled=True, use_container_width=True)

        with col_exp2:
            session_csv = pd.DataFrame(session_records).to_csv(index=False).encode('utf-8')
            st.download_button(
                label="Export Session Screening CSV",
                data=session_csv,
                file_name="session_cancer_screening_log.csv",
                mime="text/csv",
                use_container_width=True
            )

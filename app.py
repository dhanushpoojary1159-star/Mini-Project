"""
Quantum Enhanced Machine Learning for Accelerated Cancer Therapeutics Discovery
Interactive Web Application Prototype
VTU Mini Project — Department of Information Science & Engineering, Canara Engineering College
"""

import os
import sys
import re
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
    initial_sidebar_state="expanded"
)

# ----------------- Clean & Professional Medical/Scientific Styling ----------------- #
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
        border-radius: 10px;
        padding: 22px 28px;
        color: #FFFFFF;
        margin-bottom: 20px;
        border-left: 5px solid #0284C7;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06);
    }
    .app-title {
        font-size: 22px;
        font-weight: 700;
        letter-spacing: -0.01em;
        margin: 0;
        color: #FFFFFF;
    }
    .app-subtitle {
        font-size: 13.5px;
        color: #94A3B8;
        margin: 4px 0 0 0;
        font-weight: 400;
    }
    .app-institution {
        font-size: 12px;
        color: #CBD5E1;
        margin-top: 6px;
    }

    /* Verdict Banners */
    .verdict-active {
        background-color: #ECFDF5;
        border: 2px solid #10B981;
        border-radius: 10px;
        padding: 18px 22px;
        margin: 16px 0;
    }
    .verdict-inactive {
        background-color: #FEF2F2;
        border: 2px solid #EF4444;
        border-radius: 10px;
        padding: 18px 22px;
        margin: 16px 0;
    }
    .verdict-title-active {
        font-size: 20px;
        font-weight: 800;
        color: #047857;
        margin: 0 0 4px 0;
    }
    .verdict-title-inactive {
        font-size: 20px;
        font-weight: 800;
        color: #B91C1C;
        margin: 0 0 4px 0;
    }
    .verdict-desc {
        font-size: 14px;
        color: #334155;
        margin: 0;
        line-height: 1.5;
    }

    /* Clean Input Fields */
    .stTextInput>div>div>input, .stTextArea>div>div>textarea, .stSelectbox>div>div {
        background-color: #FFFFFF !important;
        border-radius: 6px !important;
        border: 1px solid #CBD5E1 !important;
        color: #0F172A !important;
    }

    /* Buttons */
    .stButton>button {
        font-weight: 600 !important;
        border-radius: 6px !important;
        padding: 8px 20px !important;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #E2E8F0 !important;
    }
</style>
""", unsafe_allow_html=True)


# Initialize Model Manager (Internal Inference Only)
@st.cache_resource(show_spinner="Initializing computational models & quantum simulator...")
def get_initialized_model_manager():
    model_manager.initialize()
    return model_manager

model_mgr = get_initialized_model_manager()


# ----------------- Top Header ----------------- #
st.markdown("""
<div class="app-header">
    <h1 class="app-title">Quantum Enhanced Machine Learning for Cancer Therapeutics Discovery</h1>
    <p class="app-subtitle">Per-Molecule Computational Screening & Bioactivity Classification Platform</p>
    <div class="app-institution">
        <b>Visvesvaraya Technological University (VTU) Mini Project</b> &bull; Department of Information Science & Engineering, Canara Engineering College
    </div>
</div>
""", unsafe_allow_html=True)


# ----------------- Sidebar (Clean, Focused, Zero Dataset Exposure) ----------------- #
with st.sidebar:
    st.markdown("### Model Configuration")
    model_choice = st.radio(
        "Predictive Architecture:",
        options=["all", "svm", "rf", "qsvm"],
        format_func=lambda x: {
            "all": "All 3 Models (Consensus)",
            "svm": "Classical Support Vector Machine",
            "rf": "Random Forest Ensemble",
            "qsvm": "Quantum Support Vector Machine (QSVM)"
        }[x]
    )

    st.markdown("---")
    st.markdown("### Molecular Screening Guide")
    st.caption(
        "Enter a chemical name and its corresponding SMILES string to screen for general anticancer activity. "
        "The system validates cross-chemical consistency, extracts 2048-bit Morgan circular fingerprints, "
        "and evaluates predictive bioactivity across classical and quantum kernel architectures."
    )


# =========================================================================
# Main Page: Per-Chemical Cancer Screening & Bioactivity Analysis
# =========================================================================
st.markdown("#### Molecular Input & Chemical Verification")
st.caption("Provide the exact chemical name and valid SMILES string. Both fields are cross-verified before computational screening.")

# Preset selection to assist quick evaluation
preset_options = ["-- Custom Entry --"] + list(SAMPLE_MOLECULES.keys())
selected_preset = st.selectbox(
    "Pre-verified Oncology Compounds / Reference Molecules:",
    options=preset_options,
    index=1  # Default to Bexarotene
)

if selected_preset != "-- Custom Entry --":
    init_name = selected_preset
    init_smiles = SAMPLE_MOLECULES[selected_preset]["smiles"]
    preset_info = SAMPLE_MOLECULES[selected_preset]["description"]
    st.info(f"**Reference Molecule Profile:** {preset_info}")
else:
    init_name = ""
    init_smiles = ""

col_inp1, col_inp2 = st.columns([1, 1.8])

with col_inp1:
    mol_name_input = st.text_input(
        "Molecule Name:",
        value=init_name,
        placeholder="e.g. Bexarotene, Gefitinib, Fluorouracil"
    )

with col_inp2:
    smiles_input = st.text_input(
        "Molecular SMILES String:",
        value=init_smiles,
        placeholder="e.g. CC1=CC2=C(C=C1C(=C)C3=CC=C(C=C3)C(=O)O)C(C)(C)CCC2(C)C"
    )

col_btn, _ = st.columns([1, 3])
with col_btn:
    run_screening = st.button("Screen Compound for Cancer Activity", type="primary", use_container_width=True)

# Screening execution with strict chemical cross-verification
if run_screening:
    if not mol_name_input.strip() or not smiles_input.strip():
        st.error("Both the Molecule Name and the SMILES string are required. Please provide both fields.")
    else:
        with st.spinner("Cross-verifying chemical name against molecular structure..."):
            is_verified, verification_msg, mol_obj, details = verify_molecule_and_smiles(
                mol_name_input,
                smiles_input
            )

        # STRICT CHECK: If molecule name does not match SMILES or is invalid, STOP!
        if not is_verified or mol_obj is None:
            st.error(f"❌ {verification_msg}")
            if "expected_canonical_smiles" in details:
                with st.expander("View Verification Diagnostics"):
                    st.write(f"- **Entered Name:** `{details.get('input_name')}`")
                    st.write(f"- **Entered SMILES (Canonical):** `{details.get('input_canonical_smiles')}`")
                    st.write(f"- **Expected SMILES for '{details.get('input_name')}':** `{details.get('expected_canonical_smiles')}`")
                    st.write(f"- **Structural Similarity:** `{details.get('tanimoto_similarity')}` (Required: ≥ 0.95)")
        else:
            # Validation SUCCESS: Compute properties and model predictions exclusively for this molecule
            with st.spinner("Computing 2048-bit Morgan circular fingerprints & evaluating model inference..."):
                props = get_molecular_properties(mol_obj)
                fp = generate_morgan_fingerprint(mol_obj)
                fp_summary = compute_fingerprint_activation_summary(mol_obj, fp)
                preds = model_mgr.predict_fingerprint(fp, model_key=model_choice)
                canonical_smiles = details.get("canonical_smiles", smiles_input)

                stored_rec = rag_engine.add_inference_record(
                    smiles=canonical_smiles,
                    compound_name=mol_name_input.strip(),
                    props=props,
                    predictions=preds,
                    source="User Screening"
                )

            st.success(f"✅ {verification_msg}")

            # ----------------- OVERALL RESULT BASED ON GENERAL CANCER ----------------- #
            is_active = (stored_rec["consensus"] == "Active")
            
            # Calculate display confidence
            active_confs = [
                preds[m]["confidence"] for m in preds
                if preds[m]["prediction"] == stored_rec["consensus"]
            ]
            mean_conf = round(float(np.mean(active_confs)) * 100, 1) if active_confs else 85.0

            if is_active:
                st.markdown(f"""
                <div class="verdict-active">
                    <div class="verdict-title-active">OVERALL RESULT: ACTIVE AGAINST CANCER</div>
                    <p class="verdict-desc">
                        Based on computational screening using classical machine learning and quantum kernel models, 
                        <b>{mol_name_input.strip()}</b> is predicted to be 
                        <b>ACTIVE AGAINST CANCER</b> with an overall consensus confidence of <b>{mean_conf}%</b>.
                    </p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="verdict-inactive">
                    <div class="verdict-title-inactive">OVERALL RESULT: INACTIVE AGAINST CANCER</div>
                    <p class="verdict-desc">
                        Based on computational screening using classical machine learning and quantum kernel models, 
                        <b>{mol_name_input.strip()}</b> is predicted to be 
                        <b>INACTIVE AGAINST CANCER</b> with an overall consensus confidence of <b>{mean_conf}%</b>.
                    </p>
                </div>
                """, unsafe_allow_html=True)

            # ----------------- PER-CHEMICAL METRICS CARDS & TABLE ----------------- #
            st.markdown("##### 🔬 Per-Chemical Bioactivity & Performance Metrics")

            # Overall Model Consensus Indicator Card
            active_votes = sum(1 for m in ["svm", "rf", "qsvm"] if m in preds and preds[m]["prediction"] == "Active")
            total_models = sum(1 for m in ["svm", "rf", "qsvm"] if m in preds)
            consensus_state = stored_rec["consensus"]
            consensus_color = "#10B981" if is_active else "#EF4444"

            if active_votes == total_models:
                agreement_text = f"Unanimous Agreement: All {total_models} predictive architectures classify this compound as Active."
            elif active_votes == 0:
                agreement_text = f"Unanimous Agreement: All {total_models} predictive architectures classify this compound as Inactive."
            else:
                agreement_text = f"Majority Agreement: {active_votes} of {total_models} predictive architectures classify this compound as Active."

            st.markdown(f"""
            <div style="background-color: #FFFFFF; border: 1px solid #E2E8F0; border-left: 5px solid {consensus_color}; border-radius: 8px; padding: 12px 18px; margin-bottom: 14px;">
                <div style="font-size: 14px; font-weight: 700; color: #0F172A;">
                    Overall Model Consensus: <span style="color: {consensus_color}; font-weight: 800;">{consensus_state.upper()} ({active_votes}/{total_models} Models)</span>
                </div>
                <div style="font-size: 13px; color: #475569; margin-top: 2px;">
                    {agreement_text}
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Clean Per-Chemical Metrics Table
            pred_table_data = []
            for m_k in ["svm", "rf", "qsvm"]:
                if m_k in preds:
                    p_info = preds[m_k]
                    pred_table_data.append({
                        "Model Name": p_info["short_name"],
                        "Predicted Class": p_info["prediction"],
                        "Active Confidence (%)": f"{p_info['p_active'] * 100:.1f}%",
                        "Decision Margin": f"{p_info.get('decision_margin', 0.0):+.3f}",
                        "Inference Time (ms)": f"{p_info.get('inference_time_ms', 0.0):.1f} ms"
                    })
            st.dataframe(pd.DataFrame(pred_table_data), use_container_width=True, hide_index=True)

            # Structure and Properties Grid
            st.markdown("---")
            col_struct, col_props = st.columns([1, 1.4])

            with col_struct:
                st.markdown("##### 2D Chemical Structure")
                img_bytes = generate_2d_structure_image_bytes(mol_obj, width=360, height=260)
                st.image(img_bytes, use_container_width=True)

            with col_props:
                st.markdown("##### Physicochemical Properties (Oral Drug-Likeness)")
                cp1, cp2 = st.columns(2)
                with cp1:
                    st.metric("Molecular Weight", f"{props['molecular_weight']} g/mol")
                    st.metric("AlogP (Lipophilicity)", f"{props['alogp']}")
                    st.metric("Polar Surface Area (TPSA)", f"{props['polar_surface_area']} Å²")
                with cp2:
                    st.metric("Rotatable Bonds", f"{props['rotatable_bonds']}")
                    st.metric("H-Bond Donors / Acceptors", f"{props['hbd']} / {props['hba']}")
                    ro5_status = "Compliant (Oral Drug-like)" if props["is_druglike"] else f"{props['ro5_violations']} Violation(s)"
                    st.metric("Lipinski Ro5 Status", ro5_status)

            # ----------------- PER-CHEMICAL INTERACTIVE CHARTS (PLOTLY) ----------------- #
            st.markdown("---")
            st.markdown("##### 📈 Per-Chemical Interactive Analytics")
            st.caption("Detailed visual breakdown generated specifically for the queried molecule: multi-model confidence, oral drug-likeness radar, and Morgan fingerprint activation.")

            # Row 1: Confidence Comparison Chart & Lipinski Radar Chart
            col_chart1, col_chart2 = st.columns(2)

            with col_chart1:
                models_display = []
                active_confs = []
                inactive_confs = []
                for k, dname in [("svm", "Classical SVM"), ("rf", "Random Forest"), ("qsvm", "QSVM (Quantum)")]:
                    if k in preds:
                        models_display.append(dname)
                        active_confs.append(preds[k]["p_active"] * 100)
                        inactive_confs.append(preds[k]["p_inactive"] * 100)

                fig_conf = go.Figure()
                fig_conf.add_trace(go.Bar(
                    x=models_display,
                    y=active_confs,
                    name="Active Probability",
                    marker_color="#10B981",
                    text=[f"{v:.1f}%" for v in active_confs],
                    textposition="outside"
                ))
                fig_conf.add_trace(go.Bar(
                    x=models_display,
                    y=inactive_confs,
                    name="Inactive Probability",
                    marker_color="#EF4444",
                    text=[f"{v:.1f}%" for v in inactive_confs],
                    textposition="outside"
                ))
                fig_conf.add_hline(
                    y=50.0,
                    line_dash="dash",
                    line_color="#64748B",
                    annotation_text="Decision Threshold (50%)",
                    annotation_position="top right"
                )
                fig_conf.update_layout(
                    barmode="group",
                    yaxis=dict(title="Probability (%)", range=[0, 118]),
                    title="Model Confidence Comparison",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#F8FAFC",
                    font=dict(family="Inter, sans-serif", color="#0F172A"),
                    height=370,
                    margin=dict(t=50, b=40, l=40, r=20)
                )
                st.plotly_chart(fig_conf, use_container_width=True)

            with col_chart2:
                radar_data = compute_normalized_lipinski_radar_data(props)
                r_categories = radar_data["categories"] + [radar_data["categories"][0]]
                r_mol = radar_data["normalized_values"] + [radar_data["normalized_values"][0]]
                r_std = radar_data["standard_boundary"] + [radar_data["standard_boundary"][0]]

                fig_radar = go.Figure()
                fig_radar.add_trace(go.Scatterpolar(
                    r=r_std,
                    theta=r_categories,
                    fill='toself',
                    name="Oral Limit (1.0 = Max)",
                    line=dict(color="#94A3B8", dash="dash"),
                    fillcolor="rgba(148, 163, 184, 0.15)"
                ))
                fig_radar.add_trace(go.Scatterpolar(
                    r=r_mol,
                    theta=r_categories,
                    fill='toself',
                    name=f"{mol_name_input.strip()} Profile",
                    line=dict(color="#0284C7", width=2.5),
                    fillcolor="rgba(2, 132, 199, 0.35)",
                    text=[f"Actual: {val}" for val in radar_data["raw_values"]] + [f"Actual: {radar_data['raw_values'][0]}"],
                    hoverinfo="theta+text+r"
                ))
                fig_radar.update_layout(
                    polar=dict(
                        radialaxis=dict(visible=True, range=[0, max(1.5, max(r_mol) + 0.2)], tickfont=dict(size=9)),
                    ),
                    title="Oral Drug-Likeness Radar Chart (Lipinski & Veber)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1),
                    paper_bgcolor="#FFFFFF",
                    font=dict(family="Inter, sans-serif", color="#0F172A"),
                    height=370,
                    margin=dict(t=50, b=40, l=40, r=40)
                )
                st.plotly_chart(fig_radar, use_container_width=True)

            # Row 2: Morgan Fingerprint Activation & Aromatic Ring Summary
            col_chart3, col_chart4 = st.columns(2)

            with col_chart3:
                fig_fp = go.Figure(data=[go.Pie(
                    labels=["Active Bits (1s)", "Inactive Bits (0s)"],
                    values=[fp_summary["active_bits"], fp_summary["inactive_bits"]],
                    hole=0.55,
                    marker=dict(colors=["#0284C7", "#E2E8F0"]),
                    textinfo="label+value",
                    hoverinfo="label+value+percent"
                )])
                fig_fp.update_layout(
                    title=f"Morgan Fingerprint Activation ({fp_summary['active_bits']} / 2048 Bits, {fp_summary['bit_density_pct']}%)",
                    annotations=[dict(
                        text=f"{fp_summary['bit_density_pct']}%<br>Active",
                        x=0.5, y=0.5,
                        font_size=15,
                        font_family="Inter, sans-serif",
                        font_weight="bold",
                        showarrow=False
                    )],
                    paper_bgcolor="#FFFFFF",
                    font=dict(family="Inter, sans-serif", color="#0F172A"),
                    height=370,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    margin=dict(t=50, b=40, l=20, r=20)
                )
                st.plotly_chart(fig_fp, use_container_width=True)

            with col_chart4:
                ring_categories = [
                    "Total Rings",
                    "Aromatic Rings",
                    "Aliphatic Rings",
                    "Saturated Rings",
                    "Carbocycles",
                    "Heterocycles"
                ]
                ring_counts = [
                    fp_summary["total_rings"],
                    fp_summary["aromatic_rings"],
                    fp_summary["aliphatic_rings"],
                    fp_summary["saturated_rings"],
                    fp_summary["aromatic_carbocycles"],
                    fp_summary["aromatic_heterocycles"]
                ]

                fig_rings = px.bar(
                    x=ring_categories,
                    y=ring_counts,
                    color=ring_categories,
                    color_discrete_sequence=["#0F172A", "#10B981", "#0284C7", "#F59E0B", "#8B5CF6", "#EC4899"],
                    text=ring_counts,
                    labels={"x": "Ring Architecture", "y": "Count"},
                    title=f"Ring & Aromatic Architecture ({fp_summary['aromatic_proportion'] * 100:.1f}% Aromatic Atoms)"
                )
                fig_rings.update_traces(textposition="outside")
                fig_rings.update_layout(
                    yaxis=dict(range=[0, max(ring_counts + [3]) + 1.2], title="Count"),
                    showlegend=False,
                    paper_bgcolor="#FFFFFF",
                    plot_bgcolor="#F8FAFC",
                    font=dict(family="Inter, sans-serif", color="#0F172A"),
                    height=370,
                    margin=dict(t=50, b=40, l=40, r=20)
                )
                st.plotly_chart(fig_rings, use_container_width=True)

            # Download Buttons (Single-Molecule Export Only)
            st.markdown("---")
            col_dl1, col_dl2 = st.columns(2)

            with col_dl1:
                rag_summary_text = (
                    f"Computational bioactivity screening of {mol_name_input.strip()} was conducted using 2048-bit Morgan circular fingerprints. "
                    f"The consensus predictive evaluation classifies this molecule as {'ACTIVE' if is_active else 'INACTIVE'} against cancer. "
                    f"Physicochemical evaluation indicates Molecular Weight {props['molecular_weight']} g/mol and Lipinski compliance status: {ro5_status}."
                )
                pdf_bytes = generate_cancer_discovery_pdf(
                    smiles=canonical_smiles,
                    compound_name=mol_name_input.strip(),
                    properties=props,
                    predictions=preds,
                    rag_summary=rag_summary_text
                )
                safe_fname = re.sub(r'[^a-zA-Z0-9_\-]', '_', mol_name_input.strip())
                if not safe_fname or safe_fname.replace('_', '') == '':
                    safe_fname = "screening"

                st.download_button(
                    label="📄 Download Official PDF Report",
                    data=pdf_bytes,
                    file_name=f"{safe_fname[:50]}_Cancer_Screening_Report.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )

            with col_dl2:
                csv_data = pd.DataFrame([stored_rec]).to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📊 Download CSV Record",
                    data=csv_data,
                    file_name=f"{safe_fname[:50]}_record.csv",
                    mime="text/csv",
                    use_container_width=True
                )


# ----------------- Footer ----------------- #
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #64748B; font-size: 12px;'>"
    "Quantum Enhanced Machine Learning for Accelerated Cancer Therapeutics Discovery &bull; "
    "Canara Engineering College &bull; Visvesvaraya Technological University (VTU)"
    "</div>",
    unsafe_allow_html=True
)

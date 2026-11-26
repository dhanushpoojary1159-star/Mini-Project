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
    compute_nearest_neighbors_tanimoto,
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

    /* Professional Card */
    .info-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.02);
    }

    /* Tab Customization */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        border-bottom: 1px solid #E2E8F0;
    }
    .stTabs [data-baseweb="tab"] {
        font-size: 14px !important;
        font-weight: 600 !important;
        padding: 8px 18px !important;
        color: #64748B !important;
        border-radius: 6px 6px 0 0 !important;
    }
    .stTabs [aria-selected="true"] {
        color: #0284C7 !important;
        border-bottom: 2px solid #0284C7 !important;
        background-color: transparent !important;
    }

    /* Buttons */
    .stButton>button {
        font-weight: 600 !important;
        border-radius: 6px !important;
        padding: 8px 20px !important;
    }

    /* Clean Input Fields */
    .stTextInput>div>div>input, .stTextArea>div>div>textarea, .stSelectbox>div>div {
        background-color: #FFFFFF !important;
        border-radius: 6px !important;
        border: 1px solid #CBD5E1 !important;
        color: #0F172A !important;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #E2E8F0 !important;
    }
</style>
""", unsafe_allow_html=True)


# Initialize Model Manager
@st.cache_resource(show_spinner="Loading machine learning models & quantum simulator...")
def get_initialized_model_manager():
    model_manager.initialize()
    return model_manager

model_mgr = get_initialized_model_manager()


# ----------------- Top Header ----------------- #
st.markdown("""
<div class="app-header">
    <h1 class="app-title">Quantum Enhanced Machine Learning for Cancer Therapeutics Discovery</h1>
    <p class="app-subtitle">Computational Screening & Activity Classification Platform</p>
    <div class="app-institution">
        <b>Visvesvaraya Technological University (VTU) Mini Project</b> &bull; Department of Information Science & Engineering, Canara Engineering College
    </div>
</div>
""", unsafe_allow_html=True)


# ----------------- Sidebar ----------------- #
with st.sidebar:
    st.markdown("### Model Configuration")
    model_choice = st.radio(
        "Predictive Architecture:",
        options=["all", "svm", "rf", "qsvm"],
        format_func=lambda x: {
            "all": "All 3 Models (Consensus)",
            "svm": "Classical Support Vector Machine (96% Acc)",
            "rf": "Random Forest Ensemble (94% Acc)",
            "qsvm": "Quantum Support Vector Machine (60% Acc)"
        }[x]
    )

    st.markdown("---")
    st.markdown("### Dataset & Assay Summary")
    summary = model_mgr.get_dataset_summary()
    st.markdown(f"""
    - **Target Oncology Panel:**
      - EGFR (`CHEMBL203`), BRAF (`CHEMBL5145`)
      - CDK4 (`CHEMBL226`), CDK6 (`CHEMBL3430912`), PARP1 (`CHEMBL3105`)
    - **Bioactivity Criterion:** $\\text{{IC}}_{{50}} \\le 1.0\\,\\mu\\text{{M}} \\iff p\\text{{IC}}_{{50}} \\ge 6.0$
    - **Total Compounds:** `{summary['total_compounds']}` (`{summary['active_compounds']}` Active, `{summary['inactive_compounds']}` Inactive)
    - **Fingerprint Encoding:** 2048-bit Morgan (ECFP4)
    - **Quantum Circuit:** 4-Qubit Parameterized ZZ Kernel (16-D Hilbert Space)
    """)

    with st.expander("🔬 NISQ Methodology Note", expanded=False):
        st.markdown("""
        **NISQ Quantum Kernel Benchmark:**  
        The Quantum Support Vector Machine (QSVM) is evaluated as an exploratory NISQ-era quantum kernel benchmark alongside classical baselines (RBF-SVM and Random Forest). 
        To operate within current NISQ hardware limits, 2048-bit fingerprints are compressed via PCA to 4 qubits ($2^4 = 16$-dimensional Hilbert space), characterizing quantum kernel geometry and minority-class sensitivity on oncology data.
        """)


# ----------------- Main Tabs ----------------- #
tab1, tab2, tab3 = st.tabs([
    "Molecular Screening",
    "Model Performance Benchmarks",
    "ChEMBL Dataset Reference"
])


# =========================================================================
# TAB 1: Molecular Cancer Screening
# =========================================================================
with tab1:
    st.markdown("#### Molecular Input & Validation")
    st.caption("Enter the exact molecule name and its corresponding SMILES notation. Both entries must be valid and chemically match each other to evaluate cancer activity.")

    # Preset selection to assist quick verification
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

    # Screening execution with strict validation
    if run_screening:
        if not mol_name_input.strip() or not smiles_input.strip():
            st.error("Both the Molecule Name and the SMILES string are required. Please provide both fields.")
        else:
            with st.spinner("Verifying chemical name against molecular structure..."):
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
                # Validation SUCCESS: Compute properties and model predictions
                with st.spinner("Computing 2048-bit Morgan fingerprints & executing model inference..."):
                    props = get_molecular_properties(mol_obj)
                    fp = generate_morgan_fingerprint(mol_obj)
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
                            Based on computational screening using classical machine learning and quantum kernel models 
                            trained on cancer bioactivity datasets, <b>{mol_name_input.strip()}</b> is predicted to be 
                            <b>ACTIVE AGAINST CANCER</b> with an overall model confidence of <b>{mean_conf}%</b>.
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="verdict-inactive">
                        <div class="verdict-title-inactive">OVERALL RESULT: INACTIVE AGAINST CANCER</div>
                        <p class="verdict-desc">
                            Based on computational screening using classical machine learning and quantum kernel models 
                            trained on cancer bioactivity datasets, <b>{mol_name_input.strip()}</b> is predicted to be 
                            <b>INACTIVE AGAINST CANCER</b> with an overall model confidence of <b>{mean_conf}%</b>.
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

                # Structure and Properties Grid
                col_struct, col_props = st.columns([1, 1.4])

                with col_struct:
                    st.markdown("##### 2D Chemical Structure")
                    img_bytes = generate_2d_structure_image_bytes(mol_obj, width=360, height=260)
                    st.image(img_bytes, use_container_width=True)

                with col_props:
                    st.markdown("##### Physicochemical Properties (Lipinski Profile)")
                    cp1, cp2 = st.columns(2)
                    with cp1:
                        st.metric("Molecular Weight", f"{props['molecular_weight']} g/mol")
                        st.metric("AlogP (Lipophilicity)", f"{props['alogp']}")
                        st.metric("Polar Surface Area (TPSA)", f"{props['polar_surface_area']} Å²")
                    with cp2:
                        st.metric("H-Bond Donors (HBD)", f"{props['hbd']}")
                        st.metric("H-Bond Acceptors (HBA)", f"{props['hba']}")
                        ro5_status = "Compliant (Drug-like)" if props["is_druglike"] else f"{props['ro5_violations']} Violation(s)"
                        st.metric("Lipinski Rule of 5", ro5_status)

                # Model Predictions Table
                st.markdown("##### Algorithmic Prediction Breakdown")
                pred_table_data = []
                for m_k in ["svm", "rf", "qsvm"]:
                    if m_k in preds:
                        p_info = preds[m_k]
                        pred_table_data.append({
                            "Model Architecture": p_info["short_name"],
                            "Anticancer Classification": p_info["prediction"],
                            "Confidence Score": f"{p_info['confidence'] * 100:.1f}%",
                            "Active Probability": f"{p_info['p_active'] * 100:.1f}%",
                            "Benchmark Accuracy": f"{p_info['benchmark_accuracy'] * 100:.1f}%"
                        })
                st.dataframe(pd.DataFrame(pred_table_data), use_container_width=True, hide_index=True)

                # ----------------- POST-PREDICTION VISUAL ANALYTICS (PLOTLY) ----------------- #
                st.markdown("---")
                st.markdown("##### 📈 Post-Prediction Visual Analytics")
                st.caption("Interactive computational analytics detailing model consensus, Lipinski drug-likeness radar profile, chemical space projection, and structural similarity.")

                # Row 1: Model Confidence Chart & Drug-Likeness Radar Chart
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
                        title="Model Confidence & Consensus",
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
                        name="Standard Limit (1.0 = Max)",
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
                        title="Drug-Likeness Radar Chart (Lipinski's Rule of 5)",
                        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1),
                        paper_bgcolor="#FFFFFF",
                        font=dict(family="Inter, sans-serif", color="#0F172A"),
                        height=370,
                        margin=dict(t=50, b=40, l=40, r=40)
                    )
                    st.plotly_chart(fig_radar, use_container_width=True)

                # Row 2: Chemical Space Map & Nearest-Neighbor Tanimoto Similarity
                col_chart3, col_chart4 = st.columns(2)

                with col_chart3:
                    chem_space = model_mgr.get_chemical_space_2d_pca(fp, query_name=mol_name_input.strip())
                    df_chem = pd.DataFrame(chem_space["reference_points"])
                    q_pt = chem_space["query_point"]
                    var_exp = chem_space["explained_variance"]

                    fig_pca = px.scatter(
                        df_chem,
                        x="pca_1",
                        y="pca_2",
                        color="color_group",
                        hover_data={"name": True, "chembl_id": True, "label": True, "pca_1": False, "pca_2": False, "color_group": False},
                        color_discrete_map={
                            "Active (Oncology)": "#10B981",
                            "Inactive (Control)": "#94A3B8"
                        },
                        labels={
                            "pca_1": f"PCA Component 1 ({var_exp[0]}% var)",
                            "pca_2": f"PCA Component 2 ({var_exp[1]}% var)",
                            "color_group": "Cohort"
                        },
                        title="Chemical Space Map (2D PCA Projection)"
                    )
                    fig_pca.add_trace(go.Scatter(
                        x=[q_pt["pca_1"]],
                        y=[q_pt["pca_2"]],
                        mode="markers+text",
                        marker=dict(
                            symbol="star",
                            size=18,
                            color="#F59E0B",
                            line=dict(color="#B45309", width=2)
                        ),
                        name=f"Queried: {q_pt['name']}",
                        text=[q_pt['name']],
                        textposition="top center",
                        hovertext=[f"Queried Candidate: {q_pt['name']}<br>PCA1: {q_pt['pca_1']}<br>PCA2: {q_pt['pca_2']}"],
                        hoverinfo="text"
                    ))
                    fig_pca.update_layout(
                        paper_bgcolor="#FFFFFF",
                        plot_bgcolor="#F8FAFC",
                        font=dict(family="Inter, sans-serif", color="#0F172A"),
                        height=370,
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                        margin=dict(t=50, b=40, l=40, r=20)
                    )
                    st.plotly_chart(fig_pca, use_container_width=True)

                with col_chart4:
                    nn_neighbors = compute_nearest_neighbors_tanimoto(mol_obj, top_k=5)
                    df_nn = pd.DataFrame(nn_neighbors)
                    df_nn["display_name"] = df_nn.apply(lambda r: f"{r['name']} ({r['chembl_id']})", axis=1)

                    fig_nn = px.bar(
                        df_nn,
                        x="tanimoto_similarity",
                        y="display_name",
                        orientation="h",
                        color="ground_truth_label",
                        color_discrete_map={
                            "Active": "#10B981",
                            "Inactive": "#EF4444"
                        },
                        text="tanimoto_similarity",
                        labels={
                            "tanimoto_similarity": "Tanimoto Structural Similarity",
                            "display_name": "Reference Compound",
                            "ground_truth_label": "Ground Truth"
                        },
                        title="Nearest-Neighbor Tanimoto Similarity (Top 5)"
                    )
                    fig_nn.update_traces(texttemplate='%{text:.3f}', textposition='outside')
                    fig_nn.update_layout(
                        xaxis=dict(range=[0, 1.15], title="Tanimoto Structural Similarity (0 - 1.0)"),
                        yaxis=dict(autorange="reversed", title=""),
                        paper_bgcolor="#FFFFFF",
                        plot_bgcolor="#F8FAFC",
                        font=dict(family="Inter, sans-serif", color="#0F172A"),
                        height=370,
                        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                        margin=dict(t=50, b=40, l=40, r=20)
                    )
                    st.plotly_chart(fig_nn, use_container_width=True)

                # Download Buttons
                st.markdown("---")
                col_dl1, col_dl2 = st.columns(2)

                with col_dl1:
                    rag_summary_text = (
                        f"Computational bioactivity screening of {mol_name_input.strip()} was conducted using 2048-bit Morgan structural fingerprints. "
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


# =========================================================================
# TAB 2: Model Performance Benchmarks (VTU Objective 3)
# =========================================================================
with tab2:
    st.markdown("#### Objective 3: Comparative Model Evaluation Metrics")
    st.caption("Empirical performance benchmarks loaded dynamically from `data/metrics.json` (Stratified 5-Fold Cross-Validation and Bemis-Murcko Scaffold Split with Zero Metadata Leakage).")

    st.info(
        "**Target Assay Context:** Classifiers are evaluated against validated ChEMBL oncological bioactivity assays: "
        "EGFR (Target ID: `CHEMBL203`), BRAF (`CHEMBL5145`), CDK4 (`CHEMBL226`), CDK6 (`CHEMBL3430912`), and PARP1 (`CHEMBL3105`) "
        "under standard bioactivity thresholds ($p\\text{IC}_{50} \\ge 6.0 \\iff \\text{IC}_{50} \\le 1.0\\,\\mu\\text{M}$ for Active)."
    )

    st.markdown("""
    > **NISQ Methodology Note:** The Quantum Support Vector Machine (QSVM) is evaluated as an exploratory NISQ-era quantum kernel benchmark alongside classical baselines (RBF-SVM and Random Forest). 
    > Compressing 2048-bit Morgan fingerprints to 4 principal components for a 4-qubit parameterized ZZ-feature map ($2^4 = 16$-dimensional Hilbert state space via PennyLane fidelity $|\\langle\\Phi(x)|\\Phi(z)\\rangle|^2$) reflects realistic physical hardware limits of the current NISQ era, establishing an empirical baseline for quantum machine learning in cancer therapeutics discovery.
    """)

    bm = model_mgr.get_benchmark_metrics()

    # 1. Stratified 5-Fold Cross Validation Table
    st.markdown("##### 1. Stratified 5-Fold Cross-Validation (Out-of-Fold Real Predictions)")
    cv_table_data = []
    for k in ["svm", "rf", "qsvm"]:
        if k in bm:
            m = bm[k]
            cv_table_data.append({
                "Model Architecture": m["name"],
                "Accuracy": f"{m['accuracy'] * 100:.1f}%",
                "Balanced Acc": f"{m['balanced_accuracy'] * 100:.1f}%",
                "Precision": f"{m['precision'] * 100:.1f}%",
                "Recall": f"{m['recall'] * 100:.1f}%",
                "F1-Score": f"{m['f1_score'] * 100:.1f}%",
                "MCC": f"{m['mcc']:.3f}",
                "PR-AUC": f"{m['pr_auc']:.3f}",
                "ROC-AUC": f"{m['roc_auc']:.3f}",
                "Feature Space": m["feature_space"]
            })
    st.dataframe(pd.DataFrame(cv_table_data), use_container_width=True, hide_index=True)

    # 2. Bemis-Murcko Scaffold Split Table
    st.markdown("##### 2. Bemis-Murcko Scaffold Generalization Test (Held-Out 20% Chemotypes)")
    scf_table_data = []
    for k in ["svm", "rf", "qsvm"]:
        if k in bm and "scaffold_test" in bm[k]:
            scf = bm[k]["scaffold_test"]
            scf_table_data.append({
                "Model Architecture": bm[k]["name"],
                "Test Accuracy": f"{scf.get('accuracy', 0.0) * 100:.1f}%",
                "Balanced Acc": f"{scf.get('balanced_accuracy', 0.0) * 100:.1f}%",
                "Precision": f"{scf.get('precision', 0.0) * 100:.1f}%",
                "Recall": f"{scf.get('recall', 0.0) * 100:.1f}%",
                "F1-Score": f"{scf.get('f1_score', 0.0) * 100:.1f}%",
                "MCC": f"{scf.get('mcc', 0.0):.3f}",
                "PR-AUC": f"{scf.get('pr_auc', 0.0):.3f}",
                "ROC-AUC": f"{scf.get('roc_auc', 0.0):.3f}"
            })
    st.dataframe(pd.DataFrame(scf_table_data), use_container_width=True, hide_index=True)

    # 3. Dynamic Visualization Chart
    chart_rows = []
    for k in ["svm", "rf", "qsvm"]:
        if k in bm:
            m = bm[k]
            chart_rows.append({
                "Model": m["short_name"],
                "Accuracy": m["accuracy"],
                "Balanced Acc": m["balanced_accuracy"],
                "F1-Score": m["f1_score"],
                "PR-AUC": m["pr_auc"],
                "ROC-AUC": m["roc_auc"]
            })
    chart_df = pd.DataFrame(chart_rows)
    melted = pd.melt(chart_df, id_vars=["Model"], var_name="Metric", value_name="Score")

    fig_bench = px.bar(
        melted,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        text_auto=".1%",
        color_discrete_map={
            "Classical SVM": "#0284C7",
            "Random Forest": "#10B981",
            "QSVM (Quantum)": "#8B5CF6"
        },
        title="Comparative Evaluation Across Key Real Performance Metrics"
    )
    fig_bench.update_layout(
        yaxis_range=[0, 1.05],
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(family="Inter, sans-serif", color="#0F172A")
    )
    st.plotly_chart(fig_bench, use_container_width=True)


# =========================================================================
# TAB 3: ChEMBL Dataset Reference
# =========================================================================
with tab3:
    st.markdown("#### ChEMBL Anticancer Training Dataset Reference")
    st.caption("Reference cohort of 217 compounds collected from ChEMBL public repository used to train and evaluate the classifiers.")

    st.markdown("""
    ##### Validated ChEMBL Target Bioactivity Panel
    The reference dataset indexes compounds characterized across primary cancer targets:
    - **EGFR (Epidermal Growth Factor Receptor)** — ChEMBL Target ID: `CHEMBL203` (Non-Small Cell Lung Cancer, Glioblastoma)
    - **BRAF (Serine/Threonine-Protein Kinase B-Raf)** — ChEMBL Target ID: `CHEMBL5145` (Melanoma, Colorectal Carcinoma)
    - **CDK4 (Cyclin-Dependent Kinase 4)** — ChEMBL Target ID: `CHEMBL226` (Breast Cancer, Liposarcoma)
    - **CDK6 (Cyclin-Dependent Kinase 6)** — ChEMBL Target ID: `CHEMBL3430912` (Hematologic Malignancies)
    - **PARP1 (Poly [ADP-ribose] Polymerase 1)** — ChEMBL Target ID: `CHEMBL3105` (BRCA1/2-deficient Tumors)
    - **Bioactivity Standard:** Active: $\\text{IC}_{50} \\le 1.0\\,\\mu\\text{M} \\iff p\\text{IC}_{50} \\ge 6.0$; Inactive: $\\text{IC}_{50} > 10.0\\,\\mu\\text{M}$.
    """)

    dataset_df = model_mgr.dataset_df
    if dataset_df is not None:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Total Compounds", len(dataset_df))
        with c2:
            st.metric("Active Oncology Compounds", int((dataset_df["clinical_label"] == 1).sum()))
        with c3:
            st.metric("Inactive Control Compounds", int((dataset_df["clinical_label"] == 0).sum()))

        search_query = st.text_input("Filter by ChEMBL ID or Compound Name:", "", placeholder="e.g. BEXAROTENE or CHEMBL1023")
        view_df = dataset_df.copy()
        if search_query.strip():
            view_df = view_df[
                view_df["Compound ChEMBL ID"].str.contains(search_query, case=False, na=False) |
                view_df["Name"].astype(str).str.contains(search_query, case=False, na=False)
            ]

        display_cols = ["Compound ChEMBL ID", "Name", "Max Phase", "Molecular Weight", "AlogP", "Polar Surface Area", "clinical_label", "smiles"]
        st.dataframe(view_df[display_cols], use_container_width=True, hide_index=True)


# ----------------- Footer ----------------- #
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #64748B; font-size: 12px;'>"
    "Quantum Enhanced Machine Learning for Accelerated Cancer Therapeutics Discovery &bull; "
    "Canara Engineering College &bull; Visvesvaraya Technological University (VTU)"
    "</div>",
    unsafe_allow_html=True
)

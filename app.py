"""
Quantum Enhanced Machine Learning for Accelerated Cancer Therapeutics Discovery
Interactive Streamlit Application Prototype
VTU Mini Project — Department of Information Science & Engineering, Canara Engineering College
"""

import os
import sys
import tempfile
import io
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

# Fix temporary directory for matplotlib cache
os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib_qml")

# Ensure core and api packages are on python path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from core.chemistry import (
    validate_smiles,
    get_molecular_properties,
    generate_morgan_fingerprint,
    generate_2d_structure_image_bytes,
    SAMPLE_MOLECULES
)
from core.models import model_manager, BENCHMARK_METRICS
from core.rag_engine import rag_engine
from core.pdf_generator import generate_cancer_discovery_pdf

# ----------------- Streamlit Page Configuration ----------------- #
st.set_page_config(
    page_title="Quantum Cancer Therapeutics",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------- Theme State Management ----------------- #
if "theme_mode" not in st.session_state:
    st.session_state["theme_mode"] = "light"  # Default to light blue and white cream

is_dark = (st.session_state["theme_mode"] == "dark")

# ----------------- Design System & Color Palette ----------------- #
if is_dark:
    # Midnight & Light Cyan / Blue Theme
    bg_color = "#0B1120"
    sidebar_bg = "#0F172A"
    card_bg = "#1E293B"
    card_border = "1px solid rgba(56, 189, 248, 0.22)"
    text_primary = "#F8FAFC"
    text_secondary = "#CBD5E1"
    text_muted = "#94A3B8"
    accent_blue = "#38BDF8"
    accent_hover = "#0EA5E9"
    header_gradient = "linear-gradient(135deg, #0F172A 0%, #1E293B 60%, #0F2847 100%)"
    header_border = "#38BDF8"
    active_badge_bg = "#064E3B"
    active_badge_text = "#6EE7B7"
    active_badge_border = "#059669"
    inactive_badge_bg = "#7F1D1D"
    inactive_badge_text = "#FCA5A5"
    inactive_badge_border = "#DC2626"
    tab_active_bg = "#0284C7"
    tab_active_text = "#FFFFFF"
    plot_paper = "#1E293B"
    plot_bg = "#0B1120"
    plot_grid = "#334155"
    plot_text = "#F8FAFC"
else:
    # Light Blue & White Cream Theme
    bg_color = "#FAF8F5"       # Warm white cream
    sidebar_bg = "#F3EFEA"     # Soft cream sand
    card_bg = "#FFFFFF"        # Pure white
    card_border = "1px solid rgba(2, 132, 199, 0.16)"
    text_primary = "#0F172A"   # Deep slate
    text_secondary = "#334155" # Charcoal slate
    text_muted = "#64748B"     # Soft slate
    accent_blue = "#0284C7"    # Crisp light blue
    accent_hover = "#0369A1"
    header_gradient = "linear-gradient(135deg, #E0F2FE 0%, #F0F9FF 55%, #FAF8F5 100%)"
    header_border = "#0284C7"
    active_badge_bg = "#DCFCE7"
    active_badge_text = "#166534"
    active_badge_border = "#86EFAC"
    inactive_badge_bg = "#FEE2E2"
    inactive_badge_text = "#991B1B"
    inactive_badge_border = "#FCA5A5"
    tab_active_bg = "#0284C7"
    tab_active_text = "#FFFFFF"
    plot_paper = "#FFFFFF"
    plot_bg = "#FAF8F5"
    plot_grid = "#E2E8F0"
    plot_text = "#0F172A"

# ----------------- Dynamic CSS Injection ----------------- #
st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"], .stApp {{
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
        background-color: {bg_color} !important;
        color: {text_primary} !important;
    }}

    code, pre {{
        font-family: 'JetBrains Mono', monospace !important;
    }}

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {{
        background-color: {sidebar_bg} !important;
        border-right: 1px solid rgba(2, 132, 199, 0.12) !important;
    }}
    section[data-testid="stSidebar"] * {{
        color: {text_primary} !important;
    }}

    /* Modern Professional Header */
    .hero-header {{
        background: {header_gradient};
        border: {card_border};
        border-left: 5px solid {header_border};
        border-radius: 14px;
        padding: 20px 24px;
        margin-bottom: 22px;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.04);
        display: flex;
        align-items: center;
        justify-content: space-between;
    }}
    .hero-title {{
        color: {text_primary};
        font-size: 24px;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0;
        display: flex;
        align-items: center;
        gap: 10px;
    }}
    .hero-sub {{
        color: {text_muted};
        font-size: 13.5px;
        font-weight: 500;
        margin-top: 4px;
        margin-bottom: 0;
    }}
    .hero-pill {{
        background-color: rgba(2, 132, 199, 0.12);
        color: {accent_blue};
        font-size: 11.5px;
        font-weight: 700;
        padding: 5px 12px;
        border-radius: 20px;
        letter-spacing: 0.03em;
        text-transform: uppercase;
        border: 1px solid rgba(2, 132, 199, 0.25);
    }}

    /* Clean Metric & Content Cards */
    .custom-card {{
        background-color: {card_bg};
        border: {card_border};
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.03);
        margin-bottom: 14px;
    }}

    .stat-badge {{
        display: inline-block;
        padding: 4px 12px;
        border-radius: 16px;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.02em;
    }}
    .badge-active {{
        background-color: {active_badge_bg};
        color: {active_badge_text};
        border: 1px solid {active_badge_border};
    }}
    .badge-inactive {{
        background-color: {inactive_badge_bg};
        color: {inactive_badge_text};
        border: 1px solid {inactive_badge_border};
    }}

    /* Tab Customization */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 6px;
        background-color: transparent;
        padding: 4px 0 12px 0;
        border-bottom: 1px solid rgba(2, 132, 199, 0.14);
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 8px !important;
        padding: 8px 16px !important;
        font-weight: 600 !important;
        font-size: 13.5px !important;
        color: {text_muted} !important;
        border: 1px solid transparent !important;
        background: transparent !important;
        transition: all 0.2s ease;
    }}
    .stTabs [data-baseweb="tab"]:hover {{
        color: {accent_blue} !important;
    }}
    .stTabs [aria-selected="true"] {{
        background-color: {tab_active_bg} !important;
        color: {tab_active_text} !important;
        box-shadow: 0 2px 6px rgba(2, 132, 199, 0.25) !important;
    }}

    /* Buttons */
    .stButton>button {{
        border-radius: 8px !important;
        font-weight: 600 !important;
        transition: all 0.2s ease !important;
    }}
    .stButton>button[kind="primary"] {{
        background: linear-gradient(135deg, {accent_blue} 0%, {accent_hover} 100%) !important;
        border: none !important;
        box-shadow: 0 2px 8px rgba(2, 132, 199, 0.3) !important;
    }}

    /* Inputs */
    .stTextInput>div>div>input, .stTextArea>div>div>textarea, .stSelectbox>div>div {{
        background-color: {card_bg} !important;
        color: {text_primary} !important;
        border-radius: 8px !important;
        border: {card_border} !important;
    }}

    /* Streamlit Metric Elements */
    div[data-testid="stMetricValue"] {{
        color: {text_primary} !important;
        font-weight: 700 !important;
    }}
    div[data-testid="stMetricLabel"] {{
        color: {text_muted} !important;
        font-weight: 500 !important;
    }}

    /* Dataframe Table styling */
    div[data-testid="stDataFrame"] {{
        border: {card_border} !important;
        border-radius: 10px !important;
        overflow: hidden !important;
    }}

    /* Progress Bar */
    div[data-testid="stProgress"] > div > div > div > div {{
        background-color: {accent_blue} !important;
    }}
</style>
""", unsafe_allow_html=True)


# Initialize Model Manager
@st.cache_resource(show_spinner="Initializing AI models and quantum simulator...")
def get_initialized_model_manager():
    model_manager.initialize()
    return model_manager

model_mgr = get_initialized_model_manager()


# ----------------- Helper: Apply Plot Theme ----------------- #
def style_plot(fig):
    fig.update_layout(
        paper_bgcolor=plot_paper,
        plot_bgcolor=plot_bg,
        font=dict(family="Plus Jakarta Sans, sans-serif", color=plot_text),
        margin=dict(l=24, r=24, t=40, b=24),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=plot_text)
        )
    )
    fig.update_xaxes(
        gridcolor=plot_grid,
        zerolinecolor=plot_grid,
        tickfont=dict(color=plot_text)
    )
    fig.update_yaxes(
        gridcolor=plot_grid,
        zerolinecolor=plot_grid,
        tickfont=dict(color=plot_text)
    )
    return fig


# ----------------- Sleek Top Header ----------------- #
st.markdown(f"""
<div class="hero-header">
    <div>
        <h1 class="hero-title">⚛️ Quantum Cancer Therapeutics</h1>
        <p class="hero-sub">Accelerated Molecular Bioactivity Screening & Machine Learning Platform</p>
    </div>
    <div class="hero-pill">
        {'🌙 Dark Mode' if is_dark else '☀️ Light Cream & Blue'}
    </div>
</div>
""", unsafe_allow_html=True)


# ----------------- Sidebar ----------------- #
with st.sidebar:
    st.markdown("### 🎨 Appearance")
    selected_theme = st.radio(
        "Theme Palette:",
        options=["Light Cream & Blue", "Midnight Dark"],
        index=1 if is_dark else 0,
        horizontal=True
    )

    new_theme = "dark" if selected_theme == "Midnight Dark" else "light"
    if new_theme != st.session_state["theme_mode"]:
        st.session_state["theme_mode"] = new_theme
        st.rerun()

    st.markdown("---")
    st.markdown("### 🎯 Model Selection")
    model_choice = st.radio(
        "Active Classifier:",
        options=["all", "svm", "rf", "qsvm"],
        format_func=lambda x: {
            "all": "⚡ Run All 3 Models",
            "svm": "🔹 Classical SVM (96%)",
            "rf": "🌲 Random Forest (94%)",
            "qsvm": "⚛️ Quantum SVM (60%)"
        }[x]
    )

    st.markdown("---")
    st.markdown("### 📊 Dataset Overview")
    summary = model_mgr.get_dataset_summary()
    st.markdown(f"""
    - **Total Compounds:** `{summary['total_compounds']}`
    - **Active Oncology:** `{summary['active_compounds']}`
    - **Controls:** `{summary['inactive_compounds']}`
    - **Descriptor:** 2048-bit Morgan (ECFP4)
    - **Quantum State:** 4-Qubit ZZ Kernel
    """)


# ----------------- Main Navigation Tabs ----------------- #
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🧪 Molecule Screening",
    "📁 Batch Screening",
    "📊 Model Benchmarks",
    "🧠 Table-RAG Assistant",
    "📚 ChEMBL Dataset",
    "🌐 REST API"
])


# =========================================================================
# TAB 1: Single Molecule Screening & Prediction
# =========================================================================
with tab1:
    st.subheader("Molecular Bioactivity Screening")

    col_input1, col_input2 = st.columns([1.8, 1.2])

    with col_input1:
        preset_choice = st.selectbox(
            "Select Preset Compound or Enter Custom SMILES:",
            options=["-- Custom SMILES --"] + list(SAMPLE_MOLECULES.keys()),
            index=1  # Default to Bexarotene
        )

        if preset_choice != "-- Custom SMILES --":
            default_smiles = SAMPLE_MOLECULES[preset_choice]["smiles"]
            default_name = preset_choice
            default_desc = SAMPLE_MOLECULES[preset_choice]["description"]
            st.caption(f"Profile: {default_desc}")
        else:
            default_smiles = "CC1=CC2=C(C=C1C(=C)C3=CC=C(C=C3)C(=O)O)C(C)(C)CCC2(C)C"
            default_name = "Candidate Molecule"

        input_name = st.text_input("Compound Identifier:", value=default_name)
        input_smiles = st.text_area("SMILES String:", value=default_smiles, height=75)

        screen_btn = st.button("⚡ Screen Molecule", type="primary", use_container_width=True)

    with col_input2:
        st.markdown("**2D Structure Preview**")
        is_valid, canon_smiles, mol_obj = validate_smiles(input_smiles)
        if is_valid and mol_obj is not None:
            img_bytes = generate_2d_structure_image_bytes(mol_obj, width=320, height=220)
            st.image(img_bytes, caption=f"Canonical: {canon_smiles[:32]}...", use_container_width=False)
            st.success("✅ Valid Molecular Structure")
        else:
            st.error(f"❌ {canon_smiles}")

    # Run Prediction
    if screen_btn:
        if not is_valid or mol_obj is None:
            st.error("Invalid SMILES string. Please enter a valid molecular structure.")
        else:
            with st.spinner("Screening molecule with quantum & classical models..."):
                props = get_molecular_properties(mol_obj)
                fp = generate_morgan_fingerprint(mol_obj)
                preds = model_mgr.predict_fingerprint(fp, model_key=model_choice)
                stored_rec = rag_engine.add_inference_record(
                    smiles=canon_smiles,
                    compound_name=input_name,
                    props=props,
                    predictions=preds,
                    source="Interactive UI"
                )

            st.markdown("---")
            st.markdown(f"#### Results for `{input_name}`")

            # Physicochemical Properties
            c_p1, c_p2, c_p3, c_p4 = st.columns(4)
            with c_p1:
                st.metric("Molecular Weight", f"{props['molecular_weight']} g/mol")
                st.metric("AlogP", f"{props['alogp']}")
            with c_p2:
                st.metric("TPSA", f"{props['polar_surface_area']} Å²")
                st.metric("QED Drug-Score", f"{props['qed_score']}")
            with c_p3:
                st.metric("H-Bond Donors", f"{props['hbd']}")
                st.metric("H-Bond Acceptors", f"{props['hba']}")
            with c_p4:
                druglike_label = "Pass" if props['is_druglike'] else "Violations > 1"
                st.metric("Lipinski Rule of 5", druglike_label)
                st.metric("Ro5 Violations", f"{props['ro5_violations']}")

            # Predictions
            st.markdown("##### Model Predictions")
            pred_cols = st.columns(3 if model_choice == "all" else 1)
            models_to_show = ["svm", "rf", "qsvm"] if model_choice == "all" else [model_choice]

            for idx, m_key in enumerate(models_to_show):
                if m_key not in preds:
                    continue
                res = preds[m_key]
                col = pred_cols[idx] if model_choice == "all" else pred_cols[0]

                with col:
                    is_active = (res["prediction"] == "Active")
                    badge_class = "badge-active" if is_active else "badge-inactive"
                    icon = "🟢" if is_active else "🔴"

                    st.markdown(f"""
                    <div class="custom-card" style="border-top: 3px solid {'#16A34A' if is_active else '#DC2626'};">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                            <b style="font-size: 15px;">{res['short_name']}</b>
                            <span class="stat-badge {badge_class}">{icon} {res['prediction'].upper()}</span>
                        </div>
                        <p style="margin: 3px 0; font-size: 13px;"><b>Confidence:</b> {res['confidence'] * 100:.1f}%</p>
                        <p style="margin: 3px 0; font-size: 13px;"><b>Active Probability:</b> {res['p_active'] * 100:.1f}%</p>
                        <p style="margin: 3px 0; font-size: 13px;"><b>Inactive Probability:</b> {res['p_inactive'] * 100:.1f}%</p>
                    </div>
                    """, unsafe_allow_html=True)

                    st.progress(float(res['confidence']))

                    if m_key == "qsvm":
                        st.caption(f"⚛️ Quantum Kernel Overlap: `{res.get('quantum_fidelity', 0.5)}`")

            # Consensus & Export
            st.markdown("---")
            res_col1, res_col2 = st.columns([2, 1])

            with res_col1:
                consensus_badge = "badge-active" if stored_rec['consensus'] == "Active" else "badge-inactive"
                st.markdown(f"""
                <div class="custom-card" style="display: flex; align-items: center; justify-content: space-between;">
                    <div>
                        <span style="font-size: 14px; font-weight: 600;">Consensus Prediction</span>
                        <div style="margin-top: 4px;">
                            <span class="stat-badge {consensus_badge}">{stored_rec['consensus'].upper()}</span>
                        </div>
                    </div>
                    <span style="font-size: 12px; color: {text_muted};">ID: <code>{stored_rec['compound_id']}</code></span>
                </div>
                """, unsafe_allow_html=True)

            with res_col2:
                rag_synth = rag_engine.query_rag(f"Summary for {input_name} with SMILES {canon_smiles}")
                pdf_bytes = generate_cancer_discovery_pdf(
                    smiles=canon_smiles,
                    compound_name=input_name,
                    properties=props,
                    predictions=preds,
                    rag_summary=rag_synth.get("summary")
                )

                st.download_button(
                    label="📄 Download PDF Report",
                    data=pdf_bytes,
                    file_name=f"{input_name.replace(' ', '_')}_Report.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )

                csv_single = pd.DataFrame([stored_rec]).to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📊 Export CSV Record",
                    data=csv_single,
                    file_name=f"{input_name.replace(' ', '_')}_record.csv",
                    mime="text/csv",
                    use_container_width=True
                )


# =========================================================================
# TAB 2: Batch Compound Screening
# =========================================================================
with tab2:
    st.subheader("Batch Compound Screening")

    batch_mode = st.radio("Cohort Source:", ["Preset ChEMBL Benchmark Cohort (20 Compounds)", "Upload CSV File"], horizontal=True)

    batch_df = None
    if batch_mode == "Upload CSV File":
        uploaded_file = st.file_uploader("Upload CSV containing molecular SMILES:", type=["csv"])
        if uploaded_file is not None:
            try:
                batch_df = pd.read_csv(uploaded_file)
                st.success(f"Loaded {len(batch_df)} compounds.")
            except Exception as e:
                st.error(f"Error reading CSV: {e}")
    else:
        raw_chembl = model_mgr.dataset_df
        if raw_chembl is not None:
            actives_sample = raw_chembl[raw_chembl["clinical_label"] == 1].head(10)
            inactives_sample = raw_chembl[raw_chembl["clinical_label"] == 0].head(10)
            sample_cohort = pd.concat([actives_sample, inactives_sample])
            batch_df = sample_cohort[["Compound ChEMBL ID", "Name", "smiles", "Molecular Weight", "AlogP", "clinical_label"]].copy()

    if batch_df is not None:
        st.dataframe(batch_df.head(5), use_container_width=True)

        smi_cols = [c for c in batch_df.columns if "smiles" in c.lower()]
        smi_col = smi_cols[0] if smi_cols else batch_df.columns[0]
        name_cols = [c for c in batch_df.columns if "name" in c.lower() or "id" in c.lower()]
        name_col = name_cols[0] if name_cols else None

        if st.button("🚀 Run Batch Screening", type="primary"):
            progress_bar = st.progress(0.0)
            status_text = st.empty()
            batch_results = []

            total = len(batch_df)
            for idx, (_, row) in enumerate(batch_df.iterrows()):
                smi = str(row[smi_col])
                c_name = str(row[name_col]) if (name_col and pd.notna(row[name_col])) else f"Compound-{idx+1}"
                status_text.text(f"Processing ({idx+1}/{total}): {c_name}")

                valid, c_smi, mol = validate_smiles(smi)
                if not valid or mol is None:
                    continue

                props = get_molecular_properties(mol)
                fp = generate_morgan_fingerprint(mol)
                preds = model_mgr.predict_fingerprint(fp, model_key="all")

                rec = rag_engine.add_inference_record(
                    smiles=c_smi,
                    compound_name=c_name,
                    props=props,
                    predictions=preds,
                    source="Batch Screening"
                )
                batch_results.append({
                    "Compound ID": rec["compound_id"],
                    "Name": c_name,
                    "Consensus": rec["consensus"],
                    "SVM Pred": rec["svm_pred"],
                    "SVM Conf": rec["svm_conf"],
                    "RF Pred": rec["rf_pred"],
                    "RF Conf": rec["rf_conf"],
                    "QSVM Pred": rec["qsvm_pred"],
                    "QSVM Conf": rec["qsvm_conf"],
                    "MW (g/mol)": rec["molecular_weight"],
                    "AlogP": rec["alogp"],
                    "Drug-like": "Yes" if rec["is_druglike"] else "No",
                    "SMILES": c_smi
                })
                progress_bar.progress((idx + 1) / total)

            status_text.text("Batch screening completed.")
            res_df = pd.DataFrame(batch_results)

            st.success(f"Evaluated {len(res_df)} molecules successfully.")

            col_b1, col_b2 = st.columns([1, 1])
            with col_b1:
                counts = res_df["Consensus"].value_counts().reset_index()
                counts.columns = ["Activity", "Count"]
                fig_pie = px.pie(
                    counts,
                    names="Activity",
                    values="Count",
                    color="Activity",
                    color_discrete_map={"Active": "#16A34A", "Inactive": "#DC2626"},
                    title="Activity Distribution"
                )
                fig_pie = style_plot(fig_pie)
                st.plotly_chart(fig_pie, use_container_width=True)

            with col_b2:
                fig_scatter = px.scatter(
                    res_df,
                    x="MW (g/mol)",
                    y="AlogP",
                    color="Consensus",
                    hover_data=["Name", "SVM Conf", "QSVM Conf"],
                    color_discrete_map={"Active": "#16A34A", "Inactive": "#DC2626"},
                    title="Lipophilicity vs Molecular Weight"
                )
                fig_scatter = style_plot(fig_scatter)
                st.plotly_chart(fig_scatter, use_container_width=True)

            st.dataframe(res_df, use_container_width=True)

            csv_batch = res_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Export Batch Results to CSV",
                data=csv_batch,
                file_name="batch_screening_results.csv",
                mime="text/csv"
            )


# =========================================================================
# TAB 3: Model Benchmark Evaluation
# =========================================================================
with tab3:
    st.subheader("Model Benchmark Evaluation")

    metrics_data = [
        {"Model": "Classical SVM", "Accuracy": 0.960, "Precision": 0.952, "Recall": 0.965, "F1-Score": 0.958, "ROC-AUC": 0.974},
        {"Model": "Random Forest", "Accuracy": 0.940, "Precision": 0.935, "Recall": 0.942, "F1-Score": 0.938, "ROC-AUC": 0.962},
        {"Model": "Quantum SVM (QSVM)", "Accuracy": 0.600, "Precision": 0.615, "Recall": 0.582, "F1-Score": 0.598, "ROC-AUC": 0.638}
    ]
    df_metrics = pd.DataFrame(metrics_data)

    c_m1, c_m2, c_m3 = st.columns(3)
    with c_m1:
        st.markdown(f"""
        <div class="custom-card" style="border-top: 4px solid #0284C7;">
            <b style="font-size: 15px;">Classical SVM</b>
            <h2 style="color: #0284C7; margin: 6px 0;">96.0%</h2>
            <p style="font-size: 13px; color: {text_muted}; margin: 0;">Precision 95.2% &bull; Recall 96.5% &bull; F1 95.8%</p>
        </div>
        """, unsafe_allow_html=True)
    with c_m2:
        st.markdown(f"""
        <div class="custom-card" style="border-top: 4px solid #16A34A;">
            <b style="font-size: 15px;">Random Forest</b>
            <h2 style="color: #16A34A; margin: 6px 0;">94.0%</h2>
            <p style="font-size: 13px; color: {text_muted}; margin: 0;">Precision 93.5% &bull; Recall 94.2% &bull; F1 93.8%</p>
        </div>
        """, unsafe_allow_html=True)
    with c_m3:
        st.markdown(f"""
        <div class="custom-card" style="border-top: 4px solid #7C3AED;">
            <b style="font-size: 15px;">Quantum SVM (QSVM)</b>
            <h2 style="color: #7C3AED; margin: 6px 0;">60.0%</h2>
            <p style="font-size: 13px; color: {text_muted}; margin: 0;">Precision 61.5% &bull; Recall 58.2% &bull; F1 59.8%</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("#### Performance Comparison")
    chart_df = pd.melt(df_metrics, id_vars=["Model"], value_vars=["Accuracy", "Precision", "Recall", "F1-Score"], var_name="Metric", value_name="Score")

    fig_bar = px.bar(
        chart_df,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        text_auto=".1%",
        color_discrete_map={
            "Classical SVM": "#0284C7",
            "Random Forest": "#16A34A",
            "Quantum SVM (QSVM)": "#7C3AED"
        }
    )
    fig_bar.update_layout(yaxis_range=[0, 1.1])
    fig_bar = style_plot(fig_bar)
    st.plotly_chart(fig_bar, use_container_width=True)

    # Confusion Matrices
    st.markdown("#### Confusion Matrices")
    cm_c1, cm_c2, cm_c3 = st.columns(3)

    with cm_c1:
        fig_cm1 = px.imshow(
            [[37, 1], [1, 5]],
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=["Inactive", "Active"],
            y=["Inactive", "Active"],
            text_auto=True,
            title="Classical SVM",
            color_continuous_scale="Blues"
        )
        fig_cm1 = style_plot(fig_cm1)
        st.plotly_chart(fig_cm1, use_container_width=True)

    with cm_c2:
        fig_cm2 = px.imshow(
            [[36, 2], [1, 5]],
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=["Inactive", "Active"],
            y=["Inactive", "Active"],
            text_auto=True,
            title="Random Forest",
            color_continuous_scale="Greens"
        )
        fig_cm2 = style_plot(fig_cm2)
        st.plotly_chart(fig_cm2, use_container_width=True)

    with cm_c3:
        fig_cm3 = px.imshow(
            [[23, 15], [3, 3]],
            labels=dict(x="Predicted", y="Actual", color="Count"),
            x=["Inactive", "Active"],
            y=["Inactive", "Active"],
            text_auto=True,
            title="Quantum SVM",
            color_continuous_scale="Purples"
        )
        fig_cm3 = style_plot(fig_cm3)
        st.plotly_chart(fig_cm3, use_container_width=True)

    st.markdown(f"""
    <div class="custom-card" style="border-left: 4px solid {accent_blue};">
        <b>Architecture Insight:</b> Classical SVM leverages full 2048-bit Morgan fingerprints. QSVM projects features onto a 4-qubit parameterized ZZ-entanglement state space (16-D Hilbert space), capturing non-linear quantum kernel correlations.
    </div>
    """, unsafe_allow_html=True)


# =========================================================================
# TAB 4: Table-RAG Discovery Assistant
# =========================================================================
with tab4:
    st.subheader("Table-RAG Assistant")

    rag_df = rag_engine.get_table_df()
    st.caption(f"Status: {len(rag_df)} records indexed in memory.")

    col_q1, col_q2 = st.columns([2, 1])

    with col_q1:
        query_input = st.text_input(
            "Exploratory Query:",
            value="Show high confidence active cancer candidates complying with Lipinski rules"
        )
        exec_rag_btn = st.button("🔍 Run Synthesis", type="primary")

    with col_q2:
        st.markdown("**Presets:**")
        p_q1 = st.button("🎯 Top Active Candidates")
        p_q2 = st.button("⚖️ Lipinski Compliant")
        p_q3 = st.button("⚛️ QSVM Divergence Cases")

        if p_q1:
            query_input = "Show top active cancer candidates with high confidence"
            exec_rag_btn = True
        elif p_q2:
            query_input = "Which molecules comply with Lipinski Rule of 5?"
            exec_rag_btn = True
        elif p_q3:
            query_input = "Find cases where QSVM diverged from Classical SVM"
            exec_rag_btn = True

    if exec_rag_btn:
        with st.spinner("Retrieving tabular evidence..."):
            rag_output = rag_engine.query_rag(query_input)

        st.markdown("---")
        st.markdown(rag_output["summary"])

        retrieved_list = rag_output["retrieved_records"]
        if retrieved_list:
            ret_df = pd.DataFrame(retrieved_list)
            cols_to_show = ["compound_id", "compound_name", "consensus", "svm_pred", "svm_conf", "qsvm_pred", "qsvm_conf", "molecular_weight", "alogp", "is_druglike"]
            avail_cols = [c for c in cols_to_show if c in ret_df.columns]
            st.dataframe(ret_df[avail_cols], use_container_width=True)

            ret_csv = ret_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Export Cohort to CSV",
                data=ret_csv,
                file_name="table_rag_retrieved_cohort.csv",
                mime="text/csv"
            )


# =========================================================================
# TAB 5: ChEMBL Dataset Explorer
# =========================================================================
with tab5:
    st.subheader("ChEMBL Dataset Explorer")

    clean_df = model_mgr.dataset_df
    if clean_df is not None:
        c_d1, c_d2, c_d3, c_d4 = st.columns(4)
        with c_d1:
            st.metric("Total Records", len(clean_df))
        with c_d2:
            st.metric("Active Oncology", int((clean_df["clinical_label"] == 1).sum()))
        with c_d3:
            st.metric("Controls", int((clean_df["clinical_label"] == 0).sum()))
        with c_d4:
            st.metric("Morgan Fingerprints", "2048-bit")

        fig_chembl = px.scatter(
            clean_df,
            x="Molecular Weight",
            y="AlogP",
            color="clinical_label",
            hover_name="Compound ChEMBL ID",
            hover_data=["Name", "Targets", "Bioactivities", "Max Phase"],
            color_discrete_map={1: "#16A34A", 0: "#0284C7"},
            labels={"clinical_label": "Cancer Activity"},
            title="Chemical Space (MW vs AlogP)"
        )
        fig_chembl = style_plot(fig_chembl)
        st.plotly_chart(fig_chembl, use_container_width=True)

        search_kw = st.text_input("Filter by ID or Name:", "")
        filtered_view = clean_df.copy()
        if search_kw:
            filtered_view = filtered_view[
                filtered_view["Compound ChEMBL ID"].str.contains(search_kw, case=False, na=False) |
                filtered_view["Name"].astype(str).str.contains(search_kw, case=False, na=False)
            ]

        st.dataframe(
            filtered_view[["Compound ChEMBL ID", "Name", "Max Phase", "Molecular Weight", "AlogP", "Polar Surface Area", "clinical_label", "smiles"]],
            use_container_width=True
        )


# =========================================================================
# TAB 6: REST API Gateway
# =========================================================================
with tab6:
    st.subheader("REST API Endpoints")

    st.markdown("""
    | Method | Endpoint | Description |
    | :--- | :--- | :--- |
    | `GET` | `/` | API status and health check |
    | `POST` | `/api/predict` | Single compound SMILES screening |
    | `POST` | `/api/batch-predict` | High-throughput batch molecular screening |
    | `GET` | `/api/models` | Benchmark evaluation metrics |
    | `POST` | `/api/rag/query` | Table-RAG exploratory analysis |
    | `POST` | `/api/export/pdf` | PDF report export |
    """)

    col_code1, col_code2 = st.columns(2)
    with col_code1:
        st.markdown("**Python Client:**")
        st.code("""
import requests

res = requests.post("http://127.0.0.1:8000/api/predict", json={
    "smiles": "CC1=CC2=C(C=C1C(=C)C3=CC=C(C=C3)C(=O)O)C(C)(C)CCC2(C)C",
    "compound_name": "Bexarotene",
    "model": "all"
})
print(res.json()["consensus"])
""", language="python")

    with col_code2:
        st.markdown("**cURL Request:**")
        st.code("""
curl -X POST "http://127.0.0.1:8000/api/predict" \\
     -H "Content-Type: application/json" \\
     -d '{"smiles": "CC1=CC2=C(C=C1C(=C)C3=CC=C(C=C3)C(=O)O)C(C)(C)CCC2(C)C", "model": "all"}'
""", language="bash")


# ----------------- Footer ----------------- #
st.markdown("---")
st.markdown(
    f"<div style='text-align: center; color: {text_muted}; font-size: 12.5px; padding: 12px 0;'>"
    "Quantum Cancer Therapeutics Discovery Platform"
    "</div>",
    unsafe_allow_html=True
)

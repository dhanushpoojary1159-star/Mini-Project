"""
Quantum Cancer Therapeutics Discovery - PDF Report Generator
Generates lab-ready computational bioactivity and drug-likeness screening reports.
Includes:
- Laboratory screening header with compound, report ID/timestamp, and ChEMBL/PubChem IDs
- Compound details & 2D chemical structure image
- Multi-model predictions (SVM, RF, QSVM) & confidence comparison
- 2x2 diagnostic visual analytics grid (Confidence, Drug-Likeness Radar, FP Density, Ring Architecture)
"""

import io
import uuid
from datetime import datetime
from typing import Dict, Any, List, Optional
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, KeepTogether, HRFlowable
)
from reportlab.lib.units import inch
from PIL import Image

from core.chemistry import (
    generate_2d_structure_image_bytes,
    validate_smiles,
    get_molecular_properties,
    compute_normalized_lipinski_radar_data,
    generate_morgan_fingerprint,
    compute_fingerprint_activation_summary,
)


def generate_static_confidence_chart_png(predictions: Dict[str, Any], width: float = 3.5, height: float = 2.0) -> bytes:
    """Renders a static PNG of the Model Confidence & Consensus Chart using Matplotlib for ReportLab embedding."""
    models = ["Classical SVM", "Random Forest", "QSVM (Quantum)"]
    keys = ["svm", "rf", "qsvm"]
    p_act = [predictions.get(k, {}).get("p_active", 0.0) * 100 for k in keys]
    p_inact = [predictions.get(k, {}).get("p_inactive", 0.0) * 100 for k in keys]

    x = np.arange(len(models))
    bar_width = 0.32

    fig, ax = plt.subplots(figsize=(width, height), dpi=140)
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#F8FAFC')

    bars1 = ax.bar(x - bar_width/2, p_act, bar_width, label='Active Prob.', color='#10B981', edgecolor='#059669', linewidth=0.8)
    bars2 = ax.bar(x + bar_width/2, p_inact, bar_width, label='Inactive Prob.', color='#EF4444', edgecolor='#DC2626', linewidth=0.8)

    ax.axhline(50, color='#64748B', linestyle='--', linewidth=0.8, label='Threshold (50%)')
    ax.set_ylabel('Probability (%)', fontsize=7.5, color='#0F172A')
    ax.set_title('Model Confidence & Consensus', fontsize=8.5, fontweight='bold', color='#0F172A', pad=5)
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=7)
    ax.set_ylim(0, 115)
    ax.tick_params(colors='#334155', labelsize=7)
    ax.legend(fontsize=6.5, loc='upper right', framealpha=0.9)
    ax.grid(axis='y', linestyle=':', alpha=0.5, color='#CBD5E1')

    for bar in bars1:
        h = bar.get_height()
        ax.annotate(f'{h:.0f}%', (bar.get_x() + bar.get_width() / 2, h), ha='center', va='bottom', fontsize=6, color='#047857', xytext=(0, 1), textcoords='offset points')
    for bar in bars2:
        h = bar.get_height()
        ax.annotate(f'{h:.0f}%', (bar.get_x() + bar.get_width() / 2, h), ha='center', va='bottom', fontsize=6, color='#B91C1C', xytext=(0, 1), textcoords='offset points')

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=140)
    plt.close(fig)
    return buf.getvalue()


def generate_static_radar_chart_png(properties: Dict[str, Any], compound_name: str = "Candidate", width: float = 3.5, height: float = 2.0) -> bytes:
    """Renders a static PNG of the oral drug-likeness (Lipinski + Veber) Radar Chart using Matplotlib for ReportLab embedding."""
    radar_data = compute_normalized_lipinski_radar_data(properties)
    labels = ["MW (≤500)", "LogP (≤5.0)", "HBD (≤5)", "HBA (≤10)", "TPSA (≤140)", "RotB (≤10)"]
    num_vars = len(labels)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()

    angles += angles[:1]
    values = radar_data["normalized_values"] + radar_data["normalized_values"][:1]
    boundary = [1.0] * (num_vars + 1)

    fig, ax = plt.subplots(figsize=(width, height), subplot_kw=dict(polar=True), dpi=140)
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#F8FAFC')

    ax.plot(angles, boundary, color='#94A3B8', linewidth=1.1, linestyle='--', label='Oral Limit (1.0)')
    ax.fill(angles, boundary, color='#94A3B8', alpha=0.12)

    ax.plot(angles, values, color='#0284C7', linewidth=1.6, label=compound_name[:12])
    ax.fill(angles, values, color='#0284C7', alpha=0.25)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=6.0, color='#0F172A')
    ax.tick_params(axis='x', pad=6)
    max_val = max(1.5, max(radar_data["normalized_values"]) + 0.2)
    ax.set_ylim(0, max_val)
    ax.tick_params(axis='y', labelsize=5.5, colors='#64748B')
    ax.set_title('Oral Drug-Likeness Radar (Lipinski & Veber)', fontsize=8.0, fontweight='bold', color='#0F172A', pad=12)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=6, framealpha=0.9)

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=140)
    plt.close(fig)
    return buf.getvalue()


def generate_static_fp_density_chart_png(fp_summary: Dict[str, Any], width: float = 3.5, height: float = 2.0) -> bytes:
    """Renders a static PNG of Morgan Fingerprint Activation Density (Active vs. Inactive Bits)."""
    active_bits = int(fp_summary.get("active_bits", 0))
    inactive_bits = int(fp_summary.get("inactive_bits", 0))
    total_bits = int(fp_summary.get("total_bits", active_bits + inactive_bits or 2048))
    density_pct = float(fp_summary.get("bit_density_pct", (active_bits / max(1, total_bits)) * 100.0))

    categories = ["Active Bits (1s)", "Inactive Bits (0s)"]
    counts = [active_bits, inactive_bits]
    bar_colors = ["#0284C7", "#CBD5E1"]
    edge_colors = ["#0369A1", "#94A3B8"]

    fig, ax = plt.subplots(figsize=(width, height), dpi=140)
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#F8FAFC')

    x = np.arange(len(categories))
    bars = ax.bar(x, counts, width=0.45, color=bar_colors, edgecolor=edge_colors, linewidth=0.8)

    ax.set_ylabel('Bit Count', fontsize=7.5, color='#0F172A')
    ax.set_title(
        f'Morgan FP Activation Density ({density_pct:.2f}% Active)',
        fontsize=8.2, fontweight='bold', color='#0F172A', pad=6
    )
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=7.0, color='#0F172A')
    ax.set_ylim(0, max(counts + [100]) * 1.18)
    ax.tick_params(colors='#334155', labelsize=7)
    ax.grid(axis='y', linestyle=':', alpha=0.5, color='#CBD5E1')

    for bar, cnt in zip(bars, counts):
        pct = (cnt / max(1, total_bits)) * 100.0
        ax.annotate(
            f'{cnt:,} ({pct:.1f}%)',
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha='center', va='bottom', fontsize=6.5, fontweight='bold', color='#0F172A',
            xytext=(0, 2), textcoords='offset points'
        )

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=140)
    plt.close(fig)
    return buf.getvalue()


def generate_static_ring_architecture_chart_png(fp_summary: Dict[str, Any], width: float = 3.5, height: float = 2.0) -> bytes:
    """Renders a static PNG of Molecular Ring Architecture Breakdown."""
    labels = ["Total", "Aromatic", "Aliphatic", "Saturated", "Carbocyclic", "Heterocyclic"]
    counts = [
        int(fp_summary.get("total_rings", 0)),
        int(fp_summary.get("aromatic_rings", 0)),
        int(fp_summary.get("aliphatic_rings", 0)),
        int(fp_summary.get("saturated_rings", 0)),
        int(fp_summary.get("carbocyclic_rings", fp_summary.get("aromatic_carbocycles", 0))),
        int(fp_summary.get("heterocyclic_rings", fp_summary.get("aromatic_heterocycles", 0))),
    ]
    bar_colors = ["#0F172A", "#8B5CF6", "#0EA5E9", "#10B981", "#F59E0B", "#EC4899"]

    fig, ax = plt.subplots(figsize=(width, height), dpi=140)
    fig.patch.set_facecolor('#FFFFFF')
    ax.set_facecolor('#F8FAFC')

    x = np.arange(len(labels))
    bars = ax.bar(x, counts, width=0.55, color=bar_colors, edgecolor='#334155', linewidth=0.6)

    ax.set_ylabel('Ring Count', fontsize=7.5, color='#0F172A')
    ax.set_title('Molecular Ring Architecture Breakdown', fontsize=8.2, fontweight='bold', color='#0F172A', pad=6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.2, rotation=18, ha='right', color='#0F172A')
    ax.set_ylim(0, max(counts + [2]) + 1.5)
    ax.tick_params(axis='y', colors='#334155', labelsize=7)
    ax.grid(axis='y', linestyle=':', alpha=0.5, color='#CBD5E1')

    for bar, cnt in zip(bars, counts):
        ax.annotate(
            f'{cnt}',
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha='center', va='bottom', fontsize=6.5, fontweight='bold', color='#0F172A',
            xytext=(0, 2), textcoords='offset points'
        )

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=140)
    plt.close(fig)
    return buf.getvalue()


def generate_cancer_discovery_pdf(
    smiles: str,
    compound_name: str,
    properties: Dict[str, Any],
    predictions: Dict[str, Any],
    rag_summary: Optional[str] = None,
    history_records: Optional[List[Dict[str, Any]]] = None,
    in_domain: bool = True,
    max_similarity: Optional[float] = None,
    external_intel: Optional[Dict[str, Any]] = None,
    fp_summary: Optional[Dict[str, Any]] = None,
    **kwargs
) -> bytes:
    """
    Builds a professional PDF report and returns its raw bytes.
    """
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36
    )

    styles = getSampleStyleSheet()

    # Custom typography
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=15,
        leading=18,
        textColor=colors.HexColor('#1E293B'),
        alignment=1  # Center
    )
    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=11,
        leading=14,
        textColor=colors.HexColor('#0284C7'),
        alignment=1
    )
    meta_style = ParagraphStyle(
        'DocMeta',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor('#64748B'),
        alignment=1
    )
    h2_style = ParagraphStyle(
        'DocH2',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=11,
        leading=14,
        textColor=colors.HexColor('#0F172A'),
        spaceBefore=8,
        spaceAfter=4
    )
    body_style = ParagraphStyle(
        'DocBody',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=12,
        textColor=colors.HexColor('#334155')
    )
    body_bold = ParagraphStyle(
        'DocBodyBold',
        parent=body_style,
        fontName='Helvetica-Bold'
    )
    code_style = ParagraphStyle(
        'DocCode',
        parent=body_style,
        fontName='Courier',
        fontSize=8,
        leading=10,
        textColor=colors.HexColor('#0369A1')
    )

    elements = []

    # 1. Professional Laboratory Header Banner
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    report_id = f"SCR-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
    ext_id_tokens = []
    if external_intel and external_intel.get("found"):
        if external_intel.get("chembl_id"):
            ext_id_tokens.append(str(external_intel["chembl_id"]))
        if external_intel.get("pubchem_cid"):
            ext_id_tokens.append(f"PubChem CID {external_intel['pubchem_cid']}")
    ext_id_label = " / ".join(ext_id_tokens) if ext_id_tokens else "Unindexed / Custom Structure"

    elements.append(Paragraph("Computational Bioactivity & Drug-Likeness Screening Report", title_style))
    elements.append(Spacer(1, 3))
    elements.append(Paragraph(
        f"<b>Compound:</b> {compound_name or 'Custom Candidate'} &nbsp;|&nbsp; "
        f"<b>Report ID:</b> {report_id} &nbsp;|&nbsp; "
        f"<b>Timestamp:</b> {now_str}<br/>"
        f"<b>Registry Identifier:</b> {ext_id_label}",
        meta_style
    ))
    elements.append(Spacer(1, 8))
    elements.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#0284C7'), spaceBefore=2, spaceAfter=8))

    # 2. Overall Cancer Verdict Box
    active_count = sum(1 for m in ["svm", "rf", "qsvm"] if predictions.get(m, {}).get("prediction") == "Active")
    total_m = sum(1 for m in ["svm", "rf", "qsvm"] if m in predictions)
    is_active = (active_count >= 2 or (total_m == 1 and active_count == 1))
    verdict_title = "OVERALL RESULT: ACTIVE AGAINST CANCER" if is_active else "OVERALL RESULT: INACTIVE AGAINST CANCER"
    verdict_bg = colors.HexColor('#DCFCE7') if is_active else colors.HexColor('#FEE2E2')
    verdict_border = colors.HexColor('#16A34A') if is_active else colors.HexColor('#DC2626')
    verdict_text_color = '#166534' if is_active else '#991B1B'

    verdict_p = Paragraph(
        f"<font size='13' color='{verdict_text_color}'><b>{verdict_title}</b></font><br/>"
        f"<font size='9' color='#334155'>Based on computational machine learning and quantum kernel models, "
        f"<b>{compound_name}</b> is predicted to be <b>{'ACTIVE' if is_active else 'INACTIVE'}</b> against cancer.</font>",
        styles['Normal']
    )
    verdict_box = Table([[verdict_p]], colWidths=[7.3 * inch])
    verdict_box.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), verdict_bg),
        ('BOX', (0, 0), (-1, -1), 1.5, verdict_border),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('LEFTPADDING', (0, 0), (-1, -1), 12),
        ('RIGHTPADDING', (0, 0), (-1, -1), 12),
    ]))
    elements.append(verdict_box)
    elements.append(Spacer(1, 6))

    if not in_domain:
        sim_note = f" (Max Structural Similarity: {max_similarity:.4f} &lt; 0.35)" if max_similarity is not None else ""
        warn_p = Paragraph(
            f"<font size='8.5' color='#92400E'><b>Out-of-Domain Scaffold Notice{sim_note}:</b> "
            "This compound has low structural similarity to the trained ChEMBL target space; "
            "computational prediction carries elevated false-negative risk and experimental validation is recommended.</font>",
            styles['Normal']
        )
        warn_box = Table([[warn_p]], colWidths=[7.3 * inch])
        warn_box.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#FFFBEB')),
            ('BOX', (0, 0), (-1, -1), 1.0, colors.HexColor('#F59E0B')),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('LEFTPADDING', (0, 0), (-1, -1), 10),
            ('RIGHTPADDING', (0, 0), (-1, -1), 10),
        ]))
        elements.append(warn_box)
        elements.append(Spacer(1, 6))

    # 3. Compound Specification Section
    elements.append(Paragraph("1. Molecule Identification & 2D Chemical Structure", h2_style))

    # Generate 2D image
    img_flowable = None
    try:
        ok, canon_smi, mol = validate_smiles(smiles)
        if ok and mol:
            img_bytes = generate_2d_structure_image_bytes(mol, width=280, height=220)
            img_buf = io.BytesIO(img_bytes)
            img_flowable = RLImage(img_buf, width=2.4 * inch, height=1.9 * inch)
    except Exception:
        img_flowable = Paragraph("[Structure diagram preview unavailable]", body_style)

    # Properties table
    druglike_str = "Yes (Drug-like)" if properties.get("is_druglike", True) else "No (Violations > 1)"
    prop_data = [
        [Paragraph("<b>Compound Name:</b>", body_style), Paragraph(compound_name or "Custom Molecule", body_style)],
        [Paragraph("<b>SMILES String:</b>", body_style), Paragraph(smiles[:60] + ("..." if len(smiles) > 60 else ""), code_style)],
        [Paragraph("<b>Molecular Weight:</b>", body_style), Paragraph(f"{properties.get('molecular_weight', 'N/A')} g/mol", body_style)],
        [Paragraph("<b>AlogP (Lipophilicity):</b>", body_style), Paragraph(f"{properties.get('alogp', 'N/A')}", body_style)],
        [Paragraph("<b>Polar Surface Area (TPSA):</b>", body_style), Paragraph(f"{properties.get('polar_surface_area', 'N/A')} Å²", body_style)],
        [Paragraph("<b>Rotatable Bonds:</b>", body_style), Paragraph(f"{properties.get('rotatable_bonds', 0)}", body_style)],
        [Paragraph("<b>H-Bond Donors / Acceptors:</b>", body_style), Paragraph(f"{properties.get('hbd', 0)} / {properties.get('hba', 0)}", body_style)],
        [Paragraph("<b>Lipinski Ro5 Compliance:</b>", body_style), Paragraph(f"<b>{druglike_str}</b> ({properties.get('ro5_violations', 0)} violations)", body_style)]
    ]
    if external_intel and external_intel.get("found"):
        ext_id_parts = []
        if external_intel.get("chembl_id"):
            ext_id_parts.append(external_intel["chembl_id"])
        if external_intel.get("pubchem_cid"):
            ext_id_parts.append(f"PubChem CID {external_intel['pubchem_cid']}")
        ext_id_str = " | ".join(ext_id_parts) or "Indexed"
        prop_data.append([Paragraph("<b>External Registry ID:</b>", body_style), Paragraph(ext_id_str, body_style)])
        if external_intel.get("official_name"):
            prop_data.append([Paragraph("<b>Official Name:</b>", body_style), Paragraph(str(external_intel["official_name"])[:50], body_style)])
        prop_data.append([Paragraph("<b>Clinical Phase:</b>", body_style), Paragraph(str(external_intel.get("clinical_phase_label", "N/A")), body_style)])
        if external_intel.get("bioactivity_count") is not None:
            prop_data.append([Paragraph("<b>ChEMBL Bioactivities:</b>", body_style), Paragraph(f"{external_intel['bioactivity_count']:,} records", body_style)])
    prop_table = Table(prop_data, colWidths=[2.0 * inch, 2.7 * inch])
    prop_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F8FAFC')),
        ('BOX', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
        ('TOPPADDING', (0, 0), (-1, -1), 3),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3),
    ]))

    # Compound side-by-side with 2D structure
    top_layout = Table([[prop_table, img_flowable]], colWidths=[4.8 * inch, 2.5 * inch])
    top_layout.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('LEFTPADDING', (0, 0), (-1, -1), 0),
        ('RIGHTPADDING', (0, 0), (-1, -1), 0),
    ]))
    elements.append(top_layout)
    elements.append(Spacer(1, 8))

    # 3. Model Inference Results Table
    elements.append(Paragraph("2. Multi-Model Cancer Activity Predictions & Confidence", h2_style))
    pred_rows = [
        [
            Paragraph("<b>Model Architecture</b>", body_bold),
            Paragraph("<b>Predicted Class</b>", body_bold),
            Paragraph("<b>Active Conf. (%)</b>", body_bold),
            Paragraph("<b>Decision Margin</b>", body_bold),
            Paragraph("<b>Inference Time</b>", body_bold)
        ]
    ]

    for m_key in ["svm", "rf", "qsvm"]:
        res = predictions.get(m_key, {})
        if not res:
            continue
        pred_label = res.get("prediction", "N/A")
        pred_color = colors.HexColor('#16A34A') if pred_label == "Active" else colors.HexColor('#DC2626')
        margin_val = res.get("decision_margin", 0.0)
        time_val = res.get("inference_time_ms", 0.0)
        
        pred_rows.append([
            Paragraph(f"<b>{res.get('short_name', m_key.upper())}</b>", body_style),
            Paragraph(f"<font color='{pred_color.hexval()}'><b>{pred_label.upper()}</b></font>", body_bold),
            Paragraph(f"{res.get('p_active', 0.0) * 100:.1f}%", body_style),
            Paragraph(f"{margin_val:+.3f}", body_style),
            Paragraph(f"{time_val:.1f} ms", body_style)
        ])

    pred_table = Table(pred_rows, colWidths=[2.1 * inch, 1.3 * inch, 1.3 * inch, 1.3 * inch, 1.3 * inch])
    pred_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0F172A')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#F8FAFC')]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('ALIGN', (1, 0), (-1, -1), 'CENTER'),
    ]))
    elements.append(pred_table)
    elements.append(Spacer(1, 8))

    # 3. Post-Prediction Visual Analytics (2x2 Diagnostic Grid)
    elements.append(Paragraph("3. Post-Prediction Visual Analytics", h2_style))
    try:
        if fp_summary is None:
            ok_fp, _, mol_fp = validate_smiles(smiles)
            if ok_fp and mol_fp is not None:
                fp_vec = generate_morgan_fingerprint(mol_fp)
                fp_summary = compute_fingerprint_activation_summary(mol_fp, fp_vec)
            else:
                fp_summary = {}

        conf_png = generate_static_confidence_chart_png(predictions, width=3.5, height=2.0)
        radar_png = generate_static_radar_chart_png(properties, compound_name=compound_name, width=3.5, height=2.1)
        fp_png = generate_static_fp_density_chart_png(fp_summary, width=3.5, height=2.0)
        ring_png = generate_static_ring_architecture_chart_png(fp_summary, width=3.5, height=2.0)

        conf_rl_img = RLImage(io.BytesIO(conf_png), width=3.5 * inch, height=2.0 * inch)
        radar_rl_img = RLImage(io.BytesIO(radar_png), width=3.5 * inch, height=2.1 * inch)
        fp_rl_img = RLImage(io.BytesIO(fp_png), width=3.5 * inch, height=2.0 * inch)
        ring_rl_img = RLImage(io.BytesIO(ring_png), width=3.5 * inch, height=2.0 * inch)

        charts_table = Table(
            [
                [conf_rl_img, radar_rl_img],
                [fp_rl_img, ring_rl_img],
            ],
            colWidths=[3.65 * inch, 3.65 * inch]
        )
        charts_table.setStyle(TableStyle([
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('LEFTPADDING', (0, 0), (-1, -1), 0),
            ('RIGHTPADDING', (0, 0), (-1, -1), 0),
            ('TOPPADDING', (0, 0), (-1, -1), 4),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ]))
        elements.append(charts_table)
        elements.append(Spacer(1, 6))
    except Exception as e:
        print(f"[PDFGenerator] Warning: Chart rendering skipped: {e}")

    doc.build(elements)
    return buf.getvalue()

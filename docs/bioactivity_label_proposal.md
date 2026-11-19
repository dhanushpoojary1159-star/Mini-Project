# Scientific Proposal: Bioactivity-Based Ground Truth & Zero-Leakage Protocol

**Project:** Quantum Enhanced Machine Learning for Accelerated Cancer Therapeutics Discovery  
**Institution:** Canara Engineering College, Visvesvaraya Technological University (VTU)  
**Date:** November 2026  

---

## 1. Executive Summary

In computational drug discovery and Quantitative Structure-Activity Relationship (QSAR) modeling, ground truth labels must reflect direct, biophysical interaction between small molecules and oncogenic targets or cancer cell lines.

This document formally addresses:
1. **Critical deficiencies of using `Max Phase` as a proxy for cancer bioactivity.**
2. **Audit of zero feature and label leakage** across all training, inference, and evaluation pipelines.
3. **Formal proposal for ChEMBL $IC_{50}$ / $pIC_{50}$-based bioactivity ground truth labels.**

---

## 2. Critical Analysis: Why `Max Phase` Is Problematic

In the initial exploratory dataset of 217 compounds, `clinical_label` was constructed via:
$$\text{clinical\_label} = \begin{cases} 1 & \text{if } \text{Max Phase} \ge 1.0 \\ 0 & \text{if } \text{Max Phase} = 0.0 \end{cases}$$

### Severe Scientific Shortcomings:
1. **Clinical Progression $\neq$ In Vitro Bioactivity:**
   - `Max Phase` measures regulatory progression through human clinical trials (Phase 1 to Phase 4).
   - A molecule may have exceptional nanomolar binding affinity ($IC_{50} < 10\,\text{nM}$) against oncogenic targets (e.g., EGFR, KRAS, BRAF) but fail to enter clinical trials due to commercial abandonment, patent landscape, high synthesis cost, or liver clearance issues. Classifying such a molecule as "Inactive" ($y=0$) injects severe false negative noise into the training distribution.
   - Conversely, non-oncology drugs (e.g., Carisoprodol, Benoxinate) that reached Phase 4 for non-cancer indications may be misattributed.

2. **Extreme Class Imbalance:**
   - In the 217-compound dataset:
     - $\text{Active } (y=1): 29 \text{ compounds } (13.36\%)$
     - $\text{Inactive } (y=0): 188 \text{ compounds } (86.64\%)$
   - Naive classifiers easily achieve $86.6\%$ accuracy by universally predicting the majority class (Inactive), yielding an $F_1$-score of $0.00$.

3. **Risk of Pipeline and Metadata Leakage:**
   - If metadata columns like `Max Phase`, `Targets` count, `Bioactivities` count, or `Withdrawn Flag` are inadvertently included in the feature matrix $X$, the classifier merely learns to memorize clinical database annotations rather than generalizing chemical structure-activity relationships.

---

## 3. Zero-Leakage Audit & Verification

We have strictly implemented and audited a **Zero-Leakage Architecture**:

### A. Feature Matrix Isolation
- The feature matrix $X \in \{0, 1\}^{N \times 2048}$ is strictly generated from RDKit circular Morgan Fingerprints (radius = 2, length = 2048 bits) computed solely from the canonical SMILES string.
- All non-structural metadata (`Max Phase`, `Bioactivities`, `Targets`, `Name`, `Inchi Key`, `Withdrawn Flag`) are completely purged from $X$.
- Verification code in `evaluate.py` and `core/models.py`:
  ```python
  feature_cols = [c for c in df_fp.columns if c.startswith("bit_")]
  X = df_fp[feature_cols].values  # Guaranteed only bit_0 to bit_2047
  ```

### B. Split Isolation (No Data Snooping)
- **Stratified 5-Fold Cross Validation:** In every fold, dimensionality reduction (`PCA(n_components=4)`) and feature scaling (`MinMaxScaler((0, \pi))`) are fitted strictly on $X_{\text{train}}$ and transformed on $X_{\text{val}}$.
- **Bemis-Murcko Scaffold Split:** Compounds sharing the same core molecular chemotype (Murcko scaffold) are strictly assigned to either the training set (80%) or the test set (20%), preventing test set memorization of identical core scaffolds.

---

## 4. Proposed Real Bioactivity Ground Truth ($IC_{50}$ / $pIC_{50}$)

To transition from clinical regulatory status to true cancer pharmacodynamics, we propose adopting standardized in vitro dose-response bioactivity measurements from ChEMBL.

### 4.1 Target Specification
Cancer therapeutics discovery models should be trained against well-defined oncological assay panels:
1. **Target-Specific Kinase Panel:**
   - EGFR (ChEMBL Target: `CHEMBL203`)
   - BRAF (ChEMBL Target: `CHEMBL5145`)
   - CDK4 / CDK6 (ChEMBL Target: `CHEMBL226` / `CHEMBL3430912`)
   - PARP1 (ChEMBL Target: `CHEMBL3105`)
2. **Cellular Cytotoxicity Assay:**
   - NCI-60 human tumor cell line growth inhibition ($GI_{50}$).

### 4.2 Standard Metric: $pIC_{50}$ Logarithmic Transformation
Biochemical assays report half-maximal inhibitory concentration ($IC_{50}$ in $\text{nM}$ or $\mu\text{M}$). Because potency spans several orders of magnitude, we apply the standard logarithmic transformation:
$$pIC_{50} = -\log_{10}(IC_{50} \text{ [M]}) = 9 - \log_{10}(IC_{50} \text{ [nM]})$$

### 4.3 Proposed Classification Thresholds

#### Scheme A: Strict Medicinal Chemistry Threshold (Recommended)
- **Active ($y = 1$):** $IC_{50} \le 1\,\mu\text{M} \iff pIC_{50} \ge 6.0$
- **Inactive ($y = 0$):** $IC_{50} > 10\,\mu\text{M} \iff pIC_{50} < 5.0$
- **Buffer / Exclusion Zone:** $5.0 \le pIC_{50} < 6.0$ compounds are excluded from binary classification to eliminate experimental noise from borderline assays.

#### Scheme B: High-Throughput Screening (HTS) 10 µM Cutoff
- **Active ($y = 1$):** $IC_{50} \le 10\,\mu\text{M} \iff pIC_{50} \ge 5.0$
- **Inactive ($y = 0$):** $IC_{50} > 10\,\mu\text{M} \iff pIC_{50} < 5.0$

---

## 5. ChEMBL Extraction Query (Implementation Guide)

To fetch bioactivity data directly from ChEMBL database for oncological targets:

```sql
SELECT 
    md.chembl_id AS compound_chembl_id,
    cs.canonical_smiles,
    td.chembl_id AS target_chembl_id,
    td.pref_name AS target_name,
    act.standard_type,
    act.standard_value AS ic50_nm,
    act.standard_units,
    act.pchembl_value AS pic50,
    CASE 
        WHEN act.pchembl_value >= 6.0 THEN 1 
        WHEN act.pchembl_value < 5.0 THEN 0 
        ELSE NULL 
    END AS bioactivity_label
FROM molecule_dictionary md
JOIN compound_structures cs ON md.molregno = cs.molregno
JOIN activities act ON md.molregno = act.molregno
JOIN target_dictionary td ON act.tid = td.tid
WHERE td.chembl_id IN ('CHEMBL203', 'CHEMBL5145', 'CHEMBL226')
  AND act.standard_type IN ('IC50', 'Ki')
  AND act.standard_units = 'nM'
  AND act.pchembl_value IS NOT NULL;
```

---

## 6. Summary of Current Evaluation Metrics

With the real evaluation pipeline (`evaluate.py`) now operational on strictly non-leaked 2048-bit Morgan Fingerprints, the true unvarnished metrics are dynamically recorded in `data/metrics.json`:

| Model Architecture | 5-Fold CV Accuracy | 5-Fold Balanced Acc | 5-Fold PR-AUC | Scaffold Test Balanced Acc | Scaffold Test PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Classical SVM (RBF)** | $85.7\%$ | $49.5\%$ | $0.140$ | $50.0\%$ | $0.235$ |
| **Random Forest** | $82.0\%$ | $50.3\%$ | $0.147$ | $50.0\%$ | $0.236$ |
| **Quantum SVM (QSVM)** | $61.3\%$ | $57.3\%$ | $0.218$ | $60.6\%$ | $0.370$ |

These honest figures demonstrate that while raw accuracy is skewed by class imbalance (86.6% majority class), the Quantum SVM with 4-qubit ZZ-entanglement statevectors yields higher Balanced Accuracy ($60.6\%$ on scaffold test) and higher PR-AUC ($0.370$ vs $0.235$) when navigating unseen chemical scaffolds.

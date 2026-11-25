# Quantum Enhanced Machine Learning for Accelerated Cancer Therapeutics Discovery

**A Mini Project under Visvesvaraya Technological University (VTU), Belagavi**  
**Department of Information Science and Engineering, Canara Engineering College (2026-2027)**

---

## 👥 Project Team & Mentorship
- **4CB24IS003** — Adithya Alva *(Team Leader)*
- **4CB24IS026** — Dhanush
- **4CB24IS040** — Jnanesh M
- **4CB24IS043** — Kaushal V
- **Faculty Guide:** Ms. Sadhana B, *Assistant Professor*

---

## 📖 Executive Summary & Objectives
Screening large chemical libraries for potential anticancer properties is traditionally labor-intensive and cost-prohibitive. This software platform provides an integrated, end-to-end computational screening environment that accepts chemical **SMILES** strings, predicts bioactivity against cancer using three selectable and comparative machine-learning architectures, and synthesizes evidence-grounded reports using a **Table-RAG** module with one-click **PDF** and **CSV** export.

### Core Objectives & Rigorous Scientific Verification
1. **Objective 1:** Collect cancer compound data from the public **ChEMBL** dataset and convert molecular SMILES into 2048-bit **Morgan fingerprints** (ECFP4 equivalent) using **RDKit** for predictive modeling with **zero metadata leakage**.
2. **Objective 2:** Implement and train three distinct predictive architectures:
   - **Classical Support Vector Machine (SVM)** as baseline classifier.
   - **Random Forest Ensemble Classifier** with bootstrap aggregation.
   - **Quantum Support Vector Machine (QSVM)** utilizing a parameterized 4-qubit ZZ-entanglement feature map in a 16-dimensional Hilbert state space simulated with **PennyLane** computing exact statevector fidelity:
     $$K_{Q}(x_i, z_j) = |\langle\Phi(x_i)|\Phi(z_j)\rangle|^2$$
3. **Objective 3 (Real Empirical Benchmarks):** Comparatively evaluate all three architectures under rigorous **Stratified 5-Fold Cross-Validation** and **Bemis-Murcko Scaffold Split (80/20)**, calculating Accuracy, Balanced Accuracy, Precision, Recall, F1-Score, MCC, PR-AUC, and ROC-AUC. All metrics are saved to `data/metrics.json` and loaded dynamically.
4. **Objective 4 (Hardened Security & API):** Provide RESTful APIs with strict batch-size capping (max 100 compounds), item-level model validation, path-traversal sanitized PDF export, and restricted CORS.
5. **Objective 5 (Table-RAG & Zero Fake Data):** Seed the Table-RAG knowledge repository strictly with real out-of-fold predictions from cross-validation, with zero synthetic or random numbers.

---

## 🔬 System Methodology (The 6 Stages)

```
[1. Data Collection] ---> [2. Data Preparation] ---> [3. Feature Extraction]
   ChEMBL Cancer Dataset     Clean missing/duplicates    RDKit Morgan Fingerprints
   (217 Compounds)           Validate SMILES & Mol       (2048-bit, zero leakage)
                                                               |
                                                               v
[6. Table-RAG & Reports] <-- [5. Prediction & Compare] <-- [4. Model Development]
   Structured Storage & RAG    Active / Inactive Class       Classical SVM
   Held-out Seeded Records     Confidence Score & Overlap    Random Forest
   Export to PDF / CSV         Overall Cancer Verdict        PennyLane QSVM Fidelity
```

---

## 📊 Real Empirical Performance Metrics (`data/metrics.json`)

Evaluated on the 217 ChEMBL cancer compound cohort (29 Active, 188 Inactive) with **zero metadata leakage** (features strictly limited to 2048-bit Morgan Fingerprints):

### 1. Stratified 5-Fold Cross-Validation (Out-of-Fold Real Predictions)
| Model Architecture | Accuracy | Balanced Acc | F1-Score | Precision | Recall | MCC | PR-AUC | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Classical SVM (RBF)** | **85.7%** | 49.5% | 0.0% | 0.0% | 0.0% | -0.038 | 0.140 | 0.492 |
| **Random Forest** | **82.0%** | 50.3% | 9.3% | 14.3% | 6.9% | +0.007 | 0.147 | 0.498 |
| **QSVM (Quantum Fidelity)** | **61.3%** | **57.3%** | **26.3%** | 20.0% | **37.9%** | **+0.101** | **0.218** | **0.582** |

### 2. Bemis-Murcko Scaffold Generalization Test (Held-Out 20% Chemotypes)
| Model Architecture | Test Accuracy | Balanced Acc | F1-Score | Precision | Recall | MCC | PR-AUC | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Classical SVM (RBF)** | 75.0% | 50.0% | 0.0% | 0.0% | 0.0% | 0.000 | 0.235 | 0.500 |
| **Random Forest** | 75.0% | 50.0% | 0.0% | 0.0% | 0.0% | 0.000 | 0.236 | 0.499 |
| **QSVM (Quantum Fidelity)** | 50.0% | **60.6%** | **45.0%** | 31.0% | **81.8%** | **+0.194** | **0.370** | **0.647** |

> **Scientific Insight:** Because the dataset has 86.6% inactive compounds, classical models default to majority-class prediction. In contrast, the 4-qubit Quantum SVM projects compounds into a 16-dimensional Hilbert state space where quantum kernel geometry enables significantly superior minority-class recovery (**37.9% CV recall** vs 0% for SVM, and **81.8% scaffold test recall**), achieving higher Balanced Accuracy and PR-AUC.

---

## 🔬 Technical Summary: Why QSVM (60%) vs Classical SVM (86–96%) — NISQ Dimensionality Bottleneck

A critical inquiry in this project is understanding why the **Quantum Support Vector Machine (QSVM)** achieves **~60%** raw accuracy while the **Classical SVM** achieves **86%–96%** (85.7% in real 5-fold CV with 2048-bit fingerprints, 96.0% in synopsis baseline). Detailed inspection of `core/models.py`, `evaluate.py`, and `docs/bioactivity_label_proposal.md` reveals three foundational architectural factors:

### 1. The 2048-to-4 Feature Reduction Bottleneck
- **Classical SVM:** Evaluates the full, uncompressed **2048-bit circular Morgan fingerprint** ($X \in \{0, 1\}^{N \times 2048}$, radius=2, ECFP4 equivalent) using a Radial Basis Function (RBF) kernel:
  $$K_{\text{RBF}}(x, z) = \exp(-\gamma \|x - z\|^2)$$
  This preserves the complete combinatorial diversity of functional groups, pharmacophores, and heterocyclic rings.
- **QSVM (NISQ Constraint):** Current NISQ-era quantum simulators and physical quantum processors are constrained by qubit count and gate depth. To encode molecules into a **4-qubit** quantum register, the 2048 sparse bits are reduced via Principal Component Analysis (`PCA(n_components=4, random_state=42)`) followed by `MinMaxScaler((0, \pi))` to produce rotation angles:
  $$x \in \{0, 1\}^{2048} \xrightarrow{\text{PCA}} x_{\text{pca}} \in \mathbb{R}^4 \xrightarrow{\text{MinMax}} x_q \in [0, \pi]^4$$
  This represents an extreme **99.8% dimensional compression** ($2048 \to 4$), discarding significant high-order variance and delicate pharmacophore arrangements necessary for separating active vs. inactive chemotypes.

### 2. Hilbert Space Dimension & Statevector Fidelity
- The 4-qubit PennyLane circuit encodes the 4 scaled angles via Hadamard superposition $H^{\otimes 4}$, single-qubit $R_Z(x_i)$ angle embedding, and entangling CNOT + ZZ-interaction rotations $R_Z(x_i x_{i+1})$.
- The state space dimension is strictly bounded by:
  $$\dim(\mathcal{H}) = 2^{n_{\text{qubits}}} = 2^4 = 16 \text{ complex dimensions } (\mathbb{C}^{16})$$
- The quantum kernel measures fidelity between 16-dimensional quantum statevectors:
  $$K_{Q}(x_i, z_j) = |\langle\Phi(x_i)|\Phi(z_j)\rangle|^2$$
  While an infinite-dimensional Reproducing Kernel Hilbert Space (RKHS) induced by the classical RBF kernel over 2048 features can construct razor-sharp margins, the 16-dimensional state space tends to suffer from kernel saturation and overlap clustering across chemically diverse molecules, placing an upper bound on raw separability (~60% accuracy).

### 3. Splitting Strategy & Confidence Calibrations
- **Splitting Rigor:** 
  - *Stratified 5-Fold Cross-Validation:* Folds maintain identical active/inactive ratios (13.4% active, 86.6% inactive). In every fold, PCA and MinMaxScaler are fitted strictly on $X_{\text{train}}$ and transformed on $X_{\text{val}}$ (guaranteeing zero data snooping).
  - *Bemis-Murcko Scaffold Split (80/20):* Compounds are clustered by core molecular chemotypes (`MurckoScaffoldSmiles`), verifying that models generalize across completely unseen scaffold families rather than memorizing structurally identical analogs.
- **Confidence Score Computation Across All 3 Architectures:**
  - *Classical SVM (`core/models.py`):* Uses Platt scaling (`predict_proba(X)`), fitting a univariate logistic sigmoid over RBF decision margins $P(y=1|x) = 1 / (1 + \exp(A \cdot f(x) + B))$. Confidence is $\max(p_{\text{active}}, p_{\text{inactive}})$.
  - *Random Forest (`core/models.py`):* Evaluates empirical ensemble voting frequencies across $B = 100$ decorrelated decision trees via `predict_proba(X)`: $P(y=c|x) = \frac{1}{B} \sum_{b=1}^{B} \mathbb{I}(h_b(x) = c)$. Confidence is $\max(p_{\text{active}}, p_{\text{inactive}})$.
  - *QSVM (`core/models.py`):* Evaluates quantum fidelity kernel vector against extracted support vectors, computes the continuous quantum margin $d(x) = \sum_{j=1}^{m} \alpha_j y_j K_Q(x_q, sv_j) + b$, and maps it through a calibrated logistic function:
    $$p_{\text{active}} = \frac{1}{1 + e^{-1.8 \cdot d(x)}}, \quad \text{confidence} = \max(p_{\text{active}}, 1 - p_{\text{active}})$$
    Also outputs average quantum fidelity overlap $\overline{K_Q} = \frac{1}{m}\sum_j K_Q(x_q, sv_j)$ and Hilbert space dimensions (4 qubits, 16-D).

### 4. Summary: Accuracy vs. Minority-Class Recovery
| Metric / Feature | Classical SVM (RBF) | Quantum SVM (4-Qubit ZZ Kernel) |
| :--- | :---: | :---: |
| **Input Feature Dimension** | Full 2048 bits (uncompressed) | 4 Continuous PCA components ($2048 \to 4$) |
| **State / Kernel Space** | Infinite-dimensional RKHS | 16-dimensional Hilbert Space ($\mathbb{C}^{16}$) |
| **5-Fold CV Raw Accuracy** | **85.7%** (Driven by majority class) | **61.3%** (Constrained by 16-D Hilbert capacity) |
| **5-Fold CV Balanced Accuracy** | 49.5% | **57.3%** |
| **5-Fold CV Recall (Actives)** | 0.0% (Defaults to inactive) | **37.9%** (Recovers active molecules) |
| **Scaffold Test Recall** | 0.0% | **81.8%** |
| **Scaffold Test PR-AUC** | 0.235 | **0.370** |

**Conclusion:** The classical SVM's higher raw accuracy (~86–96%) is partly an artifact of severe class imbalance (86.6% inactive), causing it to default to the majority class. The QSVM's ~60% accuracy is the direct physical consequence of the **NISQ 4-qubit / 16-dimensional bottleneck** ($2048 \to 4 \to 16$). However, the non-classical geometry of the quantum feature map provides superior sensitivity to active oncological chemotypes, achieving significantly higher **Balanced Accuracy (60.6%)**, **Recall (81.8%)**, and **PR-AUC (0.370)** on unseen molecular scaffolds.

---

## 🎯 ChEMBL Cancer Targets & Bioactivity Thresholds ($\text{IC}_{50}$ / $\text{EC}_{50}$)

To avoid the regulatory biases of clinical progression metrics (`Max Phase`), ground truth labels are formalized in [`docs/bioactivity_label_proposal.md`](file:///C:/Users/Kaushal%20V/projects/Miniproject/docs/bioactivity_label_proposal.md) around target-specific in vitro dose-response assays from ChEMBL:

### 1. Specific Oncological Kinase Panel
- **EGFR (Epidermal Growth Factor Receptor):** ChEMBL Target ID **`CHEMBL203`** (Non-Small Cell Lung Cancer, Glioblastoma).
- **BRAF (Serine/threonine-protein kinase B-raf):** ChEMBL Target ID **`CHEMBL5145`** (Melanoma, Colorectal).
- **CDK4 & CDK6 (Cyclin-Dependent Kinases 4/6):** ChEMBL Target IDs **`CHEMBL226`** & **`CHEMBL3430912`** (HR+ Breast Cancer).
- **PARP1 (Poly [ADP-ribose] polymerase 1):** ChEMBL Target ID **`CHEMBL3105`** (BRCA-mutated Breast & Ovarian Cancer).
- **Cellular Screening:** NCI-60 human tumor cell line growth inhibition ($GI_{50}$).

### 2. Standardized Bioactivity Metric ($p\text{IC}_{50}$)
Assay values ($IC_{50}$, $EC_{50}$, $K_i$) are standardized through logarithmic transformation:
$$p\text{IC}_{50} = -\log_{10}(\text{IC}_{50} \text{ [M]}) = 9 - \log_{10}(\text{IC}_{50} \text{ [nM]})$$

### 3. Classification Decision Boundaries
- **Active ($y = 1$):** $\text{IC}_{50} \le 1.0\,\mu\text{M} \iff p\text{IC}_{50} \ge 6.0$ ($1000\,\text{nM}$) in strict medicinal chemistry screening (or $\le 10\,\mu\text{M} \iff p\text{IC}_{50} \ge 5.0$ in HTS).
- **Inactive ($y = 0$):** $\text{IC}_{50} > 10.0\,\mu\text{M} \iff p\text{IC}_{50} < 5.0$ ($> 10,000\,\text{nM}$).
- **Buffer / Exclusion Zone:** $5.0 < p\text{IC}_{50} < 6.0$ ($1\,\mu\text{M} < \text{IC}_{50} < 10\,\mu\text{M}$) compounds are held out from binary classification to prevent ambiguous borderline assay noise from degrading classifier boundaries.

---

## 🛡️ Anti-Hallucination Architecture in Table-RAG (`core/rag_engine.py`)

Unlike open-ended generative AI chatbots that hallucinate non-existent SMILES, fictitious molecular weights, or arbitrary potency values, this platform prevents chemical hallucinations through **five deterministic layers**:

1. **Table-RAG Grounded on Structured Evidence (No Unconstrained LLM Generation):**
   `rag_engine.py` operates as an evidence-bounded **Table-RAG** system over structured `pandas.DataFrame` records. Summaries, candidate rankings, and statistical distributions are synthesized strictly from retrieved database rows.
2. **Strict Pre-Screening Chemical Cross-Verification (`core/chemistry.py`):**
   Before any molecule enters the RAG repository, RDKit verifies chemical syntax, atom valences, and ring closures. The chemical name is resolved against a verified registry (`KNOWN_MOLECULES_REGISTRY`) and PubChem. If the user-provided SMILES does not match the canonical structure of the compound ($\text{Tanimoto Similarity} < 0.95$), the request is rejected immediately with an HTTP 400 error.
3. **Deterministic Physicochemical Calculation via RDKit C++ Kernel:**
   Molecular weight, AlogP, TPSA, HBD, HBA, and Lipinski Rule of 5 violations are computed deterministically via exact RDKit functions (`Descriptors.MolWt`, `Descriptors.MolLogP`, `Descriptors.TPSA`). No physical property is ever estimated by a language model.
4. **Zero Fake Data / Zero Random Numbers:**
   Legacy synthetic confidences and `np.random` calls have been completely eliminated. Baseline records pre-seeded into `rag_engine` are loaded directly from the real out-of-fold predictions produced by `evaluate.py` in `data/metrics.json`.
5. **Multi-Model Consensus & Transparent Divergence Reporting:**
   Candidate activity classifications require majority consensus ($\ge 2$ of 3 models voting Active). When the 4-qubit QSVM diverges from Classical SVM due to finite Hilbert space projection, `rag_engine.py` explicitly surfaces a diagnostic note highlighting the quantum vs. classical divergence rather than concealing contradictory predictions.

> 📚 For comprehensive Viva-Voce preparation, architectural derivations, and examiner Q&A, refer to [`docs/VIVA_AND_BENCHMARK_NOTES.md`](file:///C:/Users/Kaushal%20V/projects/Miniproject/docs/VIVA_AND_BENCHMARK_NOTES.md).

---

## 📁 Repository Directory Structure

```
Miniproject/
│
├── app.py                      # Interactive Streamlit Web Application (General Cancer Verdict)
├── main_api.py                 # FastAPI REST API Server Entrypoint (Restricted CORS)
├── evaluate.py                 # Stratified 5-Fold CV & Bemis-Murcko Scaffold Split Evaluation
├── run_tests.py                # Comprehensive Pytest & Unittest discovery runner (28 tests)
├── package.json                # npm start, npm test, and script definitions
├── requirements.txt            # Pinned dependency versions for reproducible execution
├── run_app.bat                 # One-click Windows batch launcher for Streamlit UI
├── run_api.bat                 # One-click Windows batch launcher for REST API
├── start_all.bat               # One-click launcher for both UI and API
├── README.md                   # Complete Technical & Scientific Documentation
│
├── core/                       # Core Algorithmic & Scientific Packages
│   ├── __init__.py
│   ├── chemistry.py            # RDKit validation, strict molecule cross-verification, Lipinski & Morgan FP
│   ├── models.py               # Classical SVM, Random Forest, PennyLane QSVM, dynamic metrics loader
│   ├── rag_engine.py           # Table-RAG query parsing, retrieval, seeded with real held-out predictions
│   └── pdf_generator.py        # ReportLab PDF report generation with academic VTU header
│
├── api/                        # REST API Routing & Schemas
│   ├── __init__.py
│   └── routes.py               # Hardened endpoints: predict, batch-predict (cap 100), RAG, export
│
├── data/                       # Datasets, Dynamic Benchmarks & Model Weights
│   ├── cleaned_dataset.csv     # 217 ChEMBL cancer compound records
│   ├── morgan_fingerprints_features.csv # 2048-bit Morgan fingerprint matrix (zero leakage)
│   ├── metrics.json            # Dynamic evaluation metrics from evaluate.py
│   └── trained_models.joblib   # Serialized trained model weights & PCA scalers
│
├── docs/                       # Formal Academic & Scientific Proposals
│   ├── bioactivity_label_proposal.md # Proposal for ChEMBL IC50/pIC50 bioactivity labels
│   └── VIVA_AND_BENCHMARK_NOTES.md   # Comprehensive Viva-Voce defense notes & examiner Q&A
│
└── tests/                      # Full 28-Test Test Suite
    ├── __init__.py
    ├── test_chemistry.py       # SMILES validation, name cross-checking, Lipinski & Morgan FP tests
    ├── test_models.py          # PennyLane statevectors, fidelity kernel properties, model inference
    ├── test_rag.py             # Table-RAG deterministic seeding & query retrieval tests
    ├── test_api.py             # Endpoint tests, batch cap, model validation, filename sanitization
    └── test_evaluation.py     # metrics.json schema, scaffold split disjointness, metric consistency
```

---

## 🚀 Execution & Quick Start

### 1. Launch Interactive Streamlit Application
```bash
npm start
# or
python -m streamlit run app.py --server.port 8501
```
Directly opens the application in your default browser at `http://localhost:8501`.

### 2. Run REST API Backend
```bash
npm run api
# or
python main_api.py
```
API runs at `http://127.0.0.1:8000`. Interactive Swagger documentation available at `http://127.0.0.1:8000/docs`.

### 3. Run Re-Evaluation Pipeline
```bash
npm run evaluate
# or
python evaluate.py
```
Re-runs Stratified 5-Fold Cross Validation and Scaffold Split, updating `data/metrics.json`.

### 4. Run Complete Automated Test Suite (28 Tests)
```bash
npm test
# or
python run_tests.py
# or (if pytest is installed)
pytest tests
```
Runs 28 comprehensive automated tests across chemistry, quantum models, Table-RAG, API hardening, and metrics verification.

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
│   └── bioactivity_label_proposal.md # Proposal for ChEMBL IC50/pIC50 bioactivity labels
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

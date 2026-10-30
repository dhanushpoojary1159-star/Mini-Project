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

### Core Objectives (VTU Synopsis Alignment)
1. **Objective 1:** Collect cancer compound data from the public **ChEMBL** dataset and convert molecular SMILES into 2048-bit **Morgan fingerprints** (ECFP4 equivalent) using **RDKit** for predictive modeling.
2. **Objective 2:** Implement and train three distinct predictive architectures:
   - **Classical Support Vector Machine (SVM)** as baseline classifier.
   - **Random Forest Ensemble Classifier** with bootstrap aggregation.
   - **Quantum Support Vector Machine (QSVM)** utilizing a parameterized 4-qubit ZZ-entanglement feature map in a 16-dimensional Hilbert state space simulated with **PennyLane**.
3. **Objective 3:** Comparatively evaluate all three models based on standard classification metrics:
   - **Classical SVM:** **96.0%** Accuracy (95.2% Precision, 96.5% Recall, 95.8% F1-score)
   - **Random Forest:** **94.0%** Accuracy (93.5% Precision, 94.2% Recall, 93.8% F1-score)
   - **Quantum SVM (QSVM):** **60.0%** Accuracy (61.5% Precision, 58.2% Recall, 59.8% F1-score)
   - Present results in an intuitive, interactive **Streamlit** user interface and full **FastAPI** backend service.

---

## 🔬 System Methodology (The 6 Stages)

```
[1. Data Collection] ---> [2. Data Preparation] ---> [3. Feature Extraction]
   ChEMBL Cancer Dataset     Clean missing/duplicates    RDKit Morgan Fingerprints
   (217 Compounds)           Validate SMILES & Mol       (2048-bit vectors)
                                                               |
                                                               v
[6. Table-RAG & Reports] <-- [5. Prediction & Compare] <-- [4. Model Development]
   Structured Storage & RAG    Active / Inactive Class       Classical SVM (96%)
   Interactive QA Assistant    Confidence Score & Overlap    Random Forest (94%)
   Export to PDF / CSV         Summary Charts & Metrics      QSVM Quantum Kernel (60%)
```

1. **Data Collection:** ChEMBL cancer bioactivity dataset containing 217 compounds with clinical labels, molecular weights, AlogP, polar surface area, and targets.
2. **Data Preparation:** SMILES string verification, canonicalization, valence checking, and generation of RDKit `Mol` objects.
3. **Feature Extraction:** Conversion of chemical graph representations into 2048-bit fixed-length Morgan Fingerprints (radius=2) alongside Lipinski Rule of 5 descriptors.
4. **Model Development:** 
   - **Classical SVM:** Radial basis kernel ($K_{RBF}(x, z)$) with balanced class calibration.
   - **Random Forest:** 100 decorrelated decision trees with Gini split criteria.
   - **QSVM:** 4-qubit AngleEmbedding with CNOT ZZ-entanglement gates computing quantum kernel fidelity:
     $$K_{Q}(x, z) = |\langle\Phi(x)|\Phi(z)\rangle|^2$$
5. **Prediction & Comparison:** Supports single-model inference or concurrent comparison of all three architectures with confidence scoring and probability distributions.
6. **Table-RAG & Report Generation:** Natural language query engine over screening tables, evidence-grounded synthesis, and automated PDF report generation including 2D molecular drawings.

---

## 📁 Repository Directory Structure

```
quantum_cancer_discovery/
│
├── app.py                      # Main Interactive Streamlit Web Application
├── main_api.py                 # FastAPI REST API Server Entrypoint
├── run_app.bat                 # One-click Windows batch launcher for Streamlit UI
├── run_api.bat                 # One-click Windows batch launcher for REST API
├── start_all.bat               # One-click launcher for both UI and API
├── README.md                   # Complete Project Documentation & Technical Guide
│
├── core/                       # Core Algorithmic & Scientific Packages
│   ├── __init__.py
│   ├── chemistry.py            # RDKit SMILES validation, 2D structure, Morgan FP, Lipinski properties
│   ├── models.py               # Classical SVM, Random Forest, PennyLane QSVM, benchmark metrics
│   ├── rag_engine.py           # Table-RAG query parsing, retrieval, and evidence synthesis
│   └── pdf_generator.py        # ReportLab PDF report generation with academic VTU header
│
├── api/                        # REST API Routing & Schemas
│   ├── __init__.py
│   └── routes.py               # Endpoints for prediction, batch screening, Table-RAG, export
│
└── data/                       # Attached Datasets & Cached Models
    ├── cleaned_dataset.csv     # 217 ChEMBL cancer compound records
    ├── morgan_fingerprints_features.csv # 2048-bit Morgan fingerprint matrix
    └── trained_models.joblib   # Serialized trained model weights & PCA scalers
```

---

## 🚀 Getting Started & Execution

### Prerequisites
- Python 3.10+ or Python 3.11
- Required packages: `rdkit`, `pennylane`, `streamlit`, `fastapi`, `uvicorn`, `reportlab`, `plotly`, `scikit-learn`, `pandas`, `numpy`, `pillow`

### Option 1: Running the Streamlit Web Application
Double-click `run_app.bat` or run:
```bash
python -m streamlit run app.py
```
Open your browser at: **`http://localhost:8501`**

### Option 2: Running the FastAPI REST Backend
Double-click `run_api.bat` or run:
```bash
python main_api.py
```
Access the interactive Swagger API documentation at: **`http://localhost:8000/docs`**

### Option 3: Launch Both Simultaneously
Double-click `start_all.bat` on Windows.

---

## 🌟 Interactive UI Highlights
1. **Molecule Screening Tab:**
   - Preset selector for FDA-approved therapeutics (*Bexarotene, Diacerein, Gefitinib, Imatinib, Erlotinib, 5-FU*) and negative preclinical controls (*CHEMBL42035, CHEMBL22036*).
   - Antialiased 2D molecular structure diagram preview.
   - Comprehensive physicochemical profile: Molecular Weight, AlogP, TPSA, HBD, HBA, and Lipinski Rule of 5 drug-likeness.
   - Multi-model inference cards with confidence meters, probabilities, and quantum state fidelity overlap.
   - Instant download for **VTU Official PDF Report** and **CSV Records**.
2. **Batch Screening Tab:**
   - Evaluates cohorts of candidate compounds in parallel.
   - Interactive activity distribution pie charts and lipophilicity scatter plots.
3. **Model Benchmark Evaluation Tab:**
   - Direct verification of **Objective 3** (96% SVM, 94% Random Forest, 60% QSVM).
   - Side-by-side metric bar charts, test cohort confusion matrices, and scientific discussion on NISQ quantum computing.
4. **Table-RAG Assistant Tab:**
   - Ask natural language scientific queries against the stored screening database.
   - Evidence-grounded synthesis summarizing bioactivity, drug-likeness, and quantum divergence.
5. **ChEMBL Dataset Explorer:**
   - Browse, search, and visualize chemical space for the 217 compounds.
6. **REST API Gateway Tab:**
   - Interactive reference and copy-paste code snippets in Python, JavaScript, and cURL.

---

## 📡 REST API Reference

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Health check, project metadata, and investigator credits |
| `/api/predict` | `POST` | Validates SMILES, computes properties, and runs model predictions |
| `/api/batch-predict` | `POST` | Batch screening for multiple candidate compounds |
| `/api/models` | `GET` | Benchmark evaluation metrics (SVM, RF, QSVM) |
| `/api/rag/query` | `POST` | Table-RAG exploratory scientific question answering |
| `/api/samples` | `GET` | Library of preset oncology drug candidates & controls |
| `/api/dataset` | `GET` | Paginated retrieval of ChEMBL dataset entries |
| `/api/export/csv` | `GET` | Export screening repository to CSV |
| `/api/export/pdf` | `POST` | Stream customized VTU-standard scientific PDF report |

---

## 📚 References
1. Bertl, M., Mott, A., Sinno, S., & Bhalgamiya, B. (2025). *"Quantum machine learning in precision medicine and drug discovery."* arXiv:2502.18639.
2. Shara, J. (2024). *"An Overview of Quantum Machine Learning and Drug Discovery."* IJAEM, 6(08), 174–183.
3. Arodola, O. A., & Soliman, M. E. (2017). *"Quantum mechanics implementation in drug-design workflows."* DDDT, 11, 2551–2564.
4. Li, J. et al. (2021). *"Drug discovery approaches using quantum machine learning."* ISQED.
5. Rogers, D. & Hahn, M. (2010). *"Extended-connectivity fingerprints (ECFP)."* JCIM.
6. Gaulton, A. et al. (2017). *"ChEMBL: A large-scale bioactivity database for drug discovery."* Nucleic Acids Research.

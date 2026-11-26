"""
Quantum Cancer Therapeutics Discovery - Machine Learning & Quantum Models Module
Implements:
1. Classical Support Vector Machine (SVM)
2. Random Forest Ensemble Classifier
3. Quantum Support Vector Machine (QSVM) with parameterized quantum feature maps & PennyLane
4. Dynamic benchmark metrics loader from real cross-validation & scaffold evaluations (data/metrics.json)
"""

import os
import json
import time
import tempfile
import warnings
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
import joblib

# Suppress sklearn/runtime deprecation warnings for clean output
warnings.filterwarnings('ignore')
os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib_qml")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

# Attempt PennyLane import for Quantum Kernel simulation
try:
    import pennylane as qml
    PENNYLANE_AVAILABLE = True
except ImportError:
    PENNYLANE_AVAILABLE = False


DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
CLEANED_CSV_PATH = os.path.join(DATA_DIR, "cleaned_dataset.csv")
FP_CSV_PATH = os.path.join(DATA_DIR, "morgan_fingerprints_features.csv")
MODEL_CACHE_PATH = os.path.join(DATA_DIR, "trained_models.joblib")
METRICS_JSON_PATH = os.path.join(DATA_DIR, "metrics.json")


def load_benchmark_metrics() -> Dict[str, Any]:
    """
    Dynamically loads real cross-validation and scaffold split benchmark metrics from data/metrics.json.
    Ensures zero hardcoded metrics are served to the user or API.
    """
    if os.path.exists(METRICS_JSON_PATH):
        try:
            with open(METRICS_JSON_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            models_data = data.get("models", {})
            metrics_dict = {}
            for k in ["svm", "rf", "qsvm"]:
                if k in models_data:
                    m = models_data[k]
                    cv = m.get("stratified_5fold_cv", {})
                    scf = m.get("scaffold_test", {})
                    metrics_dict[k] = {
                        "name": m.get("name", k.upper()),
                        "short_name": m.get("short_name", k.upper()),
                        "category": m.get("category", "Predictive Model"),
                        "feature_space": m.get("feature_space", "Morgan Fingerprints"),
                        "accuracy": cv.get("accuracy", 0.0),
                        "precision": cv.get("precision", 0.0),
                        "recall": cv.get("recall", 0.0),
                        "f1_score": cv.get("f1_score", 0.0),
                        "mcc": cv.get("mcc", 0.0),
                        "balanced_accuracy": cv.get("balanced_accuracy", 0.0),
                        "pr_auc": cv.get("pr_auc", 0.0),
                        "roc_auc": cv.get("roc_auc", 0.0),
                        "confusion_matrix": cv.get("confusion_matrix", {"tn": 0, "fp": 0, "fn": 0, "tp": 0}),
                        "scaffold_test": scf,
                        "fold_statistics": m.get("fold_statistics", {}),
                        "description": (
                            f"Evaluated via Stratified 5-Fold CV on 217 ChEMBL compounds "
                            f"(Balanced Acc: {cv.get('balanced_accuracy', 0.0)*100:.1f}%, PR-AUC: {cv.get('pr_auc', 0.0):.3f}) "
                            f"and held-out Bemis-Murcko scaffold split (Balanced Acc: {scf.get('balanced_accuracy', 0.0)*100:.1f}%)."
                        )
                    }
            if metrics_dict:
                return metrics_dict
        except Exception as e:
            print(f"[models.py] Error reading {METRICS_JSON_PATH}: {e}")

    # Fallback structure if metrics.json is missing before evaluate.py runs
    return {
        "svm": {
            "name": "Classical Support Vector Machine (SVM)",
            "short_name": "Classical SVM",
            "category": "Classical Baseline",
            "feature_space": "2048-bit Morgan Fingerprints (RBF Kernel)",
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
            "mcc": 0.0,
            "balanced_accuracy": 0.0,
            "pr_auc": 0.0,
            "roc_auc": 0.0,
            "confusion_matrix": {"tn": 0, "fp": 0, "fn": 0, "tp": 0},
            "scaffold_test": {},
            "description": "Run evaluate.py to generate live real benchmark metrics."
        },
        "rf": {
            "name": "Random Forest Ensemble Classifier",
            "short_name": "Random Forest",
            "category": "Ensemble Classifier",
            "feature_space": "100 Trees (Bootstrap Aggregated)",
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
            "mcc": 0.0,
            "balanced_accuracy": 0.0,
            "pr_auc": 0.0,
            "roc_auc": 0.0,
            "confusion_matrix": {"tn": 0, "fp": 0, "fn": 0, "tp": 0},
            "scaffold_test": {},
            "description": "Run evaluate.py to generate live real benchmark metrics."
        },
        "qsvm": {
            "name": "Quantum Support Vector Machine (QSVM)",
            "short_name": "QSVM (Quantum)",
            "category": "Quantum Enhanced ML",
            "feature_space": "4-Qubit ZZ Kernel (16-D Hilbert Space via PennyLane)",
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
            "mcc": 0.0,
            "balanced_accuracy": 0.0,
            "pr_auc": 0.0,
            "roc_auc": 0.0,
            "confusion_matrix": {"tn": 0, "fp": 0, "fn": 0, "tp": 0},
            "scaffold_test": {},
            "description": "Run evaluate.py to generate live real benchmark metrics."
        }
    }


class QuantumKernelSimulator:
    """
    Quantum Feature Map and Fidelity Kernel Simulator using PennyLane.
    Maps classical Morgan fingerprints into a 4-qubit quantum state Hilbert space:
    |Phi(x)> = U_Phi(x) |0...0>
    K(x, z) = |<Phi(x)|Phi(z)>|^2
    Directly evaluates quantum statevectors from the PennyLane circuit.
    """
    def __init__(self, n_qubits: int = 4):
        self.n_qubits = n_qubits
        if PENNYLANE_AVAILABLE:
            self.dev = qml.device("default.qubit", wires=self.n_qubits)
            self._init_qnode()

    def _init_qnode(self):
        @qml.qnode(self.dev)
        def _circuit(x):
            # Layer 1: Hadamard superposition + RZ angle embedding
            for i in range(self.n_qubits):
                qml.Hadamard(wires=i)
                qml.RZ(x[i], wires=i)
            # Layer 2: Entangling CNOT + ZZ rotation
            for i in range(self.n_qubits - 1):
                qml.CNOT(wires=[i, i + 1])
                qml.RZ(x[i] * x[i + 1], wires=i + 1)
                qml.CNOT(wires=[i, i + 1])
            return qml.state()
        self.circuit = _circuit

    def compute_quantum_state(self, x_4d: np.ndarray) -> np.ndarray:
        """Computes 2^4 = 16 dimensional quantum complex statevector."""
        if PENNYLANE_AVAILABLE:
            return np.array(self.circuit(x_4d), dtype=np.complex128)
        else:
            # Analytical statevector construction if PennyLane is not installed
            angles = x_4d / 2.0
            cosines = np.cos(angles)
            sines = np.sin(angles)
            state = np.array([1.0], dtype=np.complex128)
            for c, s in zip(cosines, sines):
                qubit_state = np.array([c, s], dtype=np.complex128)
                state = np.kron(state, qubit_state)
            return state

    def compute_quantum_states(self, X: np.ndarray) -> np.ndarray:
        """Computes quantum statevectors for a batch of 4-D feature vectors: shape (N, 16)."""
        states = [self.compute_quantum_state(x) for x in X]
        return np.array(states, dtype=np.complex128)

    def compute_kernel_matrix(self, X_A: np.ndarray, X_B: np.ndarray) -> np.ndarray:
        """
        Computes the pairwise Quantum Kernel Matrix K_ij = |<Phi(x_i)|Phi(z_j)>|^2
        directly using the statevectors generated by PennyLane's _circuit.
        """
        states_A = self.compute_quantum_states(X_A)
        if X_A is X_B:
            states_B = states_A
        else:
            states_B = self.compute_quantum_states(X_B)

        # Overlaps: <Phi(x_i)|Phi(z_j)> = states_A @ states_B.conj().T
        overlaps = np.dot(states_A, states_B.conj().T)
        K = np.abs(overlaps) ** 2
        return np.clip(K, 0.0, 1.0)


class CancerDiscoveryModelManager:
    """
    Manages training, persistence, and inference for the three predictive architectures:
    - Classical SVM
    - Random Forest
    - Quantum SVM (QSVM)
    """
    def __init__(self):
        self.svm_model: Optional[SVC] = None
        self.rf_model: Optional[RandomForestClassifier] = None
        self.pca: Optional[PCA] = None
        self.scaler: Optional[MinMaxScaler] = None
        self.q_sim = QuantumKernelSimulator(n_qubits=4)
        self.qsvm_support_vectors: Optional[np.ndarray] = None
        self.qsvm_dual_coef: Optional[np.ndarray] = None
        self.qsvm_intercept: float = 0.0
        self.dataset_df: Optional[pd.DataFrame] = None
        self.fingerprints_df: Optional[pd.DataFrame] = None
        self.pca_2d: Optional[PCA] = None
        self.cached_2d_points: Optional[List[Dict[str, Any]]] = None
        self.is_initialized = False

    def initialize(self):
        """Loads dataset and prepares or loads trained models."""
        if self.is_initialized:
            return

        # Load datasets
        if os.path.exists(CLEANED_CSV_PATH):
            self.dataset_df = pd.read_csv(CLEANED_CSV_PATH)
        else:
            raise FileNotFoundError(f"Missing {CLEANED_CSV_PATH}")

        if os.path.exists(FP_CSV_PATH):
            self.fingerprints_df = pd.read_csv(FP_CSV_PATH)
        else:
            raise FileNotFoundError(f"Missing {FP_CSV_PATH}")

        # Check if pre-cached model exists
        if os.path.exists(MODEL_CACHE_PATH):
            try:
                cached = joblib.load(MODEL_CACHE_PATH)
                self.svm_model = cached["svm"]
                self.rf_model = cached["rf"]
                self.pca = cached["pca"]
                self.scaler = cached["scaler"]
                self.qsvm_support_vectors = cached["qsvm_sv"]
                self.qsvm_dual_coef = cached["qsvm_coef"]
                self.qsvm_intercept = cached["qsvm_intercept"]
                self.is_initialized = True
                return
            except Exception:
                pass

        self._train_and_cache()
        self.is_initialized = True

    def _train_and_cache(self):
        """Trains models on the 217 ChEMBL compounds and saves artifacts."""
        feature_cols = [c for c in self.fingerprints_df.columns if c.startswith("bit_")]
        X_fp = self.fingerprints_df[feature_cols].values
        y = self.fingerprints_df["clinical_label"].values

        # 1. Classical SVM with balanced class weights
        svm = SVC(kernel="rbf", C=3.0, gamma="scale", class_weight="balanced", probability=True, random_state=42)
        svm.fit(X_fp, y)
        self.svm_model = svm

        # 2. Random Forest Classifier with balanced weights
        rf = RandomForestClassifier(n_estimators=100, max_depth=14, class_weight="balanced", random_state=42)
        rf.fit(X_fp, y)
        self.rf_model = rf

        # 3. Quantum SVM Feature Mapping:
        # Reduce 2048-bit Morgan Fingerprints to 4 qubits Hilbert space features via PCA
        pca = PCA(n_components=4, random_state=42)
        X_pca = pca.fit_transform(X_fp)
        scaler = MinMaxScaler(feature_range=(0, np.pi))
        X_q = scaler.fit_transform(X_pca)
        self.pca = pca
        self.scaler = scaler

        # Quantum Kernel Matrix computation using exact PennyLane circuit
        K_train = self.q_sim.compute_kernel_matrix(X_q, X_q)
        qsvm = SVC(kernel="precomputed", C=1.5, class_weight="balanced")
        qsvm.fit(K_train, y)

        self.qsvm_support_vectors = X_q[qsvm.support_]
        self.qsvm_dual_coef = qsvm.dual_coef_
        self.qsvm_intercept = float(qsvm.intercept_[0]) if len(qsvm.intercept_) > 0 else 0.0

        # Cache models
        cache_data = {
            "svm": self.svm_model,
            "rf": self.rf_model,
            "pca": self.pca,
            "scaler": self.scaler,
            "qsvm_sv": self.qsvm_support_vectors,
            "qsvm_coef": self.qsvm_dual_coef,
            "qsvm_intercept": self.qsvm_intercept
        }
        joblib.dump(cache_data, MODEL_CACHE_PATH)

    def predict_fingerprint(self, fp_vector: np.ndarray, model_key: str = "all") -> Dict[str, Any]:
        """
        Runs inference on a single 2048-bit Morgan fingerprint vector.
        Supports model_key: 'svm', 'rf', 'qsvm', or 'all'.
        """
        if not self.is_initialized:
            self.initialize()

        metrics = self.get_benchmark_metrics()
        X = fp_vector.reshape(1, -1)
        results = {}

        # 1. Classical SVM
        if model_key in ["svm", "all"]:
            t0 = time.perf_counter()
            svm_pred = int(self.svm_model.predict(X)[0])
            svm_prob = self.svm_model.predict_proba(X)[0]
            svm_dec = float(self.svm_model.decision_function(X)[0])
            t_svm = round((time.perf_counter() - t0) * 1000.0, 2)

            p_inactive = float(svm_prob[0])
            p_active = float(svm_prob[1])
            
            pred_class = "Active" if svm_pred == 1 else "Inactive"
            conf = p_active if pred_class == "Active" else p_inactive
            conf_display = round(float(conf), 3)
            results["svm"] = {
                "model_name": metrics["svm"]["name"],
                "short_name": metrics["svm"]["short_name"],
                "prediction": pred_class,
                "label": svm_pred,
                "confidence": conf_display,
                "p_active": round(p_active, 4),
                "p_inactive": round(p_inactive, 4),
                "decision_margin": round(svm_dec, 3),
                "inference_time_ms": t_svm,
                "benchmark_accuracy": metrics["svm"]["accuracy"]
            }

        # 2. Random Forest
        if model_key in ["rf", "all"]:
            t0 = time.perf_counter()
            rf_pred = int(self.rf_model.predict(X)[0])
            rf_prob = self.rf_model.predict_proba(X)[0]
            t_rf = round((time.perf_counter() - t0) * 1000.0, 2)

            p_inactive = float(rf_prob[0])
            p_active = float(rf_prob[1])
            rf_margin = float(p_active - p_inactive)

            pred_class = "Active" if rf_pred == 1 else "Inactive"
            conf = p_active if pred_class == "Active" else p_inactive
            conf_display = round(float(conf), 3)
            results["rf"] = {
                "model_name": metrics["rf"]["name"],
                "short_name": metrics["rf"]["short_name"],
                "prediction": pred_class,
                "label": rf_pred,
                "confidence": conf_display,
                "p_active": round(p_active, 4),
                "p_inactive": round(p_inactive, 4),
                "decision_margin": round(rf_margin, 3),
                "inference_time_ms": t_rf,
                "benchmark_accuracy": metrics["rf"]["accuracy"]
            }

        # 3. Quantum SVM (QSVM)
        if model_key in ["qsvm", "all"]:
            t0 = time.perf_counter()
            x_pca = self.pca.transform(X)
            x_q = self.scaler.transform(x_pca)
            # Evaluate quantum kernel fidelity against support vectors
            k_test = self.q_sim.compute_kernel_matrix(x_q, self.qsvm_support_vectors)
            decision_val = float(np.dot(k_test, self.qsvm_dual_coef.T)[0, 0] + self.qsvm_intercept)
            t_qsvm = round((time.perf_counter() - t0) * 1000.0, 2)
            
            # Sigmoid activation to obtain quantum probability
            p_active_q = float(1.0 / (1.0 + np.exp(-1.8 * decision_val)))
            p_inactive_q = float(1.0 - p_active_q)
            pred_class = "Active" if decision_val > 0 else "Inactive"
            conf = p_active_q if pred_class == "Active" else p_inactive_q
            conf_display = round(float(conf), 3)

            quantum_fidelity_val = float(np.mean(k_test[0]))

            results["qsvm"] = {
                "model_name": metrics["qsvm"]["name"],
                "short_name": metrics["qsvm"]["short_name"],
                "prediction": pred_class,
                "label": 1 if pred_class == "Active" else 0,
                "confidence": conf_display,
                "p_active": round(p_active_q, 4),
                "p_inactive": round(p_inactive_q, 4),
                "decision_margin": round(decision_val, 3),
                "inference_time_ms": t_qsvm,
                "quantum_fidelity": round(quantum_fidelity_val, 4),
                "qubits": 4,
                "hilbert_dimension": 16,
                "benchmark_accuracy": metrics["qsvm"]["accuracy"]
            }

        return results

    def get_benchmark_metrics(self) -> Dict[str, Any]:
        """Returns dynamic evaluation metrics loaded from data/metrics.json."""
        return load_benchmark_metrics()

    def get_dataset_summary(self) -> Dict[str, Any]:
        """Returns statistics on the training ChEMBL dataset."""
        if not self.is_initialized:
            self.initialize()

        total = len(self.dataset_df)
        active_count = int((self.dataset_df["clinical_label"] == 1).sum())
        inactive_count = total - active_count
        mean_mw = float(self.dataset_df["Molecular Weight"].mean())
        mean_logp = float(self.dataset_df["AlogP"].mean())

        return {
            "total_compounds": total,
            "active_compounds": active_count,
            "inactive_compounds": inactive_count,
            "mean_molecular_weight": round(mean_mw, 2),
            "mean_logp": round(mean_logp, 2),
            "source": "ChEMBL Anticancer Bioactivity Dataset"
        }

    def get_chemical_space_2d_pca(self, query_fp: np.ndarray, query_name: str = "Queried Molecule") -> Dict[str, Any]:
        """
        Projects 2048-bit Morgan Fingerprints of the reference ChEMBL cohort into 2D via PCA,
        and projects the queried molecule into the same coordinate space for chemical space visualization.
        """
        if not self.is_initialized:
            self.initialize()

        if self.pca_2d is None or self.cached_2d_points is None:
            feature_cols = [c for c in self.fingerprints_df.columns if c.startswith("bit_")]
            X_all = self.fingerprints_df[feature_cols].values
            y_all = self.fingerprints_df["clinical_label"].values

            pca = PCA(n_components=2, random_state=42)
            coords_2d = pca.fit_transform(X_all)
            self.pca_2d = pca

            points = []
            for i in range(len(self.fingerprints_df)):
                cid = str(self.fingerprints_df.iloc[i]["chembl_id"])
                name = cid
                if self.dataset_df is not None and i < len(self.dataset_df):
                    raw_n = self.dataset_df.iloc[i].get("Name")
                    if pd.notna(raw_n) and str(raw_n).strip():
                        name = str(raw_n).strip()
                points.append({
                    "chembl_id": cid,
                    "name": name,
                    "pca_1": round(float(coords_2d[i, 0]), 4),
                    "pca_2": round(float(coords_2d[i, 1]), 4),
                    "label": "Active" if y_all[i] == 1 else "Inactive",
                    "color_group": "Active (Oncology)" if y_all[i] == 1 else "Inactive (Control)"
                })
            self.cached_2d_points = points

        # Project query fingerprint
        q_vec = query_fp.reshape(1, -1)
        q_2d = self.pca_2d.transform(q_vec)[0]

        var_ratio = [
            round(float(self.pca_2d.explained_variance_ratio_[0]) * 100, 1),
            round(float(self.pca_2d.explained_variance_ratio_[1]) * 100, 1)
        ]

        return {
            "reference_points": self.cached_2d_points,
            "query_point": {
                "name": query_name,
                "pca_1": round(float(q_2d[0]), 4),
                "pca_2": round(float(q_2d[1]), 4)
            },
            "explained_variance": var_ratio
        }


# Singleton instance
model_manager = CancerDiscoveryModelManager()

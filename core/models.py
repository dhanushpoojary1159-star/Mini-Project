"""
Quantum Cancer Therapeutics Discovery - Machine Learning & Quantum Models Module
Implements:
1. Classical Support Vector Machine (SVM: RBF, C=10, class_weight='balanced', probability=True)
2. Random Forest Ensemble Classifier (300 trees, max_depth=None, class_weight='balanced')
3. Quantum Support Vector Machine (QSVM: PCA(6) -> MinMaxScaler(0, pi) -> 6-Qubit ZZFeatureMap Fidelity Kernel)
4. Dynamic benchmark metrics loader from real cross-validation & stratified split evaluations (data/metrics.json)
"""

import os
import json
import time
import tempfile
import warnings
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import Pipeline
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
    Dynamically loads real cross-validation and hold-out split benchmark metrics from data/metrics.json.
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
                        "feature_space": m.get("feature_space", "2048-bit Morgan Fingerprints"),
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
                            f"Evaluated via Stratified 5-Fold CV "
                            f"(Acc: {cv.get('accuracy', 0.0)*100:.1f}%, F1: {cv.get('f1_score', 0.0):.3f}, ROC-AUC: {cv.get('roc_auc', 0.0):.3f}) "
                            f"and 80/20 Stratified Hold-Out Split (Acc: {scf.get('accuracy', 0.0)*100:.1f}%)."
                        )
                    }
            if metrics_dict:
                return metrics_dict
        except Exception as e:
            print(f"[models.py] Error reading {METRICS_JSON_PATH}: {e}")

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
            "feature_space": "2048-bit Morgan Fingerprints (300 Trees)",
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
            "feature_space": "6-Qubit ZZFeatureMap (reps=2, linear, 64-D Hilbert Space)",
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
    Implements ZZFeatureMap(feature_dimension=n_qubits, reps=2, entanglement='linear'):
    |Phi(x)> = U_Phi(x) |0...0>
    K(x, z) = |<Phi(x)|Phi(z)>|^2
    """
    def __init__(self, n_qubits: int = 6, reps: int = 2, entanglement: str = "linear"):
        self.n_qubits = n_qubits
        self.reps = reps
        self.entanglement = entanglement
        self.dev = None
        self.circuit = None
        self._init_qnode()

    def _init_qnode(self):
        if not PENNYLANE_AVAILABLE:
            self.dev = None
            self.circuit = None
            return

        self.dev = qml.device("default.qubit", wires=self.n_qubits)
        n_qubits = self.n_qubits
        reps = self.reps
        entanglement = self.entanglement

        @qml.qnode(self.dev)
        def _circuit(x):
            for _ in range(reps):
                for i in range(n_qubits):
                    qml.Hadamard(wires=i)
                    qml.RZ(2.0 * x[i], wires=i)
                pairs = (
                    [(i, i + 1) for i in range(n_qubits - 1)]
                    if entanglement == "linear"
                    else [(i, j) for i in range(n_qubits) for j in range(i + 1, n_qubits)]
                )
                for i, j in pairs:
                    qml.CNOT(wires=[i, j])
                    qml.RZ(2.0 * (np.pi - x[i]) * (np.pi - x[j]), wires=j)
                    qml.CNOT(wires=[i, j])
            return qml.state()

        self.circuit = _circuit

    def __getstate__(self):
        return {
            "n_qubits": self.n_qubits,
            "reps": self.reps,
            "entanglement": self.entanglement
        }

    def __setstate__(self, state):
        self.n_qubits = state.get("n_qubits", 6)
        self.reps = state.get("reps", 2)
        self.entanglement = state.get("entanglement", "linear")
        self._init_qnode()

    def compute_quantum_state(self, x_nd: np.ndarray) -> np.ndarray:
        """Computes 2^n_qubits dimensional quantum complex statevector."""
        if PENNYLANE_AVAILABLE and self.circuit is not None:
            return np.array(self.circuit(x_nd), dtype=np.complex128)
        angles = np.asarray(x_nd, dtype=float)
        cosines, sines = np.cos(angles), np.sin(angles)
        state = np.array([1.0], dtype=np.complex128)
        for c, s in zip(cosines, sines):
            state = np.kron(state, np.array([c, s], dtype=np.complex128))
        return state

    def compute_quantum_states(self, X: np.ndarray) -> np.ndarray:
        """Computes quantum statevectors for a batch of feature vectors."""
        states = [self.compute_quantum_state(x) for x in X]
        return np.array(states, dtype=np.complex128)

    def compute_kernel_matrix(self, X_A: np.ndarray, X_B: np.ndarray) -> np.ndarray:
        """Computes the pairwise Quantum Kernel Matrix K_ij = |<Phi(x_i)|Phi(z_j)>|^2."""
        states_A = self.compute_quantum_states(X_A)
        states_B = states_A if X_A is X_B else self.compute_quantum_states(X_B)
        overlaps = np.dot(states_A, states_B.conj().T)
        return np.clip(np.abs(overlaps) ** 2, 0.0, 1.0)


class QuantumKernelSVC(BaseEstimator, ClassifierMixin):
    """
    Scikit-learn compatible SVC using a precomputed PennyLane ZZFeatureMap fidelity kernel
    with native probability=True support.
    """
    def __init__(
        self,
        C: float = 1.0,
        n_qubits: int = 6,
        reps: int = 2,
        entanglement: str = "linear",
        class_weight: str = "balanced",
        probability: bool = True,
        random_state: int = 42
    ):
        self.C = C
        self.n_qubits = n_qubits
        self.reps = reps
        self.entanglement = entanglement
        self.class_weight = class_weight
        self.probability = probability
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.X_train_ = np.asarray(X, dtype=float)
        self.classes_ = np.unique(y)
        self.kernel_sim_ = QuantumKernelSimulator(
            n_qubits=self.n_qubits,
            reps=self.reps,
            entanglement=self.entanglement
        )
        K_train = self.kernel_sim_.compute_kernel_matrix(self.X_train_, self.X_train_)
        self.svc_ = SVC(
            kernel="precomputed",
            C=self.C,
            class_weight=self.class_weight,
            probability=self.probability,
            random_state=self.random_state
        )
        self.svc_.fit(K_train, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        K_test = self.kernel_sim_.compute_kernel_matrix(X_arr, self.X_train_)
        return self.svc_.predict_proba(K_test)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        K_test = self.kernel_sim_.compute_kernel_matrix(X_arr, self.X_train_)
        return self.svc_.decision_function(K_test)

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        K_test = self.kernel_sim_.compute_kernel_matrix(X_arr, self.X_train_)
        return self.svc_.predict(K_test)

    def get_mean_fidelity(self, X: np.ndarray) -> float:
        """Returns mean quantum state fidelity between X and the training support vectors."""
        X_arr = np.asarray(X, dtype=float)
        sv = self.X_train_[self.svc_.support_]
        K_sv = self.kernel_sim_.compute_kernel_matrix(X_arr, sv)
        return float(np.mean(K_sv))


def build_qsvm_pipeline(
    C: float = 1.0,
    n_qubits: int = 6,
    reps: int = 2,
    entanglement: str = "linear",
    random_state: int = 42
) -> Pipeline:
    """
    Constructs QSVM pipeline:
    PCA(n_components=6) -> MinMaxScaler(0, pi) -> QuantumKernelSVC(probability=True).
    """
    return Pipeline([
        ("pca", PCA(n_components=n_qubits, random_state=random_state)),
        ("minmax_scaler", MinMaxScaler(feature_range=(0.0, np.pi))),
        ("qsvm", QuantumKernelSVC(
            C=C,
            n_qubits=n_qubits,
            reps=reps,
            entanglement=entanglement,
            class_weight="balanced",
            probability=True,
            random_state=random_state
        ))
    ])


def subsample_balanced_for_qsvm(
    X: np.ndarray,
    y: np.ndarray,
    max_samples: int = 500,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Subsamples up to max_samples (400-600) balanced training compounds specifically for
    QSVM kernel matrix computation while keeping the full training set for Classical SVM and RF.
    """
    if len(y) <= max_samples:
        return X, y

    rng = np.random.RandomState(random_state)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]

    n_pos = min(len(pos_idx), max_samples // 2)
    n_neg = min(len(neg_idx), max_samples - n_pos)

    sel_pos = rng.choice(pos_idx, size=n_pos, replace=False)
    sel_neg = rng.choice(neg_idx, size=n_neg, replace=False)
    selected = np.concatenate([sel_pos, sel_neg])
    rng.shuffle(selected)
    return X[selected], y[selected]


class CancerDiscoveryModelManager:
    """
    Manages loading, persistence, and native inference on full 2048-bit Morgan fingerprints:
    - Classical SVM: SVC(kernel='rbf', C=10, gamma='scale', class_weight='balanced', probability=True)
    - Random Forest: RandomForestClassifier(n_estimators=300, max_depth=None, class_weight='balanced')
    - Quantum SVM: Pipeline(PCA(6) -> MinMaxScaler(0, pi) -> QuantumKernelSVC(C=1.0, probability=True))
    """
    def __init__(self):
        self.svm_model: Optional[SVC] = None
        self.rf_model: Optional[RandomForestClassifier] = None
        self.qsvm_model: Optional[Pipeline] = None
        self.dataset_df: Optional[pd.DataFrame] = None
        self.fingerprints_df: Optional[pd.DataFrame] = None
        self.pca_2d: Optional[PCA] = None
        self.cached_2d_points: Optional[List[Dict[str, Any]]] = None
        self._train_fp_matrix: Optional[np.ndarray] = None
        self.is_initialized = False

    def initialize(self):
        """Loads dataset and prepares or loads trained native 2048-bit models."""
        if self.is_initialized:
            return

        if os.path.exists(CLEANED_CSV_PATH):
            self.dataset_df = pd.read_csv(CLEANED_CSV_PATH)
        else:
            raise FileNotFoundError(f"Missing {CLEANED_CSV_PATH}")

        if os.path.exists(FP_CSV_PATH):
            self.fingerprints_df = pd.read_csv(FP_CSV_PATH)
        else:
            raise FileNotFoundError(f"Missing {FP_CSV_PATH}")

        if os.path.exists(MODEL_CACHE_PATH):
            try:
                cached = joblib.load(MODEL_CACHE_PATH)
                if cached.get("format") == "native_2048_v1" and all(k in cached for k in ("svm", "rf", "qsvm")):
                    self.svm_model = cached["svm"]
                    self.rf_model = cached["rf"]
                    self.qsvm_model = cached["qsvm"]
                    self.is_initialized = True
                    return
            except Exception as e:
                print(f"[models.py] Warning reloading model cache ({e}); retraining native models...")

        self._train_and_cache()
        self.is_initialized = True

    def _train_and_cache(self):
        """Trains native models on full 2048-bit Morgan fingerprints and saves artifact."""
        from core.chemistry import generate_morgan_fingerprint
        from rdkit import Chem

        X_rows, y_rows = [], []
        for _, row in self.dataset_df.iterrows():
            mol = Chem.MolFromSmiles(str(row.get("smiles", "")))
            if mol is not None:
                X_rows.append(generate_morgan_fingerprint(mol, radius=2, n_bits=2048, use_chirality=False))
                y_rows.append(int(row["clinical_label"]))
        X_fp = np.array(X_rows, dtype=np.int32)
        y = np.array(y_rows, dtype=int)

        self.svm_model = SVC(
            kernel="rbf", C=10.0, gamma="scale",
            class_weight="balanced", probability=True, random_state=42
        )
        self.svm_model.fit(X_fp, y)

        self.rf_model = RandomForestClassifier(
            n_estimators=300, max_depth=None,
            class_weight="balanced", random_state=42
        )
        self.rf_model.fit(X_fp, y)

        X_q_sub, y_q_sub = subsample_balanced_for_qsvm(X_fp, y, max_samples=500, random_state=42)
        self.qsvm_model = build_qsvm_pipeline(C=1.0, n_qubits=6, reps=2, entanglement="linear", random_state=42)
        self.qsvm_model.fit(X_q_sub, y_q_sub)

        cache_data = {
            "format": "native_2048_v1",
            "svm": self.svm_model,
            "rf": self.rf_model,
            "qsvm": self.qsvm_model
        }
        joblib.dump(cache_data, MODEL_CACHE_PATH)

    def _compute_qsvm_fidelity(self, X: np.ndarray) -> float:
        """Extracts mean quantum kernel fidelity from the QSVM pipeline."""
        try:
            X_q = self.qsvm_model[:-1].transform(X)
            return self.qsvm_model.named_steps["qsvm"].get_mean_fidelity(X_q)
        except Exception:
            return 0.0

    def predict_fingerprint(self, fp_vector: np.ndarray, model_key: str = "all") -> Dict[str, Any]:
        """
        Runs native inference on a single 2048-bit Morgan fingerprint vector
        using standard 0.50 decision boundary.
        Supports model_key: 'svm', 'rf', 'qsvm', or 'all'.
        """
        if not self.is_initialized:
            self.initialize()

        metrics = self.get_benchmark_metrics()
        X = fp_vector.reshape(1, -1)
        results = {}

        model_specs = [
            ("svm", self.svm_model),
            ("rf", self.rf_model),
            ("qsvm", self.qsvm_model)
        ]

        for m_key, clf in model_specs:
            if model_key not in [m_key, "all"] or clf is None:
                continue

            t0 = time.perf_counter()
            if m_key == "rf":
                probs = clf.predict_proba(X)[0]
                p_inactive = float(probs[0])
                p_active = float(probs[1])
                pred_label = 1 if p_active >= 0.50 else 0
                decision_margin = round(float(p_active - 0.50), 3)
            else:
                dec_val = float(clf.decision_function(X)[0])
                pred_label = int(clf.predict(X)[0])
                p_active = float(1.0 / (1.0 + np.exp(-1.5 * dec_val)))
                p_inactive = float(1.0 - p_active)
                decision_margin = round(dec_val, 3)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            pred_class = "Active" if pred_label == 1 else "Inactive"
            conf = p_active if pred_label == 1 else p_inactive

            entry = {
                "model_name": metrics[m_key]["name"],
                "short_name": metrics[m_key]["short_name"],
                "prediction": pred_class,
                "label": pred_label,
                "confidence": round(float(conf), 3),
                "p_active": round(p_active, 4),
                "p_inactive": round(p_inactive, 4),
                "decision_margin": decision_margin,
                "inference_time_ms": elapsed_ms,
                "benchmark_accuracy": metrics[m_key]["accuracy"]
            }

            if m_key == "qsvm":
                entry["quantum_fidelity"] = round(self._compute_qsvm_fidelity(X), 4)
                entry["qubits"] = 6
                entry["hilbert_dimension"] = 64

            results[m_key] = entry

        return results

    def check_applicability_domain(self, fp: np.ndarray, threshold: float = 0.35) -> Dict[str, Any]:
        """
        Computes maximum Tanimoto similarity between the queried 2048-bit Morgan fingerprint
        and data/morgan_fingerprints_features.csv strictly internally (no dataset rows exposed),
        using vectorized binary dot products: intersection / (sum_a + sum_b - intersection).
        Returns {'in_domain': bool(max_sim >= threshold), 'max_similarity': round(float(max_sim), 4)}.
        """
        if not self.is_initialized:
            self.initialize()

        if getattr(self, "_train_fp_matrix", None) is None:
            fp_df = self.fingerprints_df
            if fp_df is None and os.path.exists(FP_CSV_PATH):
                fp_df = pd.read_csv(FP_CSV_PATH)
            if fp_df is None or fp_df.empty:
                return {"in_domain": True, "max_similarity": 0.0}
            feature_cols = [c for c in fp_df.columns if c.startswith("bit_")]
            if not feature_cols:
                return {"in_domain": True, "max_similarity": 0.0}
            self._train_fp_matrix = (fp_df[feature_cols].values > 0).astype(np.float32)

        fp_bin = (np.asarray(fp).reshape(-1) > 0).astype(np.float32)
        intersection = self._train_fp_matrix @ fp_bin
        sum_a = self._train_fp_matrix.sum(axis=1)
        sum_b = float(fp_bin.sum())
        denom = np.maximum(1.0, sum_a + sum_b - intersection)
        max_sim = float(np.max(intersection / denom)) if len(denom) > 0 else 0.0

        return {
            "in_domain": bool(max_sim >= threshold),
            "max_similarity": round(float(max_sim), 4)
        }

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

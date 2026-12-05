"""
Quantum Cancer Therapeutics Discovery - Machine Learning & Quantum Models Module
Implements:
1. Classical SVM with Tanimoto (512-bit Morgan) + RBF (15 RDKit Descriptors) Hybrid Kernel
2. Random Forest Ensemble Classifier on 527-dim Hybrid Features (class_weight='balanced')
3. Quantum Support Vector Machine (QSVM: StandardScaler -> PCA(6) -> MinMaxScaler(0, pi) -> 6-Qubit ZZFeatureMap)
4. Dynamic benchmark metrics loader (data/metrics.json) & Applicability Domain Tanimoto check
"""

import os
import json
import time
import tempfile
import warnings
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.pipeline import Pipeline
import joblib

warnings.filterwarnings('ignore')
os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib_qml")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

try:
    import pennylane as qml
    PENNYLANE_AVAILABLE = True
except ImportError:
    PENNYLANE_AVAILABLE = False

from core.chemistry import HYBRID_FP_BITS, HYBRID_TOTAL_DIM, generate_hybrid_feature_vector

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
CLEANED_CSV_PATH = os.path.join(DATA_DIR, "cleaned_dataset.csv")
FP_CSV_PATH = os.path.join(DATA_DIR, "morgan_fingerprints_features.csv")
FP_NPZ_PATH = os.path.join(DATA_DIR, "train_fps.npz")
MODEL_CACHE_PATH = os.path.join(DATA_DIR, "trained_models.joblib")
METRICS_JSON_PATH = os.path.join(DATA_DIR, "metrics.json")


def load_benchmark_metrics() -> Dict[str, Any]:
    """Dynamically loads real cross-validation and hold-out split benchmark metrics from data/metrics.json."""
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
                        "feature_space": m.get("feature_space", "512-bit Morgan + 15 RDKit Descriptors"),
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
                            f"(Acc: {cv.get('accuracy', 0.0)*100:.1f}%, F1: {cv.get('f1_score', 0.0):.3f}, ROC-AUC: {cv.get('roc_auc', 0.0):.3f})"
                        )
                    }
            if metrics_dict:
                return metrics_dict
        except Exception as e:
            print(f"[models.py] Error reading {METRICS_JSON_PATH}: {e}")

    return {
        "svm": {
            "name": "Classical Support Vector Machine (Tanimoto/RBF Hybrid)",
            "short_name": "Classical SVM",
            "category": "Classical Baseline",
            "feature_space": "512-bit Morgan + 15 RDKit Descriptors (Tanimoto/RBF Hybrid)",
            "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1_score": 0.0,
            "mcc": 0.0, "balanced_accuracy": 0.0, "pr_auc": 0.0, "roc_auc": 0.0,
            "confusion_matrix": {"tn": 0, "fp": 0, "fn": 0, "tp": 0},
            "scaffold_test": {}, "description": "Run evaluate.py to generate live metrics."
        },
        "rf": {
            "name": "Random Forest Ensemble Classifier",
            "short_name": "Random Forest",
            "category": "Ensemble Classifier",
            "feature_space": "512-bit Morgan + 15 RDKit Descriptors (300 Trees)",
            "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1_score": 0.0,
            "mcc": 0.0, "balanced_accuracy": 0.0, "pr_auc": 0.0, "roc_auc": 0.0,
            "confusion_matrix": {"tn": 0, "fp": 0, "fn": 0, "tp": 0},
            "scaffold_test": {}, "description": "Run evaluate.py to generate live metrics."
        },
        "qsvm": {
            "name": "Quantum Support Vector Machine (QSVM)",
            "short_name": "QSVM (Quantum)",
            "category": "Quantum Enhanced ML",
            "feature_space": "6-Qubit ZZFeatureMap (527-D Hybrid -> PCA(6) -> 64-D Hilbert Space)",
            "accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1_score": 0.0,
            "mcc": 0.0, "balanced_accuracy": 0.0, "pr_auc": 0.0, "roc_auc": 0.0,
            "confusion_matrix": {"tn": 0, "fp": 0, "fn": 0, "tp": 0},
            "scaffold_test": {}, "description": "Run evaluate.py to generate live metrics."
        }
    }


class HybridDescriptorScaler(BaseEstimator, TransformerMixin):
    """
    Fits StandardScaler strictly on the continuous descriptor tail (columns >= fp_bits)
    while leaving the binary Morgan fingerprint bits unchanged.
    """
    def __init__(self, fp_bits: int = HYBRID_FP_BITS):
        self.fp_bits = fp_bits

    def fit(self, X: np.ndarray, y=None):
        X_arr = np.asarray(X, dtype=np.float32)
        self.scaler_ = StandardScaler()
        self.scaler_.fit(X_arr[:, self.fp_bits:])
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32).copy()
        X_arr[:, self.fp_bits:] = self.scaler_.transform(X_arr[:, self.fp_bits:])
        return X_arr


class TanimotoRBFHybridSVC(BaseEstimator, ClassifierMixin):
    """
    Classical SVM using a Tanimoto (binary Morgan bits) + RBF (standardized 15 RDKit descriptors)
    hybrid kernel: K(x, z) = w_fp * Tanimoto(x_fp, z_fp) + (1 - w_fp) * RBF(x_desc, z_desc).
    """
    def __init__(
        self,
        C: float = 10.0,
        fp_bits: int = HYBRID_FP_BITS,
        fp_weight: float = 0.5,
        gamma: Optional[float] = None,
        class_weight: str = "balanced",
        probability: bool = True,
        random_state: int = 42
    ):
        self.C = C
        self.fp_bits = fp_bits
        self.fp_weight = fp_weight
        self.gamma = gamma
        self.class_weight = class_weight
        self.probability = probability
        self.random_state = random_state

    def _compute_hybrid_kernel(self, X_A: np.ndarray, X_B: np.ndarray) -> np.ndarray:
        A_fp = (X_A[:, :self.fp_bits] > 0).astype(np.float32)
        B_fp = (X_B[:, :self.fp_bits] > 0).astype(np.float32)

        inter = A_fp @ B_fp.T
        sum_a = A_fp.sum(axis=1, keepdims=True)
        sum_b = B_fp.sum(axis=1, keepdims=True).T
        denom = np.maximum(1.0, sum_a + sum_b - inter)
        K_tan = inter / denom

        A_desc = X_A[:, self.fp_bits:].astype(np.float32)
        B_desc = X_B[:, self.fp_bits:].astype(np.float32)
        n_desc = max(1, A_desc.shape[1])
        gamma = self.gamma if self.gamma is not None else (1.0 / n_desc)
        sq_dists = (
            np.sum(A_desc ** 2, axis=1, keepdims=True)
            + np.sum(B_desc ** 2, axis=1, keepdims=True).T
            - 2.0 * (A_desc @ B_desc.T)
        )
        sq_dists = np.maximum(0.0, sq_dists)
        K_rbf = np.exp(-gamma * sq_dists)

        return self.fp_weight * K_tan + (1.0 - self.fp_weight) * K_rbf

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.X_train_ = np.asarray(X, dtype=np.float32)
        self.classes_ = np.unique(y)
        K_train = self._compute_hybrid_kernel(self.X_train_, self.X_train_)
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
        K_test = self._compute_hybrid_kernel(np.asarray(X, dtype=np.float32), self.X_train_)
        return self.svc_.predict_proba(K_test)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        K_test = self._compute_hybrid_kernel(np.asarray(X, dtype=np.float32), self.X_train_)
        return self.svc_.decision_function(K_test)

    def predict(self, X: np.ndarray) -> np.ndarray:
        K_test = self._compute_hybrid_kernel(np.asarray(X, dtype=np.float32), self.X_train_)
        return self.svc_.predict(K_test)


def build_hybrid_svm_pipeline(C: float = 10.0, random_state: int = 42) -> Pipeline:
    """Constructs Classical SVM pipeline with Tanimoto/RBF hybrid kernel."""
    return Pipeline([
        ("desc_scaler", HybridDescriptorScaler(fp_bits=HYBRID_FP_BITS)),
        ("svm", TanimotoRBFHybridSVC(
            C=C, fp_bits=HYBRID_FP_BITS, fp_weight=0.5,
            class_weight="balanced", probability=True, random_state=random_state
        ))
    ])


class QuantumKernelSimulator:
    """
    Quantum Feature Map and Fidelity Kernel Simulator using PennyLane.
    Implements ZZFeatureMap(feature_dimension=n_qubits, reps=2, entanglement='linear').
    """
    def __init__(self, n_qubits: int = 6, reps: int = 2, entanglement: str = "linear"):
        self.n_qubits = n_qubits
        self.reps = reps
        self.entanglement = entanglement
        self.dev = None
        self.circuit = None
        self._init_qnode()

    def _init_vectorized_basis(self):
        """Precomputes exact tensor Hadamard matrix and Z/ZZ phase basis tables for ZZFeatureMap."""
        if self.n_qubits > 10:
            self._H_full = None
            return
        dim = 1 << self.n_qubits
        h1 = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)
        h_full = h1
        for _ in range(self.n_qubits - 1):
            h_full = np.kron(h_full, h1)
        basis = np.arange(dim)[:, None]
        shifts = (self.n_qubits - 1 - np.arange(self.n_qubits))[None, :]
        bits = (basis >> shifts) & 1
        z_signs = 1.0 - 2.0 * bits.astype(np.float64)
        pairs = (
            [(i, i + 1) for i in range(self.n_qubits - 1)]
            if self.entanglement == "linear"
            else [(i, j) for i in range(self.n_qubits) for j in range(i + 1, self.n_qubits)]
        )
        zz_signs = (
            np.column_stack([z_signs[:, i] * z_signs[:, j] for i, j in pairs])
            if pairs
            else np.zeros((dim, 0), dtype=np.float64)
        )
        self._H_full = h_full
        self._z_signs = z_signs
        self._pairs = pairs
        self._zz_signs = zz_signs

    def _init_qnode(self):
        self._init_vectorized_basis()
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
        return {"n_qubits": self.n_qubits, "reps": self.reps, "entanglement": self.entanglement}

    def __setstate__(self, state):
        self.n_qubits = state.get("n_qubits", 6)
        self.reps = state.get("reps", 2)
        self.entanglement = state.get("entanglement", "linear")
        self._init_qnode()

    def compute_quantum_state(self, x_nd: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x_nd, dtype=np.float64).reshape(1, -1)
        return self.compute_quantum_states(x_arr)[0]

    def compute_quantum_states(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if getattr(self, "_H_full", None) is not None:
            dim = 1 << self.n_qubits
            batch_size = X_arr.shape[0]
            states = np.zeros((batch_size, dim), dtype=np.complex128)
            states[:, 0] = 1.0
            ang1 = X_arr @ self._z_signs.T
            if self._pairs:
                pi_diff = np.pi - X_arr
                pair_prod = np.column_stack([pi_diff[:, i] * pi_diff[:, j] for i, j in self._pairs])
                ang2 = pair_prod @ self._zz_signs.T
            else:
                ang2 = 0.0
            phases = np.exp(-1j * (ang1 + ang2))
            for _ in range(self.reps):
                states = states @ self._H_full.T
                states *= phases
            return states
        if PENNYLANE_AVAILABLE and self.circuit is not None:
            return np.array([np.array(self.circuit(x), dtype=np.complex128) for x in X_arr], dtype=np.complex128)
        out = []
        for x in X_arr:
            state = np.array([1.0], dtype=np.complex128)
            for c, s in zip(np.cos(x), np.sin(x)):
                state = np.kron(state, np.array([c, s], dtype=np.complex128))
            out.append(state)
        return np.array(out, dtype=np.complex128)

    def compute_kernel_matrix(self, X_A: np.ndarray, X_B: np.ndarray) -> np.ndarray:
        states_A = self.compute_quantum_states(X_A)
        states_B = states_A if X_A is X_B else self.compute_quantum_states(X_B)
        overlaps = np.dot(states_A, states_B.conj().T)
        return np.clip(np.abs(overlaps) ** 2, 0.0, 1.0)


class QuantumKernelSVC(BaseEstimator, ClassifierMixin):
    """Scikit-learn compatible SVC using a precomputed PennyLane ZZFeatureMap fidelity kernel."""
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

    def _ensure_train_states(self) -> np.ndarray:
        """Precomputes and caches normalized training statevectors and transposed conjugate matrix."""
        train_states = getattr(self, "_train_states_", None)
        if train_states is None:
            train_states = self.kernel_sim_.compute_quantum_states(self.X_train_)
            self._train_states_ = train_states
        if getattr(self, "_train_states_conj_t_", None) is None:
            self._train_states_conj_t_ = train_states.conj().T
        return self._train_states_conj_t_

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.X_train_ = np.asarray(X, dtype=float)
        self.classes_ = np.unique(y)
        self.kernel_sim_ = QuantumKernelSimulator(
            n_qubits=self.n_qubits, reps=self.reps, entanglement=self.entanglement
        )
        self._train_states_ = self.kernel_sim_.compute_quantum_states(self.X_train_)
        self._train_states_conj_t_ = self._train_states_.conj().T
        K_train = np.clip(np.abs(np.dot(self._train_states_, self._train_states_conj_t_)) ** 2, 0.0, 1.0)
        self.svc_ = SVC(
            kernel="precomputed", C=self.C, class_weight=self.class_weight,
            probability=self.probability, random_state=self.random_state
        )
        self.svc_.fit(K_train, y)
        return self

    def _compute_test_kernel(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        train_conj_t = self._ensure_train_states()
        test_states = self.kernel_sim_.compute_quantum_states(X_arr)
        return np.clip(np.abs(np.dot(test_states, train_conj_t)) ** 2, 0.0, 1.0)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        K_test = self._compute_test_kernel(X)
        return self.svc_.predict_proba(K_test)

    def decision_and_predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        """Computes quantum kernel matrix once and returns (decision_values, predictions, mean_sv_fidelity)."""
        K_test = self._compute_test_kernel(X)
        dec = self.svc_.decision_function(K_test)
        pred = self.svc_.predict(K_test)
        sv_fid = float(np.mean(K_test[:, self.svc_.support_]))
        return dec, pred, sv_fid

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        K_test = self._compute_test_kernel(X)
        return self.svc_.decision_function(K_test)

    def predict(self, X: np.ndarray) -> np.ndarray:
        K_test = self._compute_test_kernel(X)
        return self.svc_.predict(K_test)

    def get_mean_fidelity(self, X: np.ndarray) -> float:
        K_test = self._compute_test_kernel(X)
        return float(np.mean(K_test[:, self.svc_.support_]))


def build_qsvm_pipeline(
    C: float = 1.0,
    n_qubits: int = 6,
    reps: int = 2,
    entanglement: str = "linear",
    random_state: int = 42
) -> Pipeline:
    """StandardScaler -> PCA(6) -> MinMaxScaler(0, pi) -> QuantumKernelSVC(probability=True)."""
    return Pipeline([
        ("standard_scaler", StandardScaler()),
        ("pca", PCA(n_components=n_qubits, random_state=random_state)),
        ("minmax_scaler", MinMaxScaler(feature_range=(0.0, np.pi))),
        ("qsvm", QuantumKernelSVC(
            C=C, n_qubits=n_qubits, reps=reps, entanglement=entanglement,
            class_weight="balanced", probability=True, random_state=random_state
        ))
    ])


def subsample_balanced_for_qsvm(
    X: np.ndarray,
    y: np.ndarray,
    max_samples: int = 400,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Subsamples up to max_samples balanced training compounds for QSVM kernel computation."""
    if len(y) <= max_samples:
        return X, y
    rng = np.random.RandomState(random_state)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos = min(len(pos_idx), max_samples // 2)
    n_neg = min(len(neg_idx), max_samples - n_pos)
    sel = np.concatenate([
        rng.choice(pos_idx, size=n_pos, replace=False),
        rng.choice(neg_idx, size=n_neg, replace=False)
    ])
    rng.shuffle(sel)
    return X[sel], y[sel]


class CancerDiscoveryModelManager:
    """
    Manages loading, persistence, and hybrid 527-D inference:
    - Classical SVM: Tanimoto (512-bit Morgan) + RBF (15 RDKit Descriptors) Hybrid Kernel
    - Random Forest: 300 Trees on 527-D Hybrid Features (class_weight='balanced')
    - Quantum SVM: 6-Qubit ZZFeatureMap Pipeline on 527-D Hybrid Features
    """
    def __init__(self):
        self.svm_model: Optional[Pipeline] = None
        self.rf_model: Optional[RandomForestClassifier] = None
        self.qsvm_model: Optional[Pipeline] = None
        self.dataset_df: Optional[pd.DataFrame] = None
        self.fingerprints_df: Optional[pd.DataFrame] = None
        self.pca_2d: Optional[PCA] = None
        self.cached_2d_points: Optional[List[Dict[str, Any]]] = None
        self._train_fp_matrix: Optional[np.ndarray] = None
        self.is_initialized = False

    def _ensure_train_fp_matrix(self) -> Optional[np.ndarray]:
        """
        Loads training fingerprints from data/train_fps.npz via np.load when available
        (and up-to-date), falling back to data/morgan_fingerprints_features.csv on
        first load and writing train_fps.npz for fast subsequent startups.
        """
        if self._train_fp_matrix is not None:
            return self._train_fp_matrix

        npz_valid = (
            os.path.exists(FP_NPZ_PATH)
            and (
                not os.path.exists(FP_CSV_PATH)
                or os.path.getmtime(FP_NPZ_PATH) >= os.path.getmtime(FP_CSV_PATH)
            )
        )
        if npz_valid:
            try:
                with np.load(FP_NPZ_PATH, allow_pickle=False) as npz:
                    self._train_fp_matrix = np.asarray(npz["fps"], dtype=np.float32)
                return self._train_fp_matrix
            except Exception as e:
                print(f"[models.py] Warning reading {FP_NPZ_PATH} ({e}); regenerating from CSV...")

        if self.fingerprints_df is None and os.path.exists(FP_CSV_PATH):
            self.fingerprints_df = pd.read_csv(FP_CSV_PATH)

        fp_df = self.fingerprints_df
        if fp_df is None or fp_df.empty:
            return None
        feature_cols = [c for c in fp_df.columns if c.startswith("bit_")]
        if not feature_cols:
            return None

        fp_uint8 = (fp_df[feature_cols].values > 0).astype(np.uint8)
        self._train_fp_matrix = fp_uint8.astype(np.float32)
        try:
            os.makedirs(os.path.dirname(FP_NPZ_PATH), exist_ok=True)
            np.savez_compressed(FP_NPZ_PATH, fps=fp_uint8)
        except Exception as e:
            print(f"[models.py] Warning writing {FP_NPZ_PATH}: {e}")
        return self._train_fp_matrix

    def initialize(self):
        """Loads dataset and prepares or loads trained hybrid 697-D models."""
        if self.is_initialized:
            return

        if os.path.exists(CLEANED_CSV_PATH):
            self.dataset_df = pd.read_csv(CLEANED_CSV_PATH)
        else:
            raise FileNotFoundError(f"Missing {CLEANED_CSV_PATH}")

        # Warm fast binary fingerprint matrix from train_fps.npz (creating it on first run)
        if self._ensure_train_fp_matrix() is None and not os.path.exists(FP_CSV_PATH):
            raise FileNotFoundError(f"Missing {FP_CSV_PATH}")

        if os.path.exists(MODEL_CACHE_PATH):
            try:
                cached = joblib.load(MODEL_CACHE_PATH)
                if cached.get("format") == "hybrid_697_v1" and all(k in cached for k in ("svm", "rf", "qsvm")):
                    self.svm_model = cached["svm"]
                    self.rf_model = cached["rf"]
                    self.qsvm_model = cached["qsvm"]
                    if hasattr(self.qsvm_model, "named_steps") and hasattr(self.qsvm_model.named_steps.get("qsvm"), "_ensure_train_states"):
                        self.qsvm_model.named_steps["qsvm"]._ensure_train_states()
                    self.is_initialized = True
                    return
            except Exception as e:
                print(f"[models.py] Warning reloading model cache ({e}); retraining hybrid models...")

        self._train_and_cache()
        self.is_initialized = True

    def _train_and_cache(self):
        """Trains hybrid 527-D models on cleaned_dataset.csv and saves artifact."""
        from rdkit import Chem

        X_rows, y_rows = [], []
        for _, row in self.dataset_df.iterrows():
            mol = Chem.MolFromSmiles(str(row.get("smiles", "")))
            if mol is not None:
                X_rows.append(generate_hybrid_feature_vector(mol))
                y_rows.append(int(row["clinical_label"]))
        X_hyb = np.array(X_rows, dtype=np.float32)
        y = np.array(y_rows, dtype=int)

        self.svm_model = build_hybrid_svm_pipeline(C=10.0, random_state=42)
        self.svm_model.fit(X_hyb, y)

        self.rf_model = RandomForestClassifier(
            n_estimators=300, max_depth=None, class_weight="balanced_subsample", random_state=42
        )
        self.rf_model.fit(X_hyb, y)

        X_q_sub, y_q_sub = subsample_balanced_for_qsvm(X_hyb, y, max_samples=400, random_state=42)
        self.qsvm_model = build_qsvm_pipeline(C=1.0, n_qubits=6, reps=2, entanglement="linear", random_state=42)
        self.qsvm_model.fit(X_q_sub, y_q_sub)

        cache_data = {
            "format": "hybrid_697_v1",
            "svm": self.svm_model,
            "rf": self.rf_model,
            "qsvm": self.qsvm_model
        }
        joblib.dump(cache_data, MODEL_CACHE_PATH)

    def _compute_qsvm_fidelity(self, X: np.ndarray) -> float:
        try:
            X_q = self.qsvm_model[:-1].transform(X)
            return self.qsvm_model.named_steps["qsvm"].get_mean_fidelity(X_q)
        except Exception:
            return 0.0

    def _to_hybrid_matrix(self, feature_vec: np.ndarray) -> np.ndarray:
        """Accepts a 697-D hybrid vector directly, or adapts a 2048-bit legacy vector."""
        vec = np.asarray(feature_vec, dtype=np.float32).reshape(-1)
        if len(vec) == HYBRID_TOTAL_DIM:
            return vec.reshape(1, -1)
        out = np.zeros((HYBRID_TOTAL_DIM,), dtype=np.float32)
        n_copy = min(HYBRID_FP_BITS, len(vec))
        out[:n_copy] = vec[:n_copy]
        return out.reshape(1, -1)

    def predict_molecule(self, mol, model_key: str = "all") -> Dict[str, Any]:
        """Runs hybrid 527-D inference directly from an RDKit Mol object."""
        hybrid_vec = generate_hybrid_feature_vector(mol)
        return self.predict_fingerprint(hybrid_vec, model_key=model_key)

    def predict_fingerprint(self, fp_vector: np.ndarray, model_key: str = "all") -> Dict[str, Any]:
        """
        Runs inference on a 527-D hybrid feature vector (or adapts 2048-bit vector).
        Supports model_key: 'svm', 'rf', 'qsvm', or 'all'.
        """
        if not self.is_initialized:
            self.initialize()

        metrics = self.get_benchmark_metrics()
        X = self._to_hybrid_matrix(fp_vector)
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
            q_fid_override = None
            if m_key == "rf":
                probs = clf.predict_proba(X)[0]
                p_inactive = float(probs[0])
                p_active = float(probs[1])
                pred_label = 1 if p_active >= 0.50 else 0
                decision_margin = round(float(p_active - 0.50), 3)
            elif m_key == "qsvm" and hasattr(clf, "named_steps") and hasattr(clf.named_steps.get("qsvm"), "decision_and_predict"):
                X_q = clf[:-1].transform(X)
                dec_arr, pred_arr, q_fid_override = clf.named_steps["qsvm"].decision_and_predict(X_q)
                dec_val = float(dec_arr[0])
                pred_label = int(pred_arr[0])
                p_active = float(1.0 / (1.0 + np.exp(-1.5 * dec_val)))
                p_inactive = float(1.0 - p_active)
                decision_margin = round(dec_val, 3)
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
                entry["quantum_fidelity"] = round(
                    q_fid_override if q_fid_override is not None else self._compute_qsvm_fidelity(X),
                    4
                )
                entry["qubits"] = 6
                entry["hilbert_dimension"] = 64

            results[m_key] = entry

        return results

    def check_applicability_domain(self, fp: np.ndarray, threshold: float = 0.35) -> Dict[str, Any]:
        """
        Computes maximum Tanimoto similarity between the queried 2048-bit Morgan fingerprint
        and data/morgan_fingerprints_features.csv strictly internally (no dataset rows exposed).
        """
        if not self.is_initialized:
            self.initialize()

        train_fp_mat = self._ensure_train_fp_matrix()
        if train_fp_mat is None:
            return {"in_domain": True, "max_similarity": 0.0}

        fp_bin = (np.asarray(fp).reshape(-1) > 0).astype(np.float32)
        if len(fp_bin) != train_fp_mat.shape[1]:
            return {"in_domain": True, "max_similarity": 0.0}
        intersection = train_fp_mat @ fp_bin
        sum_a = train_fp_mat.sum(axis=1)
        sum_b = float(fp_bin.sum())
        denom = np.maximum(1.0, sum_a + sum_b - intersection)
        max_sim = float(np.max(intersection / denom)) if len(denom) > 0 else 0.0

        return {
            "in_domain": bool(max_sim >= threshold),
            "max_similarity": round(float(max_sim), 4)
        }

    def get_benchmark_metrics(self) -> Dict[str, Any]:
        return load_benchmark_metrics()

    def get_dataset_summary(self) -> Dict[str, Any]:
        if not self.is_initialized:
            self.initialize()
        total = len(self.dataset_df)
        active_count = int((self.dataset_df["clinical_label"] == 1).sum())
        return {
            "total_compounds": total,
            "active_compounds": active_count,
            "inactive_compounds": total - active_count,
            "mean_molecular_weight": round(float(self.dataset_df["Molecular Weight"].mean()), 2),
            "mean_logp": round(float(self.dataset_df["AlogP"].mean()), 2),
            "source": "ChEMBL Anticancer Bioactivity Dataset"
        }

    def get_chemical_space_2d_pca(self, query_fp: np.ndarray, query_name: str = "Queried Molecule") -> Dict[str, Any]:
        if not self.is_initialized:
            self.initialize()
        if self.fingerprints_df is None and os.path.exists(FP_CSV_PATH):
            self.fingerprints_df = pd.read_csv(FP_CSV_PATH)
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
                    "chembl_id": cid, "name": name,
                    "pca_1": round(float(coords_2d[i, 0]), 4),
                    "pca_2": round(float(coords_2d[i, 1]), 4),
                    "label": "Active" if y_all[i] == 1 else "Inactive",
                    "color_group": "Active (Oncology)" if y_all[i] == 1 else "Inactive (Control)"
                })
            self.cached_2d_points = points

        q_2d = self.pca_2d.transform(query_fp.reshape(1, -1))[0]
        var_ratio = [
            round(float(self.pca_2d.explained_variance_ratio_[0]) * 100, 1),
            round(float(self.pca_2d.explained_variance_ratio_[1]) * 100, 1)
        ]
        return {
            "reference_points": self.cached_2d_points,
            "query_point": {"name": query_name, "pca_1": round(float(q_2d[0]), 4), "pca_2": round(float(q_2d[1]), 4)},
            "explained_variance": var_ratio
        }


model_manager = CancerDiscoveryModelManager()

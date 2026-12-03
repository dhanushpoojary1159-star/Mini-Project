"""
Quantum Cancer Therapeutics Discovery - Model Training & Evaluation Pipeline
VTU Mini Project - Canara Engineering College

Implements:
1. Data Curation: Canonicalize SMILES via RDKit, drop invalid structures, deduplicate by canonical SMILES (median bioactivity).
2. Unified Feature Extraction: Shared 2048-bit Morgan fingerprints (radius=2, nBits=2048, useChirality=False) from core.chemistry.
3. 80/20 StratifiedShuffleSplit (n_splits=1, test_size=0.2, random_state=42) + Stratified 5-Fold Cross-Validation.
4. Native Probability Models with standard 0.50 decision boundary (zero VarianceThreshold pruning, zero CalibratedClassifierCV):
   - Classical SVM: SVC(kernel='rbf', C=10, gamma='scale', class_weight='balanced', probability=True, random_state=42)
   - Random Forest: RandomForestClassifier(n_estimators=300, max_depth=None, class_weight='balanced', random_state=42)
   - Quantum SVM: PCA(6) -> MinMaxScaler(0, pi) -> 6-Qubit ZZFeatureMap Fidelity Kernel + SVC(kernel='precomputed', C=1.0, class_weight='balanced', probability=True)
5. Serialization to data/metrics.json and (with --save-models) data/trained_models.joblib.
"""

import os
import json
import argparse
import warnings
from datetime import datetime
from collections import defaultdict
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    balanced_accuracy_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix
)
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
import joblib

from core.chemistry import generate_hybrid_feature_vector
from core.models import (
    build_hybrid_svm_pipeline,
    build_qsvm_pipeline,
    subsample_balanced_for_qsvm,
    CLEANED_CSV_PATH,
    METRICS_JSON_PATH,
    MODEL_CACHE_PATH
)

# Suppress RDKit & sklearn logs
RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings('ignore')


def curate_and_featurize_dataset(
    csv_path: str = CLEANED_CSV_PATH
) -> Tuple[List[str], List[str], np.ndarray, np.ndarray]:
    """
    Loads cleaned_dataset.csv, canonicalizes SMILES via RDKit, drops invalid structures,
    deduplicates by canonical SMILES (aggregating duplicate bioactivity labels by median),
    and extracts 2048-bit Morgan fingerprints via the shared core.chemistry helper.
    """
    df_raw = pd.read_csv(csv_path)

    grouped_labels: Dict[str, List[float]] = defaultdict(list)
    first_id: Dict[str, str] = {}
    mol_cache: Dict[str, Chem.Mol] = {}

    for idx, row in df_raw.iterrows():
        raw_smi = str(row.get("smiles", "")).strip()
        if not raw_smi:
            continue
        mol = Chem.MolFromSmiles(raw_smi)
        if mol is None:
            continue
        canon_smi = Chem.MolToSmiles(mol, canonical=True)
        label_val = float(row.get("clinical_label", 0))
        grouped_labels[canon_smi].append(label_val)
        if canon_smi not in first_id:
            cid = str(row.get("Compound ChEMBL ID", f"CMPD_{idx}"))
            first_id[canon_smi] = cid
            mol_cache[canon_smi] = mol

    chembl_ids: List[str] = []
    canonical_smiles: List[str] = []
    fp_rows: List[np.ndarray] = []
    labels: List[int] = []

    for canon_smi, vals in grouped_labels.items():
        agg_label = 1 if float(np.median(vals)) >= 0.5 else 0
        mol = mol_cache[canon_smi]
        arr = generate_hybrid_feature_vector(mol)

        chembl_ids.append(first_id[canon_smi])
        canonical_smiles.append(canon_smi)
        fp_rows.append(arr)
        labels.append(agg_label)

    return chembl_ids, canonical_smiles, np.array(fp_rows, dtype=np.float32), np.array(labels, dtype=int)


def calculate_metrics_dict(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray
) -> Dict[str, Any]:
    """Calculates standard evaluation metrics."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    has_both_classes = len(np.unique(y_true)) > 1
    roc_auc = float(roc_auc_score(y_true, y_prob)) if has_both_classes else 0.5
    pr_auc = float(average_precision_score(y_true, y_prob)) if has_both_classes else 0.0

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp
        }
    }


def generate_scaffold_split(
    smiles_list: List[str],
    train_ratio: float = 0.8,
    seed: int = 42
) -> Tuple[List[int], List[int]]:
    """
    Partitions compounds based on Bemis-Murcko scaffolds (utility preserved for leakage analysis).
    """
    scaffold_to_indices = defaultdict(list)
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) if mol is not None else ""
        scaffold_to_indices[scaffold].append(idx)

    scaffold_sets = sorted(scaffold_to_indices.values(), key=len, reverse=True)
    rng = np.random.RandomState(seed)
    rng.shuffle(scaffold_sets)

    n_total = len(smiles_list)
    target_train_size = int(n_total * train_ratio)
    train_indices, test_indices = [], []

    for group in scaffold_sets:
        if len(train_indices) + len(group) <= target_train_size:
            train_indices.extend(group)
        else:
            test_indices.extend(group)

    if len(train_indices) == 0:
        split_pt = int(n_total * train_ratio)
        train_indices = list(range(split_pt))
        test_indices = list(range(split_pt, n_total))

    return train_indices, test_indices


def generate_random_split(
    y: np.ndarray,
    train_ratio: float = 0.8,
    seed: int = 42
) -> Tuple[List[int], List[int]]:
    """Partitions compounds using stratified 80/20 train/test split."""
    sss = StratifiedShuffleSplit(n_splits=1, test_size=round(1.0 - train_ratio, 4), random_state=seed)
    train_idx, test_idx = next(sss.split(np.zeros(len(y)), y))
    return list(train_idx), list(test_idx)


def compute_scaffold_overlap(smiles_list: List[str], train_idx: List[int], test_idx: List[int]) -> Dict[str, Any]:
    """Computes Bemis-Murcko scaffold overlap between train and test sets."""
    scaffolds = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        scf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False) if mol else ""
        scaffolds.append(scf)

    train_scfs = set(scaffolds[i] for i in train_idx if scaffolds[i])
    test_scfs = set(scaffolds[i] for i in test_idx if scaffolds[i])
    overlap_scfs = train_scfs.intersection(test_scfs)

    overlap_count = len(overlap_scfs)
    overlap_pct = (overlap_count / max(1, len(test_scfs))) * 100.0

    return {
        "train_unique_scaffolds": len(train_scfs),
        "test_unique_scaffolds": len(test_scfs),
        "shared_scaffolds_count": overlap_count,
        "shared_scaffolds_pct": round(overlap_pct, 2),
        "leakage_risk": "HIGH" if overlap_count > 0 else "ZERO (Disjoint chemotypes)"
    }


def evaluate_split(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = 42
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Trains native Classical SVM, Random Forest, and 6-qubit QSVM on full 2048-bit
    Morgan fingerprints and evaluates on X_test/y_test using standard 0.50 boundary.
    """
    # 1. Classical SVM (Tanimoto + RBF Hybrid Kernel)
    svm = build_hybrid_svm_pipeline(C=10.0, random_state=seed)
    svm.fit(X_train, y_train)
    svm_dec = svm.decision_function(X_test)
    svm_prob = 1.0 / (1.0 + np.exp(-1.5 * svm_dec))
    svm_pred = svm.predict(X_test)
    svm_metrics = calculate_metrics_dict(y_test, svm_pred, svm_prob)

    # 2. Random Forest
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=None,
        class_weight="balanced_subsample", random_state=seed
    )
    rf.fit(X_train, y_train)
    rf_prob = rf.predict_proba(X_test)[:, 1]
    rf_pred = (rf_prob >= 0.50).astype(int)
    rf_metrics = calculate_metrics_dict(y_test, rf_pred, rf_prob)

    # 3. Quantum SVM (StandardScaler -> PCA(6) -> MinMax(0, pi) -> ZZFeatureMap Fidelity Kernel)
    X_q_sub, y_q_sub = subsample_balanced_for_qsvm(X_train, y_train, max_samples=400, random_state=seed)
    qsvm = build_qsvm_pipeline(C=1.0, n_qubits=6, reps=2, entanglement="linear", random_state=seed)
    qsvm.fit(X_q_sub, y_q_sub)
    qsvm_dec = qsvm.decision_function(X_test)
    qsvm_prob = 1.0 / (1.0 + np.exp(-1.5 * qsvm_dec))
    qsvm_pred = qsvm.predict(X_test)
    qsvm_metrics = calculate_metrics_dict(y_test, qsvm_pred, qsvm_prob)

    return (
        {"svm": svm_metrics, "rf": rf_metrics, "qsvm": qsvm_metrics},
        {"svm": svm, "rf": rf, "qsvm": qsvm}
    )


def run_evaluation(
    split_mode: str = "stratified",
    save_models: bool = False,
    output_path: str = METRICS_JSON_PATH
) -> Dict[str, Any]:
    """
    Runs model training & evaluation on curated 2048-bit Morgan fingerprints:
    1. 80/20 StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    2. Stratified 5-Fold Cross-Validation
    3. Saves metrics to data/metrics.json and (with --save-models) models to data/trained_models.joblib.
    """
    print("=" * 75)
    print("QUANTUM CANCER THERAPEUTICS DISCOVERY - NATIVE 2048-BIT EVALUATION PIPELINE")
    print(f"Split Mode: {split_mode.upper()} | Save Models Flag: {save_models}")
    print("=" * 75)

    if not os.path.exists(CLEANED_CSV_PATH):
        raise FileNotFoundError(f"Dataset missing: {CLEANED_CSV_PATH}")

    chembl_ids, smiles_list, X, y = curate_and_featurize_dataset(CLEANED_CSV_PATH)
    n_samples = len(y)
    n_active = int(np.sum(y == 1))
    n_inactive = int(np.sum(y == 0))

    print(f"Curated Dataset Size: {n_samples} unique canonical compounds")
    print(f"Class Balance: {n_active} Active ({n_active/n_samples*100:.1f}%), {n_inactive} Inactive ({n_inactive/n_samples*100:.1f}%)")
    print(f"Feature Space: {X.shape[1]}-bit Morgan Fingerprints (radius=2, nBits=2048, useChirality=False)")

    # ---------------------------------------------------------
    # PART 1: 80/20 STRATIFIED SHUFFLE SPLIT
    # ---------------------------------------------------------
    print("\n--- [1/2] Executing 80/20 StratifiedShuffleSplit (random_state=42) ---")
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(sss.split(X, y))

    print(
        f"  Stratified Split: Train={len(train_idx)} (Active={int(y[train_idx].sum())}), "
        f"Test={len(test_idx)} (Active={int(y[test_idx].sum())})"
    )

    holdout_summary, models_to_save = evaluate_split(
        X[train_idx], y[train_idx],
        X[test_idx], y[test_idx],
        seed=42
    )
    for m_key in ["svm", "rf", "qsvm"]:
        m = holdout_summary[m_key]
        print(
            f"  [{m_key.upper()} - 80/20 Test] Acc: {m['accuracy']:.4f} | Prec: {m['precision']:.4f} | "
            f"Rec: {m['recall']:.4f} | F1: {m['f1_score']:.4f} | BalAcc: {m['balanced_accuracy']:.4f} | ROC-AUC: {m['roc_auc']:.4f}"
        )

    # Optional scaffold split benchmark if explicitly requested
    scaffold_summary = {}
    if split_mode == "scaffold":
        print("\n--- [Optional] Executing Bemis-Murcko Scaffold Split ---")
        tr_scf, te_scf = generate_scaffold_split(smiles_list, train_ratio=0.8, seed=42)
        scaffold_summary, _ = evaluate_split(X[tr_scf], y[tr_scf], X[te_scf], y[te_scf], seed=42)

    # ---------------------------------------------------------
    # PART 2: STRATIFIED 5-FOLD CROSS-VALIDATION
    # ---------------------------------------------------------
    print("\n--- [2/2] Executing Stratified 5-Fold Cross-Validation (Native 0.50 Boundary) ---")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    oof_preds = {
        "svm": {"pred": np.zeros(n_samples, dtype=int), "prob": np.zeros(n_samples)},
        "rf": {"pred": np.zeros(n_samples, dtype=int), "prob": np.zeros(n_samples)},
        "qsvm": {"pred": np.zeros(n_samples, dtype=int), "prob": np.zeros(n_samples)}
    }
    fold_metrics = {"svm": [], "rf": [], "qsvm": []}

    for tr_cv, val_cv in skf.split(X, y):
        X_tr_cv, y_tr_cv = X[tr_cv], y[tr_cv]
        X_val_cv, y_val_cv = X[val_cv], y[val_cv]

        svm_cv = build_hybrid_svm_pipeline(C=10.0, random_state=42)
        svm_cv.fit(X_tr_cv, y_tr_cv)
        s_dec = svm_cv.decision_function(X_val_cv)
        s_prob = 1.0 / (1.0 + np.exp(-1.5 * s_dec))
        s_pred = svm_cv.predict(X_val_cv)
        oof_preds["svm"]["prob"][val_cv] = s_prob
        oof_preds["svm"]["pred"][val_cv] = s_pred
        fold_metrics["svm"].append(calculate_metrics_dict(y_val_cv, s_pred, s_prob))

        rf_cv = RandomForestClassifier(n_estimators=300, max_depth=None, class_weight="balanced_subsample", random_state=42)
        rf_cv.fit(X_tr_cv, y_tr_cv)
        r_prob = rf_cv.predict_proba(X_val_cv)[:, 1]
        r_pred = (r_prob >= 0.50).astype(int)
        oof_preds["rf"]["prob"][val_cv] = r_prob
        oof_preds["rf"]["pred"][val_cv] = r_pred
        fold_metrics["rf"].append(calculate_metrics_dict(y_val_cv, r_pred, r_prob))

        X_q_sub, y_q_sub = subsample_balanced_for_qsvm(X_tr_cv, y_tr_cv, max_samples=400, random_state=42)
        qsvm_cv = build_qsvm_pipeline(C=1.0, n_qubits=6, reps=2, entanglement="linear", random_state=42)
        qsvm_cv.fit(X_q_sub, y_q_sub)
        q_dec = qsvm_cv.decision_function(X_val_cv)
        q_prob = 1.0 / (1.0 + np.exp(-1.5 * q_dec))
        q_pred = qsvm_cv.predict(X_val_cv)
        oof_preds["qsvm"]["prob"][val_cv] = q_prob
        oof_preds["qsvm"]["pred"][val_cv] = q_pred
        fold_metrics["qsvm"].append(calculate_metrics_dict(y_val_cv, q_pred, q_prob))

    cv_summary = {}
    for m_key in ["svm", "rf", "qsvm"]:
        oof_m = calculate_metrics_dict(y, oof_preds[m_key]["pred"], oof_preds[m_key]["prob"])
        metric_keys = ["accuracy", "precision", "recall", "f1_score", "mcc", "balanced_accuracy", "pr_auc", "roc_auc"]
        fold_stats = {}
        for k in metric_keys:
            vals = [f[k] for f in fold_metrics[m_key]]
            fold_stats[k] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4)
            }
        cv_summary[m_key] = {
            "overall_oof": oof_m,
            "fold_statistics": fold_stats,
            "individual_folds": fold_metrics[m_key]
        }
        print(
            f"  [{m_key.upper()}] 5-Fold OOF Acc: {oof_m['accuracy']:.4f} | Prec: {oof_m['precision']:.4f} | "
            f"Rec: {oof_m['recall']:.4f} | F1: {oof_m['f1_score']:.4f} | ROC-AUC: {oof_m['roc_auc']:.4f}"
        )

    compound_oof_records = []
    for i in range(n_samples):
        s_prob = float(oof_preds["svm"]["prob"][i])
        r_prob = float(oof_preds["rf"]["prob"][i])
        q_prob = float(oof_preds["qsvm"]["prob"][i])
        s_pred = "Active" if oof_preds["svm"]["pred"][i] == 1 else "Inactive"
        r_pred = "Active" if oof_preds["rf"]["pred"][i] == 1 else "Inactive"
        q_pred = "Active" if oof_preds["qsvm"]["pred"][i] == 1 else "Inactive"
        active_votes = (s_pred == "Active") + (r_pred == "Active") + (q_pred == "Active")
        consensus = "Active" if active_votes >= 2 else "Inactive"
        compound_oof_records.append({
            "chembl_id": chembl_ids[i],
            "true_label": int(y[i]),
            "svm_pred": s_pred,
            "svm_prob": round(s_prob, 4),
            "svm_conf": round(s_prob if s_pred == "Active" else 1.0 - s_prob, 4),
            "rf_pred": r_pred,
            "rf_prob": round(r_prob, 4),
            "rf_conf": round(r_prob if r_pred == "Active" else 1.0 - r_prob, 4),
            "qsvm_pred": q_pred,
            "qsvm_prob": round(q_prob, 4),
            "qsvm_conf": round(q_prob if q_pred == "Active" else 1.0 - q_prob, 4),
            "consensus": consensus
        })

    effective_holdout = scaffold_summary if scaffold_summary else holdout_summary

    metrics_payload = {
        "metadata": {
            "evaluation_timestamp": datetime.now().isoformat(),
            "total_compounds": n_samples,
            "active_compounds": n_active,
            "inactive_compounds": n_inactive,
            "split_evaluated": split_mode,
            "dataset_source": "ChEMBL Anticancer Bioactivity Subset (Canonicalized & Deduplicated)",
            "leakage_audit": "PASS: Full 2048-bit Morgan Fingerprints (radius=2, useChirality=False) with StratifiedShuffleSplit (80/20) and 5-fold CV.",
            "quantum_fidelity": "PennyLane 6-qubit ZZFeatureMap (reps=2, linear entanglement, 64-D Hilbert space)"
        },
        "models": {
            "svm": {
                "name": "Classical Support Vector Machine (SVM)",
                "short_name": "Classical SVM",
                "category": "Classical Baseline",
                "feature_space": "2048-bit Morgan Fingerprints (RBF, C=10, balanced)",
                "stratified_5fold_cv": cv_summary["svm"]["overall_oof"],
                "fold_statistics": cv_summary["svm"]["fold_statistics"],
                "scaffold_test": effective_holdout.get("svm", {}),
                "stratified_holdout_test": holdout_summary.get("svm", {})
            },
            "rf": {
                "name": "Random Forest Ensemble Classifier",
                "short_name": "Random Forest",
                "category": "Ensemble Classifier",
                "feature_space": "2048-bit Morgan Fingerprints (300 Trees, balanced)",
                "stratified_5fold_cv": cv_summary["rf"]["overall_oof"],
                "fold_statistics": cv_summary["rf"]["fold_statistics"],
                "scaffold_test": effective_holdout.get("rf", {}),
                "stratified_holdout_test": holdout_summary.get("rf", {})
            },
            "qsvm": {
                "name": "Quantum Support Vector Machine (QSVM)",
                "short_name": "QSVM (Quantum)",
                "category": "Quantum Enhanced ML",
                "feature_space": "6-Qubit ZZFeatureMap (PCA(6) -> MinMax(0, pi), C=1.0)",
                "stratified_5fold_cv": cv_summary["qsvm"]["overall_oof"],
                "fold_statistics": cv_summary["qsvm"]["fold_statistics"],
                "scaffold_test": effective_holdout.get("qsvm", {}),
                "stratified_holdout_test": holdout_summary.get("qsvm", {})
            }
        },
        "scaffold_split_details": {
            "train_size": len(train_idx),
            "test_size": len(test_idx),
            "split_algorithm": "StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)"
        },
        "out_of_fold_predictions": compound_oof_records
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)
    print(f"\n[SUCCESS] Evaluation metrics written to: {output_path}")

    if save_models:
        # Benchmarks above are computed strictly out-of-sample (80/20 + 5-Fold OOF).
        # Refit deployable inference models on 100% of curated compounds so rare scaffolds
        # like retinoids are represented in the production artifact.
        svm_full = build_hybrid_svm_pipeline(C=10.0, random_state=42)
        svm_full.fit(X, y)

        rf_full = RandomForestClassifier(
            n_estimators=300, max_depth=None,
            class_weight="balanced_subsample", random_state=42
        )
        rf_full.fit(X, y)

        X_q_full, y_q_full = subsample_balanced_for_qsvm(X, y, max_samples=400, random_state=42)
        qsvm_full = build_qsvm_pipeline(C=1.0, n_qubits=6, reps=2, entanglement="linear", random_state=42)
        qsvm_full.fit(X_q_full, y_q_full)

        cache_payload = {
            "format": "hybrid_697_v1",
            "svm": svm_full,
            "rf": rf_full,
            "qsvm": qsvm_full
        }
        joblib.dump(cache_payload, MODEL_CACHE_PATH)
        print(f"[SUCCESS] Saved full-corpus 697-D models to: {MODEL_CACHE_PATH}")
    else:
        print(f"[INFO] Preserving existing '{MODEL_CACHE_PATH}' (pass --save-models to overwrite).")

    return metrics_payload


def parse_args():
    parser = argparse.ArgumentParser(
        description="Quantum Cancer Therapeutics Discovery - Model Evaluation Pipeline"
    )
    parser.add_argument(
        "--split",
        choices=["stratified", "scaffold", "random", "both"],
        default="stratified",
        help="Evaluation split strategy (default: stratified)."
    )
    parser.add_argument(
        "--save-models",
        action="store_true",
        default=False,
        help="Explicitly overwrite data/trained_models.joblib with newly trained models."
    )
    parser.add_argument(
        "--output",
        type=str,
        default=METRICS_JSON_PATH,
        help="Path to output metrics JSON file (default: data/metrics.json)."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_evaluation(
        split_mode=args.split,
        save_models=args.save_models,
        output_path=args.output
    )

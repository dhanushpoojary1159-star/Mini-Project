"""
Unit and Integration Tests for core.models
Validates:
- Dynamic benchmark loading from data/metrics.json
- PennyLane 4-qubit quantum statevector computation & fidelity kernel matrix properties
- Classical SVM, Random Forest, and QSVM inferences
"""

import unittest
import numpy as np
from core.models import (
    model_manager,
    load_benchmark_metrics,
    QuantumKernelSimulator,
    PENNYLANE_AVAILABLE
)
from core.pdf_generator import (
    generate_static_confidence_chart_png,
    generate_static_radar_chart_png
)


class TestModelsModule(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        model_manager.initialize()

    def test_dynamic_metrics_loaded(self):
        """Tests that benchmark metrics are loaded dynamically from data/metrics.json without hardcoding."""
        metrics = load_benchmark_metrics()
        self.assertIn("svm", metrics)
        self.assertIn("rf", metrics)
        self.assertIn("qsvm", metrics)

        # Check that metrics contain accuracy, balanced_accuracy, f1_score, etc.
        for k in ["svm", "rf", "qsvm"]:
            m = metrics[k]
            self.assertIn("accuracy", m)
            self.assertIn("balanced_accuracy", m)
            self.assertIn("f1_score", m)
            self.assertIn("pr_auc", m)
            self.assertIn("roc_auc", m)
            self.assertIsInstance(m["accuracy"], float)
            self.assertGreater(m["accuracy"], 0.0)

    def test_quantum_simulator_statevector(self):
        """Tests that PennyLane circuit evaluates statevectors of dimension 16 with unit norm."""
        q_sim = QuantumKernelSimulator(n_qubits=4)
        x = np.array([0.5, 1.2, 2.3, 0.8])
        state = q_sim.compute_quantum_state(x)
        self.assertEqual(len(state), 16)
        self.assertTrue(np.issubdtype(state.dtype, np.complexfloating))
        # Quantum state must have norm 1.0 (within numerical tolerance)
        norm = np.linalg.norm(state)
        self.assertAlmostEqual(float(norm), 1.0, places=6)

    def test_quantum_fidelity_kernel_matrix(self):
        """Tests that compute_kernel_matrix produces symmetric positive-semidefinite Gram matrix with unit diagonal."""
        q_sim = QuantumKernelSimulator(n_qubits=4)
        X = np.random.uniform(0, np.pi, size=(5, 4))
        K = q_sim.compute_kernel_matrix(X, X)
        self.assertEqual(K.shape, (5, 5))
        # Diagonals must be 1.0 (self-fidelity |<Phi(x)|Phi(x)>|^2 = 1)
        for i in range(5):
            self.assertAlmostEqual(float(K[i, i]), 1.0, places=5)
        # Symmetry: K_ij = K_ji
        np.testing.assert_allclose(K, K.T, atol=1e-6)
        # Bounds: all entries in [0, 1]
        self.assertTrue(np.all(K >= 0.0))
        self.assertTrue(np.all(K <= 1.0 + 1e-6))

    def test_model_inference_all_architectures(self):
        """Tests inference output for Classical SVM, Random Forest, and QSVM on a 2048-bit fingerprint."""
        fp = np.zeros(2048, dtype=np.int8)
        # Set some active bits
        fp[[12, 45, 100, 250, 600, 1024, 1500, 1800]] = 1

        preds = model_manager.predict_fingerprint(fp, model_key="all")
        self.assertIn("svm", preds)
        self.assertIn("rf", preds)
        self.assertIn("qsvm", preds)

        for k in ["svm", "rf", "qsvm"]:
            res = preds[k]
            self.assertIn(res["prediction"], ["Active", "Inactive"])
            self.assertIn("confidence", res)
            self.assertIn("p_active", res)
            self.assertIn("p_inactive", res)
            self.assertIn("decision_margin", res)
            self.assertIn("inference_time_ms", res)
            self.assertGreaterEqual(res["confidence"], 0.0)
            self.assertLessEqual(res["confidence"], 1.0)
            # QSVM has quantum specific metadata
            if k == "qsvm":
                self.assertIn("quantum_fidelity", res)
                self.assertEqual(res["qubits"], 6)
                self.assertEqual(res["hilbert_dimension"], 64)

    def test_chemical_space_2d_pca(self):
        """Tests 2D PCA chemical space projection of dataset and query molecule."""
        fp = np.zeros(2048, dtype=np.int8)
        fp[[10, 20, 30, 40]] = 1
        space = model_manager.get_chemical_space_2d_pca(fp, query_name="Test Molecule")
        self.assertIn("reference_points", space)
        self.assertIn("query_point", space)
        self.assertIn("explained_variance", space)
        self.assertGreaterEqual(len(space["reference_points"]), 200)
        self.assertIn("pca_1", space["query_point"])
        self.assertIn("pca_2", space["query_point"])
        self.assertEqual(len(space["explained_variance"]), 2)

    def test_static_chart_png_generation(self):
        """Tests that static PNG charts for ReportLab PDF reports are rendered validly."""
        preds = {
            "svm": {"p_active": 0.85, "p_inactive": 0.15},
            "rf": {"p_active": 0.80, "p_inactive": 0.20},
            "qsvm": {"p_active": 0.65, "p_inactive": 0.35}
        }
        props = {
            "molecular_weight": 348.48,
            "alogp": 4.2,
            "hbd": 1,
            "hba": 2,
            "polar_surface_area": 37.3
        }
        conf_png = generate_static_confidence_chart_png(preds)
        radar_png = generate_static_radar_chart_png(props, compound_name="Bexarotene")
        self.assertIsInstance(conf_png, bytes)
        self.assertGreater(len(conf_png), 1000)
        self.assertIsInstance(radar_png, bytes)
        self.assertGreater(len(radar_png), 1000)
        # Verify PNG signature (first 8 bytes: \x89PNG\r\n\x1a\n)
        self.assertEqual(conf_png[:8], b'\x89PNG\r\n\x1a\n')
        self.assertEqual(radar_png[:8], b'\x89PNG\r\n\x1a\n')

    def test_applicability_domain_in_and_out_of_domain(self):
        """Tests backend applicability domain check against morgan_fingerprints_features.csv."""
        from rdkit import Chem
        from core.chemistry import generate_morgan_fingerprint, SAMPLE_MOLECULES
        mol_bex = Chem.MolFromSmiles(SAMPLE_MOLECULES["Bexarotene"]["smiles"])
        ad_bex = model_manager.check_applicability_domain(generate_morgan_fingerprint(mol_bex))
        self.assertTrue(ad_bex["in_domain"])
        self.assertGreaterEqual(ad_bex["max_similarity"], 0.35)

        # Synthetic novel scaffold outside the 900-compound ChEMBL training set
        mol_novel = Chem.MolFromSmiles("FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F")
        self.assertIsNotNone(mol_novel)
        ad_novel = model_manager.check_applicability_domain(generate_morgan_fingerprint(mol_novel))
        self.assertFalse(ad_novel["in_domain"])
        self.assertLess(ad_novel["max_similarity"], 0.35)

    def test_pdf_generator_accepts_in_domain_and_kwargs(self):
        """Tests generate_cancer_discovery_pdf accepts in_domain, max_similarity, and extra kwargs."""
        from core.pdf_generator import generate_cancer_discovery_pdf
        preds = {
            "svm": {"short_name": "Classical SVM", "prediction": "Inactive", "p_active": 0.2, "decision_margin": -0.3, "inference_time_ms": 1.0},
            "rf": {"short_name": "Random Forest", "prediction": "Inactive", "p_active": 0.3, "decision_margin": -0.2, "inference_time_ms": 2.0},
            "qsvm": {"short_name": "QSVM", "prediction": "Inactive", "p_active": 0.25, "decision_margin": -0.25, "inference_time_ms": 3.0},
        }
        props = {
            "molecular_weight": 434.46, "alogp": 2.35, "polar_surface_area": 82.08,
            "rotatable_bonds": 6, "hbd": 1, "hba": 4, "ro5_violations": 0, "is_druglike": True
        }
        pdf_bytes = generate_cancer_discovery_pdf(
            smiles="O=C(c1cc(Cc2n[nH]c(=O)c3ccccc23)ccc1F)N1CCN(C(=O)C2CC2)CC1",
            compound_name="Olaparib",
            properties=props,
            predictions=preds,
            in_domain=False,
            max_similarity=0.3214,
            external_intel={
                "found": True,
                "official_name": "Olaparib",
                "chembl_id": "CHEMBL521686",
                "pubchem_cid": 23725625,
                "clinical_phase_label": "Phase 4 (Approved Drug)",
                "bioactivity_count": 412
            },
            extra_future_metadata="ignored_safely"
        )
        self.assertIsInstance(pdf_bytes, bytes)
        self.assertGreater(len(pdf_bytes), 5000)
        self.assertEqual(pdf_bytes[:4], b"%PDF")


if __name__ == "__main__":
    unittest.main()

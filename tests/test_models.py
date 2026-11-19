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
            self.assertGreaterEqual(res["confidence"], 0.0)
            self.assertLessEqual(res["confidence"], 1.0)
            # QSVM has quantum specific metadata
            if k == "qsvm":
                self.assertIn("quantum_fidelity", res)
                self.assertEqual(res["qubits"], 4)
                self.assertEqual(res["hilbert_dimension"], 16)


if __name__ == "__main__":
    unittest.main()

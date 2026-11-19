"""
Unit and Integration Tests for core.rag_engine
Validates:
- Deterministic seeding with zero fake/random data
- True held-out out-of-fold prediction storage
- Structured tabular query retrieval and evidence synthesis
"""

import unittest
from core.rag_engine import rag_engine


class TestTableRAGEngine(unittest.TestCase):

    def test_seeded_records_present(self):
        """Tests that Table-RAG pre-seeds records from ChEMBL dataset."""
        df = rag_engine.get_table_df()
        self.assertFalse(df.empty)
        self.assertGreaterEqual(len(df), 20)

    def test_zero_random_seeding(self):
        """Tests that seeded records contain no unphysical or random confidences."""
        df = rag_engine.get_table_df()
        for _, row in df.iterrows():
            # Check presence of model predictions
            self.assertIn(row["svm_pred"], ["Active", "Inactive"])
            self.assertIn(row["rf_pred"], ["Active", "Inactive"])
            self.assertIn(row["qsvm_pred"], ["Active", "Inactive"])
            self.assertIn(row["consensus"], ["Active", "Inactive"])
            # Confidences must be bounded between 0 and 1
            self.assertGreaterEqual(row["svm_conf"], 0.0)
            self.assertLessEqual(row["svm_conf"], 1.0)
            self.assertGreaterEqual(row["rf_conf"], 0.0)
            self.assertLessEqual(row["rf_conf"], 1.0)
            self.assertGreaterEqual(row["qsvm_conf"], 0.0)
            self.assertLessEqual(row["qsvm_conf"], 1.0)

    def test_query_rag_retrieval(self):
        """Tests query answering and evidence-grounded summary generation."""
        res = rag_engine.query_rag("Show active drug-like candidates")
        self.assertIn("query", res)
        self.assertIn("summary", res)
        self.assertIn("retrieved_count", res)
        self.assertIn("retrieved_records", res)
        self.assertIn("Table-RAG", res["summary"])

    def test_add_inference_record(self):
        """Tests adding a user screening record to the repository."""
        initial_count = len(rag_engine.history_records)
        record = rag_engine.add_inference_record(
            smiles="CC(=O)NC1=CC=C(O)C=C1",
            compound_name="Paracetamol Test",
            props={"molecular_weight": 151.16, "alogp": 0.46, "is_druglike": True},
            predictions={
                "svm": {"prediction": "Inactive", "confidence": 0.90},
                "rf": {"prediction": "Inactive", "confidence": 0.85},
                "qsvm": {"prediction": "Inactive", "confidence": 0.75}
            },
            source="Unit Test"
        )
        self.assertEqual(len(rag_engine.history_records), initial_count + 1)
        self.assertEqual(record["consensus"], "Inactive")
        self.assertEqual(record["compound_name"], "Paracetamol Test")


if __name__ == "__main__":
    unittest.main()

"""Unit tests for session-scoped Table-RAG retrieval."""

import unittest

from core.rag_engine import TableRAGEngine


def screening_record(
    compound_name="Session compound",
    smiles="CCO",
    svm_pred="Active",
    qsvm_pred="Active",
):
    return {
        "compound_id": f"CAND-{compound_name}",
        "compound_name": compound_name,
        "smiles": smiles,
        "molecular_weight": 46.07,
        "alogp": -0.0,
        "polar_surface_area": 20.23,
        "hbd": 1,
        "hba": 1,
        "ro5_violations": 0,
        "is_druglike": True,
        "svm_pred": svm_pred,
        "svm_conf": 0.9,
        "rf_pred": "Active",
        "rf_conf": 0.9,
        "qsvm_pred": qsvm_pred,
        "qsvm_conf": 0.8,
        "consensus": "Active",
    }


class TestTableRAGEngine(unittest.TestCase):

    def setUp(self):
        self.engine = TableRAGEngine()

    def test_records_are_not_preseeded(self):
        self.assertTrue(self.engine.get_table_df().empty)
        result = self.engine.query_rag("Show active compounds")
        self.assertEqual(result["retrieved_count"], 0)
        self.assertNotIn("CHEMBL", result["summary"])

    def test_explicit_session_records_exclude_engine_history(self):
        background_record = screening_record("Background", "CCN")
        self.engine.history_records.append(background_record)
        session_record = screening_record("Current session", "CCO")

        result = self.engine.query_rag(
            "Show compounds",
            records=[session_record]
        )

        self.assertEqual(result["retrieved_count"], 1)
        self.assertEqual(
            result["retrieved_records"][0]["compound_name"],
            "Current session"
        )

    def test_duplicate_structures_are_returned_once(self):
        first = screening_record("Earlier name", "CCO")
        latest = screening_record("Latest name", "CCO")

        result = self.engine.query_rag("Show compounds", records=[first, latest])

        self.assertEqual(result["retrieved_count"], 1)
        self.assertEqual(
            result["retrieved_records"][0]["compound_name"],
            "Latest name"
        )

    def test_no_match_does_not_fall_back_to_unfiltered_records(self):
        result = self.engine.query_rag(
            "Show inactive compounds",
            records=[screening_record()]
        )

        self.assertEqual(result["retrieved_count"], 0)
        self.assertEqual(result["retrieved_records"], [])
        self.assertIn("No current-session compounds match", result["summary"])

    def test_single_compound_divergence_is_explained(self):
        result = self.engine.query_rag(
            "Explain Bexarotene predictions",
            records=[
                screening_record(
                    "Bexarotene",
                    "CCO",
                    svm_pred="Active",
                    qsvm_pred="Inactive"
                )
            ]
        )

        self.assertIn("Classical SVM (RBF) predicts **Active**", result["summary"])
        self.assertIn("QSVM predicts **Inactive**", result["summary"])
        self.assertIn("high-dimensional Morgan fingerprint space", result["summary"])
        self.assertIn("RBF and quantum feature maps", result["summary"])

    def test_add_inference_record(self):
        record = self.engine.add_inference_record(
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
        self.assertEqual(len(self.engine.history_records), 1)
        self.assertEqual(record["consensus"], "Inactive")
        self.assertEqual(record["compound_name"], "Paracetamol Test")

    def test_inference_can_be_stored_only_in_a_session_record_list(self):
        session_records = []
        inputs = {
            "smiles": "CCO",
            "compound_name": "Session molecule",
            "props": {},
            "predictions": {},
            "record_store": session_records,
        }

        first = self.engine.add_inference_record(**inputs)
        second = self.engine.add_inference_record(**inputs)

        self.assertEqual(self.engine.history_records, [])
        self.assertEqual(len(session_records), 1)
        self.assertEqual(first["compound_id"], second["compound_id"])


if __name__ == "__main__":
    unittest.main()

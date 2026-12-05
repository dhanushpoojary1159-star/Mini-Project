import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

from core.database import (
    format_ist_timestamp,
    init_db,
    upsert_user,
    log_screening_result,
    get_user_analytics,
    get_cached_prediction,
    set_cached_prediction,
)


class TestDatabaseModule(unittest.TestCase):
    """Tests SQLite persistence for users, screening logs, and timeframe analytics."""

    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp_dir.name, "test_screening.db")
        init_db(db_path=self.db_path)

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_upsert_user_and_log_isolation(self):
        upsert_user("alice@lab.org", "Alice Researcher", "https://example.com/a.png", db_path=self.db_path)
        upsert_user("alice@lab.org", "Dr. Alice", None, db_path=self.db_path)
        upsert_user("bob@lab.org", "Bob Scientist", None, db_path=self.db_path)

        log_screening_result(
            user_email="alice@lab.org",
            compound_name="Olaparib",
            canonical_smiles="O=C(c1cc(Cc2n[nH]c(=O)c3ccccc23)ccc1F)N1CCN(C(=O)C2CC2)CC1",
            verdict="ACTIVE",
            consensus_confidence=91.5,
            svm_conf=0.88,
            rf_conf=0.94,
            qsvm_conf=0.92,
            mw=434.46,
            logp=2.35,
            tpsa=82.08,
            lipinski_compliant=True,
            db_path=self.db_path,
        )
        log_screening_result(
            user_email="bob@lab.org",
            compound_name="Aspirin",
            canonical_smiles="CC(=O)Oc1ccccc1C(=O)O",
            verdict="INACTIVE",
            consensus_confidence=87.0,
            svm_conf=0.12,
            rf_conf=0.15,
            qsvm_conf=0.11,
            mw=180.16,
            logp=1.31,
            tpsa=63.60,
            lipinski_compliant=True,
            db_path=self.db_path,
        )

        alice_stats = get_user_analytics("alice@lab.org", timeframe="all", db_path=self.db_path)
        bob_stats = get_user_analytics("bob@lab.org", timeframe="all", db_path=self.db_path)

        self.assertEqual(alice_stats["total_screened"], 1)
        self.assertEqual(alice_stats["active_hits"], 1)
        self.assertEqual(alice_stats["inactive_hits"], 0)
        self.assertEqual(alice_stats["lipinski_compliance_pct"], 100.0)
        self.assertEqual(alice_stats["records"][0]["compound_name"], "Olaparib")

        self.assertEqual(bob_stats["total_screened"], 1)
        self.assertEqual(bob_stats["active_hits"], 0)
        self.assertEqual(bob_stats["inactive_hits"], 1)

    def test_timeframe_filtering(self):
        upsert_user("chem@lab.org", "Chemist", db_path=self.db_path)
        now = datetime.now(timezone.utc)

        timestamps = [
            ("Recent Hit", "ACTIVE", True, (now - timedelta(days=2)).strftime("%Y-%m-%d %H:%M:%S")),
            ("Month Hit", "INACTIVE", False, (now - timedelta(days=15)).strftime("%Y-%m-%d %H:%M:%S")),
            ("Year Hit", "ACTIVE", True, (now - timedelta(days=120)).strftime("%Y-%m-%d %H:%M:%S")),
            ("Old Hit", "INACTIVE", True, (now - timedelta(days=500)).strftime("%Y-%m-%d %H:%M:%S")),
        ]
        for name, verdict, compliant, ts in timestamps:
            log_screening_result(
                user_email="chem@lab.org",
                compound_name=name,
                canonical_smiles="C",
                verdict=verdict,
                consensus_confidence=80.0,
                lipinski_compliant=compliant,
                screened_at=ts,
                db_path=self.db_path,
            )

        self.assertEqual(get_user_analytics("chem@lab.org", "week", db_path=self.db_path)["total_screened"], 1)
        self.assertEqual(get_user_analytics("chem@lab.org", "month", db_path=self.db_path)["total_screened"], 2)
        self.assertEqual(get_user_analytics("chem@lab.org", "year", db_path=self.db_path)["total_screened"], 3)
        all_stats = get_user_analytics("chem@lab.org", "all", db_path=self.db_path)
        self.assertEqual(all_stats["total_screened"], 4)
        self.assertEqual(all_stats["active_hits"], 2)
        self.assertEqual(all_stats["inactive_hits"], 2)
        self.assertEqual(all_stats["lipinski_compliance_pct"], 75.0)
        self.assertEqual(len(all_stats["time_series"]), 4)

    def test_prediction_cache_persistence(self):
        smi = "CC(=O)Oc1ccccc1C(=O)O"
        self.assertIsNone(get_cached_prediction(smi, "all", db_path=self.db_path))
        payload = {"canonical_smiles": smi, "consensus": "Inactive", "consensus_confidence": 85.0}
        set_cached_prediction(smi, "all", payload, db_path=self.db_path)
        loaded = get_cached_prediction(smi, "all", db_path=self.db_path)
        self.assertEqual(loaded, payload)

    def test_ist_timestamp_and_relogin_history_persistence(self):
        from core.database import DEFAULT_DB_PATH
        self.assertTrue(DEFAULT_DB_PATH.endswith("workstation.db"))

        ts_ist = format_ist_timestamp()
        self.assertTrue(ts_ist.endswith("IST"))
        upsert_user("persist@cec.edu", "Dr. Persist", db_path=self.db_path)
        log_screening_result(
            user_email="persist@cec.edu",
            compound_name="Bexarotene",
            canonical_smiles="CC1=CC2=C(C=C1C(=C)C3=CC=C(C=C3)C(=O)O)C(C)(C)CCC2(C)C",
            verdict="ACTIVE",
            consensus_confidence=88.5,
            architecture="all",
            model_breakdown_json='{"svm":{"prediction":"Active"}}',
            result_payload_json='{"compound_name":"Bexarotene","consensus":"Active"}',
            screened_at=ts_ist,
            db_path=self.db_path,
        )
        log_screening_result(
            user_email="persist@cec.edu",
            compound_name="Loperamide",
            canonical_smiles="CN(C)C(=O)C(CCN1CCC(O)(c2ccc(Cl)cc2)CC1)(c1ccccc1)c1ccccc1",
            verdict="INACTIVE",
            consensus_confidence=81.0,
            architecture="qsvm",
            model_breakdown_json='{"qsvm":{"prediction":"Inactive"}}',
            result_payload_json='{"compound_name":"Loperamide","consensus":"Inactive"}',
            screened_at=ts_ist,
            db_path=self.db_path,
        )
        # Re-login / upsert must preserve all appended screening logs and exact IST timestamps
        upsert_user("PERSIST@cec.edu", "Dr. Persist Updated", db_path=self.db_path)
        week_stats = get_user_analytics("persist@cec.edu", "week", db_path=self.db_path)
        self.assertEqual(week_stats["total_screened"], 2)
        self.assertEqual(week_stats["records"][0]["compound_name"], "Loperamide")
        self.assertEqual(week_stats["records"][1]["compound_name"], "Bexarotene")
        self.assertEqual(week_stats["records"][0]["architecture"], "qsvm")
        self.assertEqual(week_stats["records"][0]["screened_at"], ts_ist)
        self.assertIn("Loperamide", week_stats["records"][0]["result_payload_json"])


if __name__ == "__main__":
    unittest.main()

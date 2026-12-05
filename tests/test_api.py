"""
Unit and Integration Tests for api.routes and main_api
Validates:
- System health and project metadata
- Dynamic model benchmarks from metrics.json
- Single compound prediction with strict cross-verification
- Batch prediction with batch size capping (max 100 compounds)
- Item-level model validation
- Filename sanitization against path traversal and header injection
- CSV & PDF export endpoints
- CORS configuration
"""

import unittest
from fastapi import HTTPException

from api.routes import (
    get_system_status,
    get_model_benchmarks,
    predict_compound,
    batch_predict_compounds,
    export_screening_pdf,
    export_screening_csv,
    sanitize_filename,
    PredictionRequest,
    BatchPredictionRequest,
    PDFExportRequest,
    MAX_BATCH_SIZE
)
from core.chemistry import SAMPLE_MOLECULES
from main_api import ALLOWED_ORIGINS, app


class TestApiModule(unittest.TestCase):

    def test_system_status(self):
        """Tests system status endpoint and project metadata."""
        status = get_system_status()
        self.assertEqual(status["status"], "online")
        self.assertIn("Quantum", status["project"])
        self.assertIn("Canara Engineering College", status["institution"])
        self.assertGreaterEqual(status["dataset_compounds"], 200)
        self.assertIn("evaluation_source", status)

    def test_model_benchmarks(self):
        """Tests that benchmarks are loaded from metrics.json and contain all 3 models."""
        bench = get_model_benchmarks()
        self.assertEqual(bench["status"], "success")
        targets = bench["target_benchmarks"]
        self.assertIn("svm", targets)
        self.assertIn("rf", targets)
        self.assertIn("qsvm", targets)
        self.assertIn("2048-bit Morgan Fingerprints", bench["feature_representation"])

    def test_predict_compound_valid(self):
        """Tests /api/predict with valid chemical name and matching SMILES."""
        name = "Bexarotene"
        smi = SAMPLE_MOLECULES["Bexarotene"]["smiles"]
        req = PredictionRequest(compound_name=name, smiles=smi, model="all")
        res = predict_compound(req)
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["compound_name"], name)
        self.assertIn("overall_cancer_activity_result", res)
        self.assertIn("ACTIVE", res["overall_cancer_activity_result"])
        self.assertIn("predictions", res)
        self.assertIn("svm", res["predictions"])
        self.assertIn("rf", res["predictions"])
        self.assertIn("qsvm", res["predictions"])
        self.assertIn("in_domain", res)
        self.assertIn("max_similarity", res)
        self.assertIn("external_intel", res)

    def test_predict_compound_mismatched(self):
        """Tests /api/predict rejects mismatched name and SMILES with HTTP 400."""
        # Bexarotene name with Fluorouracil structure
        req = PredictionRequest(
            compound_name="Bexarotene",
            smiles=SAMPLE_MOLECULES["Fluorouracil"]["smiles"],
            model="all"
        )
        with self.assertRaises(HTTPException) as ctx:
            predict_compound(req)
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("mismatch", ctx.exception.detail.lower())

    def test_predict_compound_invalid_model(self):
        """Tests /api/predict rejects unrecognized model names with HTTP 400."""
        req = PredictionRequest(
            compound_name="Bexarotene",
            smiles=SAMPLE_MOLECULES["Bexarotene"]["smiles"],
            model="unsupported_quantum_model"
        )
        with self.assertRaises(HTTPException) as ctx:
            predict_compound(req)
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("Invalid model choice", ctx.exception.detail)

    def test_batch_predict_size_cap(self):
        """Tests that batch predictions exceeding MAX_BATCH_SIZE (100) are rejected with HTTP 400."""
        oversized = [
            PredictionRequest(
                compound_name=f"Compound_{i}",
                smiles=SAMPLE_MOLECULES["Fluorouracil"]["smiles"],
                model="svm"
            )
            for i in range(MAX_BATCH_SIZE + 5)
        ]
        req = BatchPredictionRequest(compounds=oversized)
        with self.assertRaises(HTTPException) as ctx:
            batch_predict_compounds(req)
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("exceeds maximum limit", ctx.exception.detail)

    def test_batch_predict_model_validation(self):
        """Tests that invalid model choices inside a batch request are flagged individually."""
        batch_items = [
            PredictionRequest(
                compound_name="Bexarotene",
                smiles=SAMPLE_MOLECULES["Bexarotene"]["smiles"],
                model="invalid_model_xyz"
            )
        ]
        res = batch_predict_compounds(BatchPredictionRequest(compounds=batch_items))
        self.assertEqual(res["status"], "success")
        self.assertEqual(len(res["results"]), 1)
        self.assertEqual(res["results"][0]["status"], "error")
        self.assertIn("Invalid model", res["results"][0]["error"])

    def test_filename_sanitization(self):
        """Tests that PDF filename sanitization strips traversal paths and illegal injection characters."""
        # 1. Directory traversal attempt
        fn1 = sanitize_filename("../../etc/passwd", suffix="_report.pdf")
        self.assertNotIn("..", fn1)
        self.assertNotIn("/", fn1)
        self.assertTrue(fn1.endswith("_report.pdf"))

        # 2. Header injection / CRLF attempt
        fn2 = sanitize_filename("Bexarotene\r\nContent-Type: text/html", suffix="_report.pdf")
        self.assertNotIn("\r", fn2)
        self.assertNotIn("\n", fn2)

        # 3. HTML / Special character injection
        fn3 = sanitize_filename("<script>alert('xss')</script>", suffix="_report.pdf")
        self.assertNotIn("<", fn3)
        self.assertNotIn(">", fn3)
        self.assertNotIn("'", fn3)

        # 4. Empty name fallback
        fn4 = sanitize_filename("", suffix="_report.pdf")
        self.assertEqual(fn4, "screening_report.pdf")

    def test_pdf_export_header_sanitized(self):
        """Tests export_screening_pdf produces sanitized Content-Disposition header."""
        req = PDFExportRequest(
            compound_name="Bexarotene/Trial..#1",
            smiles=SAMPLE_MOLECULES["Bexarotene"]["smiles"]
        )
        response = export_screening_pdf(req)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.media_type, "application/pdf")
        cd_header = response.headers.get("Content-Disposition", "")
        self.assertIn("attachment; filename=", cd_header)
        self.assertNotIn("/", cd_header)
        self.assertNotIn("..", cd_header)

    def test_csv_export(self):
        """Tests CSV export returns proper CSV media type and attachment header."""
        response = export_screening_csv()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.media_type, "text/csv")
        self.assertIn("cancer_screening_results.csv", response.headers.get("Content-Disposition", ""))

    def test_cors_restriction(self):
        """Tests that CORS configuration restricts access to trusted origins only."""
        self.assertNotIn("*", ALLOWED_ORIGINS)
        self.assertIn("http://localhost:8501", ALLOWED_ORIGINS)
        self.assertIn("http://127.0.0.1:8501", ALLOWED_ORIGINS)
        self.assertIn("http://localhost:8000", ALLOWED_ORIGINS)
        self.assertIn("http://127.0.0.1:8000", ALLOWED_ORIGINS)

    def test_spa_and_rest_endpoints(self):
        """Tests FastAPI SPA root route, /api/me, /api/history auth guard, /api/screen LRU cache, and POST /api/export/csv."""
        import os
        import tempfile
        from fastapi import HTTPException
        from starlette.requests import Request
        from main_api import serve_spa_index, get_current_user, STATIC_DIR
        from api.routes import (
            ScreenRequest,
            CSVExportRequest,
            screen_compound,
            get_researcher_history,
            export_screening_csv_post,
            _cached_screen_inference,
        )
        from core.chemistry import generate_2d_structure_svg
        from rdkit import Chem

        # 1. Verify SPA FileResponse & HTML contents
        home_resp = serve_spa_index()
        self.assertEqual(home_resp.status_code, 200)
        with open(os.path.join(STATIC_DIR, "index.html"), "r", encoding="utf-8") as f:
            html_text = f.read()
        self.assertIn("Quantum Cancer Therapeutics Discovery", html_text)
        self.assertIn("Sign in with Google", html_text)

        # 2. Verify /api/me & /api/history auth guard without session
        unauth_req = Request({"type": "http", "headers": [], "session": {}})
        me_data = get_current_user(unauth_req)
        self.assertFalse(me_data["authenticated"])
        self.assertIsNone(me_data["user"])
        with self.assertRaises(HTTPException) as ctx:
            get_researcher_history(unauth_req, timeframe="all")
        self.assertEqual(ctx.exception.status_code, 401)

        # 3. Verify 2D SVG helper & /api/screen + LRU cache
        mol = Chem.MolFromSmiles(SAMPLE_MOLECULES["Bexarotene"]["smiles"])
        svg_str = generate_2d_structure_svg(mol)
        self.assertIn("<svg", svg_str)

        _cached_screen_inference.cache_clear()
        s_req = ScreenRequest(
            compound_name="Bexarotene",
            smiles=SAMPLE_MOLECULES["Bexarotene"]["smiles"],
            model="all",
        )
        s_data = screen_compound(s_req, unauth_req)
        self.assertEqual(s_data["status"], "success")
        self.assertIn("<svg", s_data["structure_svg"])
        self.assertIn("radar_data", s_data)
        self.assertIn("predictions", s_data)
        cache_before = _cached_screen_inference.cache_info().hits
        screen_compound(s_req, unauth_req)
        cache_after = _cached_screen_inference.cache_info().hits
        self.assertGreater(cache_after, cache_before)

        # 4. Verify POST /api/export/csv streams CSV for current screening result
        csv_resp = export_screening_csv_post(
            unauth_req,
            CSVExportRequest(timeframe="all", current_result=s_data),
        )
        self.assertEqual(csv_resp.status_code, 200)
        self.assertIn("text/csv", csv_resp.media_type)
        self.assertIn("Bexarotene", csv_resp.body.decode("utf-8"))

        # 5. Verify presets replace raw CHEMBL IDs with Loperamide & Atropine
        from api.routes import get_sample_molecules
        samples = get_sample_molecules()["samples"]
        self.assertIn("Loperamide", samples)
        self.assertIn("Atropine", samples)
        for key in samples:
            self.assertFalse(key.upper().startswith("CHEMBL"), f"Unexpected raw CHEMBL key in presets: {key}")

        # 6. Verify authenticated /api/me & /api/history contract
        auth_req = Request({
            "type": "http",
            "headers": [],
            "session": {"user": {"email": "researcher@cec.edu", "name": "Researcher"}},
        })
        me_auth = get_current_user(auth_req)
        self.assertTrue(me_auth["authenticated"])
        self.assertEqual(me_auth["user"]["email"], "researcher@cec.edu")


if __name__ == "__main__":
    unittest.main()

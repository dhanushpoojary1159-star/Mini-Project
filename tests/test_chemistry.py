"""
Unit and Integration Tests for core.chemistry
Validates SMILES parsing, strict chemical cross-verification, Lipinski profiles, and Morgan fingerprints.
"""

import unittest
from unittest.mock import patch, MagicMock
import numpy as np
from core.chemistry import (
    validate_smiles,
    verify_molecule_and_smiles,
    get_molecular_properties,
    generate_morgan_fingerprint,
    compute_normalized_lipinski_radar_data,
    compute_nearest_neighbors_tanimoto,
    compute_applicability_domain_score,
    compute_fingerprint_activation_summary,
    fetch_external_compound_intel,
    SAMPLE_MOLECULES
)


class TestChemistryModule(unittest.TestCase):

    def test_valid_smiles(self):
        """Tests that a valid SMILES string parses and canonicalizes correctly."""
        smiles = "CC(=O)OC1=CC=CC=C1C(=O)O"  # Aspirin
        is_valid, canonical, mol = validate_smiles(smiles)
        self.assertTrue(is_valid)
        self.assertIsNotNone(mol)
        self.assertIsInstance(canonical, str)
        self.assertGreater(len(canonical), 0)

    def test_invalid_smiles(self):
        """Tests that an invalid or nonsense SMILES string is rejected cleanly."""
        invalid_smiles = "NOT_A_SMILES_STRING_12345"
        is_valid, err_msg, mol = validate_smiles(invalid_smiles)
        self.assertFalse(is_valid)
        self.assertIsNone(mol)
        self.assertIn("invalid", err_msg.lower())

    def test_strict_verification_success(self):
        """Tests that a matching known molecule name and SMILES pass strict verification."""
        name = "Bexarotene"
        smiles = SAMPLE_MOLECULES["Bexarotene"]["smiles"]
        is_verified, msg, mol, details = verify_molecule_and_smiles(name, smiles)
        self.assertTrue(is_verified)
        self.assertIsNotNone(mol)
        self.assertIn("verified", msg.lower())
        self.assertGreaterEqual(details.get("tanimoto_similarity", 0.0), 0.95)

    def test_strict_verification_mismatch_rejected(self):
        """Tests that mismatched molecule name and SMILES string are strictly rejected."""
        name = "Bexarotene"
        # Provide Fluorouracil SMILES under Bexarotene's name
        smiles = SAMPLE_MOLECULES["Fluorouracil"]["smiles"]
        is_verified, msg, mol, details = verify_molecule_and_smiles(name, smiles)
        self.assertFalse(is_verified)
        self.assertIn("mismatch", msg.lower())

    def test_parenthetical_synonym_and_custom_lab_label(self):
        """Tests parenthetical brand names and custom/blank labels work seamlessly with valid SMILES."""
        ola_smiles = "O=C(c1cc(Cc2n[nH]c(=O)c3ccccc23)ccc1F)N1CCN(C(=O)C2CC2)CC1"
        ok1, _, mol1, _ = verify_molecule_and_smiles("Olaparib (Lynparza)", ola_smiles)
        self.assertTrue(ok1)
        self.assertIsNotNone(mol1)

        ok2, _, mol2, details2 = verify_molecule_and_smiles("CEC-LAB-404", ola_smiles)
        self.assertTrue(ok2)
        self.assertIsNotNone(mol2)
        self.assertTrue(details2.get("is_custom_label"))

        ok3, _, mol3, details3 = verify_molecule_and_smiles("", ola_smiles)
        self.assertTrue(ok3)
        self.assertIsNotNone(mol3)
        self.assertEqual(details3.get("input_name"), "Custom Candidate")

    def test_molecular_properties_lipinski(self):
        """Tests Lipinski property calculation accuracy on Bexarotene."""
        smiles = SAMPLE_MOLECULES["Bexarotene"]["smiles"]
        _, _, mol = validate_smiles(smiles)
        props = get_molecular_properties(mol)
        self.assertIn("molecular_weight", props)
        self.assertIn("alogp", props)
        self.assertIn("polar_surface_area", props)
        self.assertIn("hbd", props)
        self.assertIn("hba", props)
        self.assertIn("ro5_violations", props)
        self.assertIn("is_druglike", props)
        # Bexarotene MW is ~348.48 g/mol
        self.assertAlmostEqual(props["molecular_weight"], 348.48, delta=1.0)
        self.assertIsInstance(props["is_druglike"], bool)

    def test_morgan_fingerprint_shape(self):
        """Tests that Morgan circular fingerprint vector has length exactly 2048."""
        smiles = SAMPLE_MOLECULES["Gefitinib"]["smiles"]
        _, _, mol = validate_smiles(smiles)
        fp = generate_morgan_fingerprint(mol)
        self.assertEqual(len(fp), 2048)
        self.assertTrue(np.issubdtype(fp.dtype, np.integer))
        # Ensure it contains both 0 and 1
        self.assertGreater(int(np.sum(fp)), 0)

    def test_normalized_lipinski_radar_data(self):
        """Tests calculation of normalized Lipinski + Veber oral drug-likeness radar chart data."""
        smiles = SAMPLE_MOLECULES["Bexarotene"]["smiles"]
        _, _, mol = validate_smiles(smiles)
        props = get_molecular_properties(mol)
        radar = compute_normalized_lipinski_radar_data(props)
        self.assertIn("categories", radar)
        self.assertEqual(len(radar["categories"]), 6)
        self.assertEqual(len(radar["normalized_values"]), 6)
        self.assertEqual(len(radar["standard_boundary"]), 6)
        # All standard boundary limits must be exactly 1.0
        self.assertTrue(all(v == 1.0 for v in radar["standard_boundary"]))
        # Normalized MW for Bexarotene (~348.5 / 500) must be around ~0.7
        self.assertAlmostEqual(radar["normalized_values"][0], 348.48 / 500.0, delta=0.05)

    def test_fingerprint_activation_summary(self):
        """Tests Morgan fingerprint bit activation counts and aromatic/ring summary."""
        smiles = SAMPLE_MOLECULES["Bexarotene"]["smiles"]
        _, _, mol = validate_smiles(smiles)
        fp = generate_morgan_fingerprint(mol)
        summary = compute_fingerprint_activation_summary(mol, fp)
        self.assertEqual(summary["total_bits"], 2048)
        self.assertGreater(summary["active_bits"], 0)
        self.assertEqual(summary["active_bits"] + summary["inactive_bits"], 2048)
        self.assertGreaterEqual(summary["aromatic_rings"], 1)
        self.assertGreaterEqual(summary["total_rings"], 2)
        self.assertGreater(summary["heavy_atoms"], 0)

    def test_nearest_neighbors_tanimoto(self):
        """Tests nearest-neighbor structural similarity against ChEMBL reference set."""
        smiles = SAMPLE_MOLECULES["Bexarotene"]["smiles"]
        _, _, mol = validate_smiles(smiles)
        neighbors = compute_nearest_neighbors_tanimoto(mol, top_k=5)
        self.assertEqual(len(neighbors), 5)
        # Top neighbor must have high similarity (Bexarotene itself is in the dataset with similarity 1.0)
        self.assertGreaterEqual(neighbors[0]["tanimoto_similarity"], 0.95)
        self.assertIn("chembl_id", neighbors[0])
        self.assertIn("ground_truth_label", neighbors[0])
        self.assertIn(neighbors[0]["ground_truth_label"], ["Active", "Inactive"])

    def test_applicability_domain_score(self):
        """Tests QSAR Applicability Domain score computation and tier classification."""
        smiles = SAMPLE_MOLECULES["Bexarotene"]["smiles"]
        _, _, mol = validate_smiles(smiles)
        ad = compute_applicability_domain_score(mol)
        self.assertIn("max_similarity", ad)
        self.assertIn("tier", ad)
        self.assertIn("tier_color", ad)
        self.assertIn("interpretation", ad)
        self.assertIn("nearest_compound", ad)
        self.assertEqual(ad["tier"], "High")
        self.assertGreaterEqual(ad["max_similarity"], 0.70)
        self.assertIsNotNone(ad["nearest_compound"])

    def test_fetch_external_compound_intel_mocked_and_offline(self):
        """Tests PubChem/ChEMBL live lookup with mocked responses and graceful offline fallback."""
        ola_smiles = "O=C(c1cc(Cc2n[nH]c(=O)c3ccccc23)ccc1F)N1CCN(C(=O)C2CC2)CC1"

        mock_pubchem = MagicMock(status_code=200)
        mock_pubchem.json.return_value = {
            "PropertyTable": {
                "Properties": [{
                    "CID": 23725625,
                    "Title": "Olaparib",
                    "IUPACName": "4-[[3-[4-(cyclopropanecarbonyl)piperazine-1-carbonyl]-4-fluorophenyl]methyl]-2H-phthalazin-1-one",
                    "MolecularFormula": "C24H23FN4O3"
                }]
            }
        }
        mock_chembl_mol = MagicMock(status_code=200)
        mock_chembl_mol.json.return_value = {
            "molecules": [{"molecule_chembl_id": "CHEMBL521686", "max_phase": 4.0, "pref_name": "OLAPARIB"}]
        }
        mock_chembl_act = MagicMock(status_code=200)
        mock_chembl_act.json.return_value = {"page_meta": {"total_count": 412}}

        with patch("core.chemistry.requests.post", return_value=mock_pubchem), \
             patch("core.chemistry.requests.get", side_effect=[mock_chembl_mol, mock_chembl_act]):
            intel = fetch_external_compound_intel(ola_smiles)
            self.assertTrue(intel["found"])
            self.assertEqual(intel["official_name"], "Olaparib")
            self.assertEqual(intel["chembl_id"], "CHEMBL521686")
            self.assertEqual(intel["pubchem_cid"], 23725625)
            self.assertEqual(intel["clinical_phase_label"], "Phase 4 (Approved Drug)")
            self.assertEqual(intel["bioactivity_count"], 412)

        with patch("core.chemistry.requests.post", side_effect=OSError("Offline")), \
             patch("core.chemistry.requests.get", side_effect=OSError("Offline")):
            offline_intel = fetch_external_compound_intel(ola_smiles)
            self.assertFalse(offline_intel["found"])
            self.assertIn("Novel / Unindexed Structure", offline_intel["source_status"])


if __name__ == "__main__":
    unittest.main()

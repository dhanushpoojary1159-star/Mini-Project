"""
Unit and Integration Tests for core.chemistry
Validates SMILES parsing, strict chemical cross-verification, Lipinski profiles, and Morgan fingerprints.
"""

import unittest
import numpy as np
from core.chemistry import (
    validate_smiles,
    verify_molecule_and_smiles,
    get_molecular_properties,
    generate_morgan_fingerprint,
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


if __name__ == "__main__":
    unittest.main()

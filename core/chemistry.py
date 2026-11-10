"""
Quantum Cancer Therapeutics Discovery - Chemistry & Molecular Processing Module
Handles SMILES validation, 2D structure rendering, physicochemical property calculation,
and RDKit Morgan fingerprint extraction (radius=2, 2048-bit).
"""

import io
import os
import tempfile
import base64
import warnings
from typing import Dict, Any, Tuple, Optional
import numpy as np

# Configure writable cache directory for Matplotlib before any imports
os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib_qml")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, AllChem, QED
from rdkit.Chem.Draw import rdMolDraw2D
from PIL import Image

# Suppress minor RDKit deprecation messages
RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings('ignore', category=UserWarning)

# Library of well-known cancer therapeutics and benchmark reference molecules
SAMPLE_MOLECULES = {
    "Bexarotene (CHEMBL1023)": {
        "smiles": "CC1=CC2=C(C=C1C(=C)C3=CC=C(C=C3)C(=O)O)C(C)(C)CCC2(C)C",
        "description": "Antineoplastic retinoid approved for cutaneous T-cell lymphoma (ChEMBL Phase 4).",
        "indication": "Cutaneous T-cell Lymphoma",
        "clinical_phase": 4,
        "true_activity": "Active (Dataset Active)"
    },
    "Diacerein (CHEMBL41286)": {
        "smiles": "CC(=O)Oc1cccc2c1C(=O)c1c(OC(C)=O)cc(C(=O)O)cc1C2=O",
        "description": "Anthraquinone derivative in clinical evaluation for antineoplastic/IL-1 inhibition.",
        "indication": "Anti-inflammatory & Oncology Phase 3",
        "clinical_phase": 3,
        "true_activity": "Active (Dataset Active)"
    },
    "Gefitinib (Iressa)": {
        "smiles": "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
        "description": "EGFR tyrosine kinase inhibitor indicated for non-small cell lung cancer.",
        "indication": "Non-Small Cell Lung Cancer",
        "clinical_phase": 4,
        "true_activity": "Active (FDA Approved)"
    },
    "Imatinib (Gleevec)": {
        "smiles": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
        "description": "BCR-ABL and c-Kit inhibitor revolutionized chronic myelogenous leukemia (CML).",
        "indication": "Chronic Myelogenous Leukemia (CML)",
        "clinical_phase": 4,
        "true_activity": "Active (FDA Approved)"
    },
    "Erlotinib (Tarceva)": {
        "smiles": "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC",
        "description": "EGFR inhibitor approved for non-small cell lung and pancreatic cancer.",
        "indication": "Lung & Pancreatic Cancer",
        "clinical_phase": 4,
        "true_activity": "Active (FDA Approved)"
    },
    "Fluorouracil (5-FU)": {
        "smiles": "O=C1NC=C(F)C(=O)N1",
        "description": "Antimetabolite fluoropyrimidine inhibiting thymidylate synthase.",
        "indication": "Colorectal & Breast Cancer",
        "clinical_phase": 4,
        "true_activity": "Active (FDA Approved)"
    },
    "CHEMBL42035 (ChEMBL Control)": {
        "smiles": "CC1(C)COC(c2ccc(C(=O)O)cc2)(C(C)(C)C)OC1",
        "description": "Preclinical screening compound from ChEMBL anticancer evaluation dataset.",
        "indication": "Preclinical Assay Compound",
        "clinical_phase": 0,
        "true_activity": "Inactive (Dataset Inactive)"
    },
    "CHEMBL22036 (ChEMBL Control)": {
        "smiles": "Cc1ccc(S(=O)(=O)N2CCN(C(=O)c3ccccc3)CC2)cc1",
        "description": "ChEMBL bioassay compound identified as inactive in cancer clinical validation.",
        "indication": "Inactive Benchmark Control",
        "clinical_phase": 0,
        "true_activity": "Inactive (Dataset Inactive)"
    }
}


def validate_smiles(smiles: str) -> Tuple[bool, str, Optional[Chem.Mol]]:
    """
    Validates a SMILES string, returning validation status, canonical SMILES or error message,
    and the RDKit molecule object.
    """
    if not smiles or not isinstance(smiles, str) or not smiles.strip():
        return False, "SMILES string is empty.", None

    clean_smiles = smiles.strip()
    try:
        mol = Chem.MolFromSmiles(clean_smiles)
        if mol is None:
            return False, f"Invalid SMILES string syntax: '{clean_smiles}'", None
        
        canonical_smiles = Chem.MolToSmiles(mol)
        return True, canonical_smiles, mol
    except Exception as e:
        return False, f"Error parsing SMILES: {str(e)}", None


def get_molecular_properties(mol: Chem.Mol) -> Dict[str, Any]:
    """
    Calculates key physicochemical descriptors and Lipinski's Rule of 5 metrics
    from an RDKit Mol object.
    """
    mol_wt = round(Descriptors.MolWt(mol), 2)
    alogp = round(Descriptors.MolLogP(mol), 2)
    hbd = int(Descriptors.NumHDonors(mol))
    hba = int(Descriptors.NumHAcceptors(mol))
    tpsa = round(Descriptors.TPSA(mol), 2)
    rot_bonds = int(Descriptors.NumRotatableBonds(mol))
    heavy_atoms = int(Descriptors.HeavyAtomCount(mol))
    aromatic_rings = int(Descriptors.NumAromaticRings(mol))
    qed_score = round(QED.qed(mol), 3)

    # Lipinski's Rule of 5 Violations:
    # 1. MW <= 500
    # 2. LogP <= 5.0
    # 3. HBD <= 5
    # 4. HBA <= 10
    violations = 0
    violation_details = []
    if mol_wt > 500:
        violations += 1
        violation_details.append(f"MW > 500 ({mol_wt})")
    if alogp > 5.0:
        violations += 1
        violation_details.append(f"LogP > 5.0 ({alogp})")
    if hbd > 5:
        violations += 1
        violation_details.append(f"HBD > 5 ({hbd})")
    if hba > 10:
        violations += 1
        violation_details.append(f"HBA > 10 ({hba})")

    is_druglike = (violations <= 1)

    return {
        "molecular_weight": mol_wt,
        "alogp": alogp,
        "hbd": hbd,
        "hba": hba,
        "polar_surface_area": tpsa,
        "rotatable_bonds": rot_bonds,
        "heavy_atoms": heavy_atoms,
        "aromatic_rings": aromatic_rings,
        "qed_score": qed_score,
        "ro5_violations": violations,
        "violation_details": violation_details,
        "is_druglike": is_druglike
    }


def generate_morgan_fingerprint(mol: Chem.Mol, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    """
    Generates a fixed-length Morgan fingerprint (ECFP4 equivalent) vector.
    Matches exactly the bit_0 to bit_2047 representation in the training dataset.
    """
    # Use AllChem.GetMorganFingerprintAsBitVect for exact parity with the dataset
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.int32)
    AllChem.DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


def generate_2d_structure_image_bytes(mol: Chem.Mol, width: int = 380, height: int = 320) -> bytes:
    """
    Renders high-resolution 2D chemical structure diagram as PNG image bytes.
    """
    # Use rdMolDraw2D for crisp antialiased molecular graphics
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    drawer.drawOptions().addStereoAnnotation = True
    drawer.drawOptions().bondLineWidth = 2.0
    drawer.drawOptions().clearBackground = False
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def generate_2d_structure_base64(mol: Chem.Mol, width: int = 380, height: int = 320) -> str:
    """
    Generates base64-encoded PNG string for inline HTML/web/API delivery.
    """
    img_bytes = generate_2d_structure_image_bytes(mol, width, height)
    return base64.b64encode(img_bytes).decode('utf-8')

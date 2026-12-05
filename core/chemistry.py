"""
Quantum Cancer Therapeutics Discovery - Chemistry & Molecular Processing Module
Handles SMILES validation, molecule name verification against chemical structure,
2D structure rendering, physicochemical property calculation,
and RDKit Morgan fingerprint extraction (radius=2, 2048-bit).
"""

import io
import os
import tempfile
import base64
import json
import urllib.request
import urllib.parse
import warnings
from functools import lru_cache
from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import pandas as pd
try:
    import requests
except ImportError:
    requests = None

# Configure writable cache directory for Matplotlib before any imports
os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib_qml")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, AllChem, QED, DataStructs, rdMolDescriptors, GraphDescriptors, MACCSkeys
from rdkit.Chem.Draw import rdMolDraw2D
from PIL import Image

# Suppress minor RDKit deprecation messages
RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings('ignore', category=UserWarning)

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
CLEANED_CSV_PATH = os.path.join(DATA_DIR, "cleaned_dataset.csv")

# Curated reference library for quick preset selection
SAMPLE_MOLECULES = {
    "Bexarotene": {
        "smiles": "CC1=CC2=C(C=C1C(=C)C3=CC=C(C=C3)C(=O)O)C(C)(C)CCC2(C)C",
        "description": "Antineoplastic retinoid approved for cutaneous T-cell lymphoma (ChEMBL Phase 4).",
        "indication": "Cutaneous T-cell Lymphoma",
        "clinical_phase": 4,
        "true_activity": "Active"
    },
    "Gefitinib": {
        "smiles": "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
        "description": "EGFR tyrosine kinase inhibitor indicated for non-small cell lung cancer.",
        "indication": "Non-Small Cell Lung Cancer",
        "clinical_phase": 4,
        "true_activity": "Active"
    },
    "Imatinib": {
        "smiles": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
        "description": "BCR-ABL and c-Kit inhibitor for chronic myelogenous leukemia (CML).",
        "indication": "Chronic Myelogenous Leukemia (CML)",
        "clinical_phase": 4,
        "true_activity": "Active"
    },
    "Erlotinib": {
        "smiles": "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC",
        "description": "EGFR inhibitor approved for non-small cell lung and pancreatic cancer.",
        "indication": "Lung & Pancreatic Cancer",
        "clinical_phase": 4,
        "true_activity": "Active"
    },
    "Fluorouracil": {
        "smiles": "O=C1NC=C(F)C(=O)N1",
        "description": "Antimetabolite fluoropyrimidine inhibiting thymidylate synthase.",
        "indication": "Colorectal & Breast Cancer",
        "clinical_phase": 4,
        "true_activity": "Active"
    },
    "Diacerein": {
        "smiles": "CC(=O)Oc1cccc2c1C(=O)c1c(OC(C)=O)cc(C(=O)O)cc1C2=O",
        "description": "Anthraquinone derivative in clinical evaluation for antineoplastic/IL-1 inhibition.",
        "indication": "Anti-inflammatory & Oncology Phase 3",
        "clinical_phase": 3,
        "true_activity": "Active"
    },
    "Loperamide": {
        "smiles": "CN(C)C(=O)C(CCN1CCC(O)(c2ccc(Cl)cc2)CC1)(c1ccccc1)c1ccccc1",
        "description": "Peripheral mu-opioid receptor agonist reference control with non-antineoplastic profile.",
        "indication": "Non-Oncology GI Benchmark Control",
        "clinical_phase": 4,
        "true_activity": "Inactive"
    },
    "Atropine": {
        "smiles": "CN1C2CCC1CC(OC(=O)C(CO)c1ccccc1)C2",
        "description": "Tropane alkaloid anticholinergic reference control used as non-cytotoxic baseline.",
        "indication": "Non-Oncology Anticholinergic Control",
        "clinical_phase": 4,
        "true_activity": "Inactive"
    }
}

# Comprehensive chemical registry of recognized oncology, pharmaceutical, and control compounds
KNOWN_MOLECULES_REGISTRY: Dict[str, str] = {
    # Oncology Drugs & Synonyms
    "bexarotene": "CC1=CC2=C(C=C1C(=C)C3=CC=C(C=C3)C(=O)O)C(C)(C)CCC2(C)C",
    "targretin": "CC1=CC2=C(C=C1C(=C)C3=CC=C(C=C3)C(=O)O)C(C)(C)CCC2(C)C",
    "chembl1023": "CC1=CC2=C(C=C1C(=C)C3=CC=C(C=C3)C(=O)O)C(C)(C)CCC2(C)C",
    "gefitinib": "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
    "iressa": "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
    "chembl269": "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
    "imatinib": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
    "gleevec": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
    "glivec": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
    "chembl941": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
    "erlotinib": "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC",
    "tarceva": "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC",
    "chembl545": "COCCOc1cc2ncnc(Nc3cccc(C#C)c3)c2cc1OCCOC",
    "lapatinib": "CS(=O)(=O)CCNCc1ccc(-c2ccc3ncnc(Nc4ccc(OCc5cccc(F)c5)c(Cl)c4)c3c2)o1",
    "tykerb": "CS(=O)(=O)CCNCc1ccc(-c2ccc3ncnc(Nc4ccc(OCc5cccc(F)c5)c(Cl)c4)c3c2)o1",
    "chembl554": "CS(=O)(=O)CCNCc1ccc(-c2ccc3ncnc(Nc4ccc(OCc5cccc(F)c5)c(Cl)c4)c3c2)o1",
    "fluorouracil": "O=C1NC=C(F)C(=O)N1",
    "5-fluorouracil": "O=C1NC=C(F)C(=O)N1",
    "5-fu": "O=C1NC=C(F)C(=O)N1",
    "efudex": "O=C1NC=C(F)C(=O)N1",
    "chembl185": "O=C1NC=C(F)C(=O)N1",
    "diacerein": "CC(=O)Oc1cccc2c1C(=O)c1c(OC(C)=O)cc(C(=O)O)cc1C2=O",
    "artrodar": "CC(=O)Oc1cccc2c1C(=O)c1c(OC(C)=O)cc(C(=O)O)cc1C2=O",
    "chembl41286": "CC(=O)Oc1cccc2c1C(=O)c1c(OC(C)=O)cc(C(=O)O)cc1C2=O",
    "doxorubicin": "COc1cccc2C(=O)c3c(O)c4C(O)(C(=O)CO)CC(O)(C(=O)c4c(O)c3C(=O)c12)C",
    "adriamycin": "COc1cccc2C(=O)c3c(O)c4C(O)(C(=O)CO)CC(O)(C(=O)c4c(O)c3C(=O)c12)C",
    "chembl53463": "COc1cccc2C(=O)c3c(O)c4C(O)(C(=O)CO)CC(O)(C(=O)c4c(O)c3C(=O)c12)C",
    "paclitaxel": "CC(=O)O[C@H]1C(=O)[C@@]2(C)[C@H](O)C[C@H]3OC[C@]3(OC(C)=O)[C@H]2[C@H](OC(=O)c4ccccc4)[C@]5(O)C[C@@H](OC(=O)[C@H](O)[C@@H](NC(=O)c6ccccc6)c7ccccc7)C(=C1C5(C)C)C",
    "taxol": "CC(=O)O[C@H]1C(=O)[C@@]2(C)[C@H](O)C[C@H]3OC[C@]3(OC(C)=O)[C@H]2[C@H](OC(=O)c4ccccc4)[C@]5(O)C[C@@H](OC(=O)[C@H](O)[C@@H](NC(=O)c6ccccc6)c7ccccc7)C(=C1C5(C)C)C",
    "chembl428647": "CC(=O)O[C@H]1C(=O)[C@@]2(C)[C@H](O)C[C@H]3OC[C@]3(OC(C)=O)[C@H]2[C@H](OC(=O)c4ccccc4)[C@]5(O)C[C@@H](OC(=O)[C@H](O)[C@@H](NC(=O)c6ccccc6)c7ccccc7)C(=C1C5(C)C)C",
    "cisplatin": "N.N.Cl[Pt]Cl",
    "platinol": "N.N.Cl[Pt]Cl",
    "chembl11359": "N.N.Cl[Pt]Cl",
    "carboplatin": "N.N.O=C1OC(C)(C)CC1=O",
    "chembl1351": "N.N.O=C1OC(C)(C)CC1=O",
    "oxaliplatin": "O=C1OC2(CCCCC2)OC1=O",
    "chembl1425": "O=C1OC2(CCCCC2)OC1=O",
    "methotrexate": "CN(Cc1cnc2nc(N)nc(N)c2n1)c1ccc(C(=O)N[C@@H](CCC(=O)O)C(=O)O)cc1",
    "chembl351": "CN(Cc1cnc2nc(N)nc(N)c2n1)c1ccc(C(=O)N[C@@H](CCC(=O)O)C(=O)O)cc1",
    "tamoxifen": "CC/C(=C(/c1ccccc1)c2ccc(OCCN(C)C)cc2)c3ccccc3",
    "chembl83": "CC/C(=C(/c1ccccc1)c2ccc(OCCN(C)C)cc2)c3ccccc3",
    "cyclophosphamide": "O=P1(NCCCO1)N(CCCl)CCCl",
    "chembl88": "O=P1(NCCCO1)N(CCCl)CCCl",
    "sorafenib": "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1",
    "nexavar": "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1",
    "chembl1336": "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1",
    "sunitinib": "CCN(CC)CCNC(=O)c1c(C)[nH]c(/C=C2\\C(=O)Nc3ccc(F)cc32)c1C",
    "sutent": "CCN(CC)CCNC(=O)c1c(C)[nH]c(/C=C2\\C(=O)Nc3ccc(F)cc32)c1C",
    "chembl1039": "CCN(CC)CCNC(=O)c1c(C)[nH]c(/C=C2\\C(=O)Nc3ccc(F)cc32)c1C",
    "dasatinib": "Cc1cccc(Cl)c1Nc1nc(N2CCN(CCO)CC2)cc(n1)C(=O)Nc3sc(C)nc3Cl",
    "chembl1421": "Cc1cccc(Cl)c1Nc1nc(N2CCN(CCO)CC2)cc(n1)C(=O)Nc3sc(C)nc3Cl",
    "temozolomide": "Cn1c(=O)n2c(=O)c3nnnc3n2c1=O",
    "chembl1475": "Cn1c(=O)n2c(=O)c3nnnc3n2c1=O",
    "palbociclib": "CC(=O)c1c(C)[nH]c2nc(Nc3ccc(N4CCNCC4)cn3)ncc12",
    "ibrance": "CC(=O)c1c(C)[nH]c2nc(Nc3ccc(N4CCNCC4)cn3)ncc12",
    "chembl180022": "CC(=O)c1c(C)[nH]c2nc(Nc3ccc(N4CCNCC4)cn3)ncc12",
    "olaparib": "O=C(c1cc(Cc2n[nH]c(=O)c3ccccc23)ccc1F)N1CCN(C(=O)C2CC2)CC1",
    "lynparza": "O=C(c1cc(Cc2n[nH]c(=O)c3ccccc23)ccc1F)N1CCN(C(=O)C2CC2)CC1",

    # Dataset Inactive Controls & Common Chemicals
    "loperamide": "CN(C)C(=O)C(CCN1CCC(O)(c2ccc(Cl)cc2)CC1)(c1ccccc1)c1ccccc1",
    "imodium": "CN(C)C(=O)C(CCN1CCC(O)(c2ccc(Cl)cc2)CC1)(c1ccccc1)c1ccccc1",
    "atropine": "CN1C2CCC1CC(OC(=O)C(CO)c1ccccc1)C2",
    "chembl42035": "CC1(C)COC(c2ccc(C(=O)O)cc2)(C(C)(C)C)OC1",
    "chembl22036": "Cc1ccc(S(=O)(=O)N2CCN(C(=O)c3ccccc3)CC2)cc1",
    "chembl22063": "CC1=C(C)OC(=O)C1=O",
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "acetylsalicylic acid": "CC(=O)Oc1ccccc1C(=O)O",
    "chembl25": "CC(=O)Oc1ccccc1C(=O)O",
    "paracetamol": "CC(=O)Nc1ccc(O)cc1",
    "acetaminophen": "CC(=O)Nc1ccc(O)cc1",
    "chembl112": "CC(=O)Nc1ccc(O)cc1",
    "caffeine": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "chembl113": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "ibuprofen": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "chembl521": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "metformin": "CN(C)C(=N)NC(=N)N",
    "chembl1703": "CN(C)C(=N)NC(=N)N",
    "penicillin": "CC1(C)[C@@H](C(=O)O)N2C(=O)[C@@H](NC(=O)Cc3ccccc3)[C@H]2S1",
    "penicillin g": "CC1(C)[C@@H](C(=O)O)N2C(=O)[C@@H](NC(=O)Cc3ccccc3)[C@H]2S1",
    "chembl1223": "CC1(C)[C@@H](C(=O)O)N2C(=O)[C@@H](NC(=O)Cc3ccccc3)[C@H]2S1",
    "water": "O",
    "ethanol": "CCO",
    "glucose": "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O"
}


def _load_chembl_dataset_into_registry():
    """Populates the local registry with all 217 ChEMBL IDs and names from the dataset."""
    if not os.path.exists(CLEANED_CSV_PATH):
        return
    try:
        import pandas as pd
        df = pd.read_csv(CLEANED_CSV_PATH)
        for _, row in df.iterrows():
            smi = str(row["smiles"]).strip()
            cid = str(row["Compound ChEMBL ID"]).strip().lower()
            if cid and smi:
                KNOWN_MOLECULES_REGISTRY[cid] = smi
            name = str(row["Name"]).strip().lower()
            if name and name != "nan" and smi:
                KNOWN_MOLECULES_REGISTRY[name] = smi
    except Exception:
        pass

# Initialize registry on import
_load_chembl_dataset_into_registry()


@lru_cache(maxsize=512)
def _query_pubchem_smiles_cached(clean_name: str) -> Optional[str]:
    """Cached PubChem PUG-REST name-to-SMILES lookup."""
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{urllib.parse.quote(clean_name)}/property/ConnectivitySMILES,CanonicalSMILES/JSON"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
        with urllib.request.urlopen(req, timeout=2.0) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            props = data.get("PropertyTable", {}).get("Properties", [{}])[0]
            smi = props.get("ConnectivitySMILES") or props.get("CanonicalSMILES") or props.get("SMILES")
            if smi:
                return smi
    except Exception:
        pass
    return None


def query_pubchem_smiles(name: str) -> Optional[str]:
    """Queries PubChem PUG REST API for the canonical SMILES of a chemical name (cached)."""
    clean_name = name.strip().lower()
    if not clean_name:
        return None
    return _query_pubchem_smiles_cached(clean_name)


def validate_smiles(smiles: str) -> Tuple[bool, str, Optional[Chem.Mol]]:
    """Validates a SMILES string, returning validation status, canonical SMILES or error message, and RDKit mol."""
    if not smiles or not isinstance(smiles, str) or not smiles.strip():
        return False, "SMILES string cannot be empty.", None

    clean_smiles = smiles.strip()
    try:
        mol = Chem.MolFromSmiles(clean_smiles)
        if mol is None:
            return False, f"Invalid chemical SMILES syntax: '{clean_smiles}'", None
        
        canonical_smiles = Chem.MolToSmiles(mol)
        return True, canonical_smiles, mol
    except Exception as e:
        return False, f"Error parsing SMILES: {str(e)}", None


def verify_molecule_and_smiles(name: str, smiles: str) -> Tuple[bool, str, Optional[Chem.Mol], Dict[str, Any]]:
    """
    Validates SMILES primarily via RDKit Chem.MolFromSmiles.
    - Strips parenthetical brand names (e.g. 'Olaparib (Lynparza)' -> 'olaparib') before dictionary lookup.
    - If the name is blank, defaults to 'Custom Candidate'.
    - If the name is not in the lookup dictionary, accepts it as a valid custom compound label.
    - Only rejects if a recognized dictionary name explicitly conflicts with the entered SMILES structure.
    """
    clean_name = str(name).strip() if name is not None else ""
    if not clean_name or clean_name.lower() in ["none", "nan"]:
        clean_name = "Custom Candidate"
    clean_smiles = str(smiles).strip() if smiles is not None else ""

    # 1. Primary chemical validity gate: Chem.MolFromSmiles via validate_smiles
    valid_smi, canonical_smi, mol = validate_smiles(clean_smiles)
    if not valid_smi or mol is None:
        return (
            False,
            f"Invalid SMILES string: '{clean_smiles}'. The structure is chemically invalid.",
            None,
            {}
        )

    # 2. Strip parenthetical brand names before checking known-compound dictionary
    norm_name = clean_name.lower()
    base_name = norm_name.split("(")[0].strip()

    expected_smiles = None
    matched_source = None

    if norm_name in KNOWN_MOLECULES_REGISTRY:
        expected_smiles = KNOWN_MOLECULES_REGISTRY[norm_name]
        matched_source = "Local Chemical Knowledge Base"
    elif base_name in KNOWN_MOLECULES_REGISTRY:
        expected_smiles = KNOWN_MOLECULES_REGISTRY[base_name]
        matched_source = "Local Chemical Knowledge Base"

    # If not found locally, optionally check PubChem (non-blocking if absent or offline)
    if not expected_smiles and base_name not in ["custom candidate", "custom", "candidate", "molecule"]:
        pubchem_smi = query_pubchem_smiles(base_name)
        if pubchem_smi:
            expected_smiles = pubchem_smi
            matched_source = "PubChem Chemical Database"

    # 3. If name is not in any lookup dictionary, treat as a valid custom compound label
    if not expected_smiles:
        return (
            True,
            f"Validated SMILES structure for custom compound '{clean_name}'.",
            mol,
            {
                "input_name": clean_name,
                "canonical_smiles": canonical_smi,
                "matched_source": "Custom Compound Label",
                "is_custom_label": True
            }
        )

    # 4. If name IS recognized in dictionary, check for explicit structural conflict
    expected_mol = Chem.MolFromSmiles(expected_smiles)
    if expected_mol is None:
        return (
            True,
            f"Validated SMILES structure for '{clean_name}'.",
            mol,
            {
                "input_name": clean_name,
                "canonical_smiles": canonical_smi,
                "matched_source": "Custom Compound Label",
                "is_custom_label": True
            }
        )

    expected_canonical = Chem.MolToSmiles(expected_mol)
    is_exact_match = (canonical_smi == expected_canonical)

    fp_input = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
    fp_expected = AllChem.GetMorganFingerprintAsBitVect(expected_mol, radius=2, nBits=2048)
    tanimoto_sim = float(DataStructs.TanimotoSimilarity(fp_input, fp_expected))

    is_structure_matched = is_exact_match or (tanimoto_sim >= 0.95)

    if not is_structure_matched:
        return (
            False,
            f"Molecule Name and SMILES mismatch: Recognized name '{clean_name}' does not match the provided SMILES structure.",
            None,
            {
                "input_name": clean_name,
                "input_canonical_smiles": canonical_smi,
                "expected_canonical_smiles": expected_canonical,
                "tanimoto_similarity": round(tanimoto_sim, 3),
                "matched_source": matched_source
            }
        )

    return (
        True,
        f"Verified: Molecule name '{clean_name}' corresponds to the provided chemical structure.",
        mol,
        {
            "input_name": clean_name,
            "canonical_smiles": canonical_smi,
            "matched_source": matched_source,
            "tanimoto_similarity": round(tanimoto_sim, 3)
        }
    )


def get_molecular_properties(mol: Chem.Mol) -> Dict[str, Any]:
    """Calculates key physicochemical descriptors and Lipinski's Rule of 5 metrics from an RDKit Mol object."""
    mol_wt = round(Descriptors.MolWt(mol), 2)
    alogp = round(Descriptors.MolLogP(mol), 2)
    hbd = int(Descriptors.NumHDonors(mol))
    hba = int(Descriptors.NumHAcceptors(mol))
    tpsa = round(Descriptors.TPSA(mol), 2)
    rot_bonds = int(Descriptors.NumRotatableBonds(mol))
    heavy_atoms = int(Descriptors.HeavyAtomCount(mol))
    aromatic_rings = int(Descriptors.NumAromaticRings(mol))
    qed_score = round(QED.qed(mol), 3)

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


def generate_morgan_fingerprint(
    mol: Chem.Mol,
    radius: int = 2,
    n_bits: int = 2048,
    use_chirality: bool = False
) -> np.ndarray:
    """
    Shared fixed-length Morgan circular fingerprint extractor (radius=2, nBits=2048, useChirality=False).
    Used uniformly across training, evaluation, API, and single-molecule inference.
    """
    fp = AllChem.GetMorganFingerprintAsBitVect(
        mol,
        radius=radius,
        nBits=n_bits,
        useChirality=use_chirality
    )
    arr = np.zeros((n_bits,), dtype=np.int32)
    AllChem.DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


MACCS_BITS = 167
MORGAN_HYBRID_BITS = 512
HYBRID_FP_BITS = MACCS_BITS + MORGAN_HYBRID_BITS  # 679 binary structural bits
HYBRID_DESC_COUNT = 18
HYBRID_TOTAL_DIM = HYBRID_FP_BITS + HYBRID_DESC_COUNT  # 697 dimensions

HYBRID_DESCRIPTOR_NAMES = [
    "MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors",
    "NumRotatableBonds", "NumAromaticRings", "NumAliphaticRings", "NumHeteroatoms",
    "FractionCSP3", "BertzCT", "LabuteASA", "BalabanJ", "Kappa1", "Kappa2",
    "Chi0v", "HallKierAlpha", "qed"
]


def extract_18_rdkit_descriptors(mol: Chem.Mol) -> np.ndarray:
    """
    Extracts 18 continuous RDKit physicochemical and topological descriptors:
    MolWt, MolLogP, TPSA, NumHDonors, NumHAcceptors, NumRotatableBonds,
    NumAromaticRings, NumAliphaticRings, NumHeteroatoms, FractionCSP3,
    BertzCT, LabuteASA, BalabanJ, Kappa1, Kappa2, Chi0v, HallKierAlpha, qed.
    """
    if mol is None:
        return np.zeros((HYBRID_DESC_COUNT,), dtype=np.float32)

    vals = [
        float(Descriptors.MolWt(mol)),
        float(Descriptors.MolLogP(mol)),
        float(rdMolDescriptors.CalcTPSA(mol)),
        float(rdMolDescriptors.CalcNumHBD(mol)),
        float(rdMolDescriptors.CalcNumHBA(mol)),
        float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        float(rdMolDescriptors.CalcNumAromaticRings(mol)),
        float(rdMolDescriptors.CalcNumAliphaticRings(mol)),
        float(rdMolDescriptors.CalcNumHeteroatoms(mol)),
        float(rdMolDescriptors.CalcFractionCSP3(mol)),
        float(GraphDescriptors.BertzCT(mol)),
        float(rdMolDescriptors.CalcLabuteASA(mol)),
        float(GraphDescriptors.BalabanJ(mol)),
        float(GraphDescriptors.Kappa1(mol)),
        float(GraphDescriptors.Kappa2(mol)),
        float(GraphDescriptors.Chi0v(mol)),
        float(GraphDescriptors.HallKierAlpha(mol)),
        float(QED.qed(mol)),
    ]
    arr = np.array(vals, dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def generate_hybrid_feature_vector(mol: Chem.Mol) -> np.ndarray:
    """
    Builds the 697-dimensional generalizable hybrid molecular feature vector:
    [167-bit RDKit MACCS keys | 512-bit folded Morgan fingerprint (r=2) | 18 RDKit descriptors].
    """
    if mol is None:
        return np.zeros((HYBRID_TOTAL_DIM,), dtype=np.float32)
    maccs_167 = np.array(MACCSkeys.GenMACCSKeys(mol), dtype=np.float32)
    fp_512 = generate_morgan_fingerprint(mol, radius=2, n_bits=MORGAN_HYBRID_BITS, use_chirality=False).astype(np.float32)
    desc_18 = extract_18_rdkit_descriptors(mol)
    return np.concatenate([maccs_167, fp_512, desc_18], axis=0)


def generate_2d_structure_image_bytes(mol: Chem.Mol, width: int = 380, height: int = 320) -> bytes:
    """Renders high-resolution 2D chemical structure diagram as PNG image bytes."""
    drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
    drawer.drawOptions().addStereoAnnotation = True
    drawer.drawOptions().bondLineWidth = 2.0
    drawer.drawOptions().clearBackground = False
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def generate_2d_structure_base64(mol: Chem.Mol, width: int = 380, height: int = 320) -> str:
    """Generates base64-encoded PNG string for inline HTML/web/API delivery."""
    img_bytes = generate_2d_structure_image_bytes(mol, width, height)
    return base64.b64encode(img_bytes).decode('utf-8')


def generate_2d_structure_svg(mol: Chem.Mol, width: int = 360, height: int = 240, dark_mode: bool = False) -> str:
    """Renders crisp 2D chemical structure diagram as an inline SVG string."""
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.addStereoAnnotation = True
    opts.bondLineWidth = 2.0
    opts.clearBackground = False
    if dark_mode:
        opts.setBackgroundColour((0, 0, 0, 0))
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    if svg.startswith("<?xml"):
        svg_idx = svg.find("<svg")
        if svg_idx != -1:
            svg = svg[svg_idx:]
    return svg


def compute_normalized_lipinski_radar_data(properties: Dict[str, Any]) -> Dict[str, Any]:
    """
    Computes normalized coordinates and reference thresholds for oral drug-likeness radar chart
    based on Lipinski's Rule of Five and Veber rules.
    Standard thresholds: MW <= 500, LogP <= 5.0, HBD <= 5, HBA <= 10, TPSA <= 140, Rotatable Bonds <= 10.
    Normalized coordinates <= 1.0 reside safely within the standard oral drug-likeness boundary.
    """
    mw = float(properties.get("molecular_weight", 0.0))
    alogp = float(properties.get("alogp", 0.0))
    hbd = float(properties.get("hbd", 0))
    hba = float(properties.get("hba", 0))
    tpsa = float(properties.get("polar_surface_area", 0.0))
    rot_bonds = float(properties.get("rotatable_bonds", 0))

    norm_mw = round(mw / 500.0, 3)
    norm_logp = round(max(0.0, alogp) / 5.0, 3)
    norm_hbd = round(hbd / 5.0, 3)
    norm_hba = round(hba / 10.0, 3)
    norm_tpsa = round(tpsa / 140.0, 3)
    norm_rot = round(rot_bonds / 10.0, 3)

    categories = [
        "Molecular Weight (≤ 500 g/mol)",
        "AlogP (≤ 5.0)",
        "H-Bond Donors (≤ 5)",
        "H-Bond Acceptors (≤ 10)",
        "TPSA (≤ 140 Å²)",
        "Rotatable Bonds (≤ 10)"
    ]
    raw_values = [mw, alogp, int(hbd), int(hba), tpsa, int(rot_bonds)]
    threshold_limits = [500.0, 5.0, 5, 10, 140.0, 10]
    normalized_values = [norm_mw, norm_logp, norm_hbd, norm_hba, norm_tpsa, norm_rot]
    standard_boundary = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]

    return {
        "categories": categories,
        "raw_values": raw_values,
        "threshold_limits": threshold_limits,
        "normalized_values": normalized_values,
        "standard_boundary": standard_boundary
    }


def compute_fingerprint_activation_summary(mol: Chem.Mol, fp_vector: np.ndarray) -> Dict[str, Any]:
    """
    Computes Morgan circular fingerprint bit activation statistics (1s vs 0s)
    and molecular ring / aromatic architecture details for the queried compound.
    """
    total_bits = len(fp_vector)
    active_bits = int(np.sum(fp_vector))
    inactive_bits = int(total_bits - active_bits)
    density_pct = round((active_bits / total_bits) * 100, 2)

    aromatic_rings = rdMolDescriptors.CalcNumAromaticRings(mol) if mol else 0
    aliphatic_rings = rdMolDescriptors.CalcNumAliphaticRings(mol) if mol else 0
    total_rings = rdMolDescriptors.CalcNumRings(mol) if mol else 0
    aromatic_carbocycles = rdMolDescriptors.CalcNumAromaticCarbocycles(mol) if mol else 0
    aromatic_heterocycles = rdMolDescriptors.CalcNumAromaticHeterocycles(mol) if mol else 0
    aliphatic_carbocycles = rdMolDescriptors.CalcNumAliphaticCarbocycles(mol) if mol else 0
    aliphatic_heterocycles = rdMolDescriptors.CalcNumAliphaticHeterocycles(mol) if mol else 0
    carbocyclic_rings = aromatic_carbocycles + aliphatic_carbocycles
    heterocyclic_rings = aromatic_heterocycles + aliphatic_heterocycles
    saturated_rings = rdMolDescriptors.CalcNumSaturatedRings(mol) if mol else 0

    heavy_atoms = mol.GetNumHeavyAtoms() if mol else 0
    aromatic_atoms = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic()) if mol else 0
    aromatic_proportion = round(aromatic_atoms / max(1, heavy_atoms), 3)

    return {
        "total_bits": total_bits,
        "active_bits": active_bits,
        "inactive_bits": inactive_bits,
        "bit_density_pct": density_pct,
        "aromatic_rings": aromatic_rings,
        "aliphatic_rings": aliphatic_rings,
        "total_rings": total_rings,
        "aromatic_carbocycles": aromatic_carbocycles,
        "aromatic_heterocycles": aromatic_heterocycles,
        "carbocyclic_rings": carbocyclic_rings,
        "heterocyclic_rings": heterocyclic_rings,
        "saturated_rings": saturated_rings,
        "heavy_atoms": heavy_atoms,
        "aromatic_atoms": aromatic_atoms,
        "aromatic_proportion": aromatic_proportion
    }


_DATASET_CACHE = None

def _get_dataset_cache() -> List[Dict[str, Any]]:
    """Loads and caches reference compounds from cleaned_dataset.csv for high-speed similarity lookup."""
    global _DATASET_CACHE
    if _DATASET_CACHE is None:
        if os.path.exists(CLEANED_CSV_PATH):
            try:
                df = pd.read_csv(CLEANED_CSV_PATH)
                entries = []
                for _, row in df.iterrows():
                    smi = str(row.get("smiles", ""))
                    cid = str(row.get("Compound ChEMBL ID", ""))
                    name = str(row.get("Name", "")) if pd.notna(row.get("Name")) and row.get("Name") else cid
                    label = int(row.get("clinical_label", 0))
                    mol = Chem.MolFromSmiles(smi)
                    if mol is not None:
                        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
                        entries.append({
                            "chembl_id": cid,
                            "name": name,
                            "smiles": smi,
                            "clinical_label": label,
                            "fp_bitvect": fp
                        })
                _DATASET_CACHE = entries
            except Exception:
                _DATASET_CACHE = []
        else:
            _DATASET_CACHE = []
    return _DATASET_CACHE


def compute_nearest_neighbors_tanimoto(query_mol: Chem.Mol, top_k: int = 5) -> List[Dict[str, Any]]:
    """
    Computes Morgan fingerprint Tanimoto structural similarity between the query molecule
    and all reference compounds in the ChEMBL dataset, returning the top_k most similar compounds.
    """
    if query_mol is None:
        return []

    query_fp = AllChem.GetMorganFingerprintAsBitVect(query_mol, radius=2, nBits=2048)
    cache = _get_dataset_cache()

    results = []
    for item in cache:
        sim = float(DataStructs.TanimotoSimilarity(query_fp, item["fp_bitvect"]))
        results.append({
            "chembl_id": item["chembl_id"],
            "name": item["name"],
            "smiles": item["smiles"],
            "tanimoto_similarity": round(sim, 4),
            "ground_truth_label": "Active" if item["clinical_label"] == 1 else "Inactive",
            "is_active": (item["clinical_label"] == 1)
        })

    # Sort descending by Tanimoto similarity
    results.sort(key=lambda x: x["tanimoto_similarity"], reverse=True)
    return results[:top_k]


def compute_applicability_domain_score(query_mol: Chem.Mol) -> Dict[str, Any]:
    """
    Computes the QSAR Applicability Domain score based on maximum Tanimoto structural similarity
    against the reference ChEMBL training cohort (2048-bit Morgan structural fingerprints).
    Categorizes the molecule into:
    - High (>= 0.70): Within core applicability domain (reliable interpolation)
    - Moderate (0.40 - 0.69): Borderline applicability domain (partial analog overlap)
    - Low (< 0.40): Outside primary domain (novel chemotype; extrapolation caution)
    """
    if query_mol is None:
        return {
            "max_similarity": 0.0,
            "tier": "Unknown",
            "tier_color": "#64748B",
            "interpretation": "Unable to compute applicability domain for invalid chemical structure.",
            "nearest_compound": None
        }

    neighbors = compute_nearest_neighbors_tanimoto(query_mol, top_k=1)
    if not neighbors:
        return {
            "max_similarity": 0.0,
            "tier": "Low",
            "tier_color": "#EF4444",
            "interpretation": "No reference compounds available in training repository.",
            "nearest_compound": None
        }

    top_hit = neighbors[0]
    max_sim = float(top_hit["tanimoto_similarity"])

    if max_sim >= 0.70:
        tier = "High"
        tier_color = "#10B981"
        desc = "Within core applicability domain. Strong structural analogs exist in the training cohort."
    elif max_sim >= 0.40:
        tier = "Moderate"
        tier_color = "#F59E0B"
        desc = "Borderline applicability domain. Partial scaffold or pharmacophore overlap with training cohort."
    else:
        tier = "Low"
        tier_color = "#EF4444"
        desc = "Outside primary applicability domain (distant chemotype). Predictions carry higher extrapolation uncertainty."

    return {
        "max_similarity": round(max_sim, 4),
        "in_domain": bool(max_sim >= 0.35),
        "tier": tier,
        "tier_color": tier_color,
        "interpretation": desc,
        "nearest_compound": top_hit
    }


def _format_clinical_phase(max_phase: Any) -> str:
    """Formats ChEMBL max_phase into a human-readable clinical stage."""
    if max_phase is None or str(max_phase).strip() == "":
        return "Preclinical / Unindexed"
    try:
        phase_val = float(max_phase)
        if phase_val >= 4.0:
            return "Phase 4 (Approved Drug)"
        if phase_val >= 3.0:
            return "Phase 3 Clinical Trial"
        if phase_val >= 2.0:
            return "Phase 2 Clinical Trial"
        if phase_val >= 1.0:
            return "Phase 1 Clinical Trial"
        return "Preclinical (Phase 0)"
    except (TypeError, ValueError):
        return "Preclinical / Unindexed"


ONCOLOGY_MECH_KEYWORDS = (
    "egfr", "erbb", "her2", "parp", "vegfr", "bcr-abl", "abl1", "braf", "raf",
    "cdk", "tubulin", "microtubule", "topoisomerase", "retinoid", "rxr", "rar",
    "estrogen receptor", "androgen receptor", "aromatase", "dihydrofolate",
    "thymidylate", "proteasome", "hdac", "histone deacetylase", "bcl-2", "alk",
    "flt3", "btk", "mek", "mtor", "pi3k", "akt", "pdgfr", "kit", "ret",
    "antineoplastic", "apoptosis", "checkpoint", "poly [adp-ribose]"
)


def fetch_external_compound_intel(smiles: str) -> Dict[str, Any]:
    """
    Fault-tolerant live chemical intelligence lookup using official PubChem PUG-REST
    and ChEMBL REST APIs (/molecule.json, /mechanism.json, /activity.json?pchembl_value__gte=6.0).
    Strictly informational / calibration-aware: never used as ML training features.
    """
    fallback = {
        "found": False,
        "official_name": None,
        "iupac_name": None,
        "molecular_formula": None,
        "pubchem_cid": None,
        "chembl_id": None,
        "max_phase": None,
        "clinical_phase_label": "Preclinical / Unindexed",
        "bioactivity_count": None,
        "potent_bioactivity_count": None,
        "mechanism_of_action": None,
        "has_oncology_evidence": False,
        "source_status": "Novel / Unindexed Structure — Pure Computational Screening"
    }
    if requests is None or not smiles or not str(smiles).strip():
        return fallback

    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return fallback

    canon_smi = Chem.MolToSmiles(mol, canonical=True)
    inchi_key = Chem.MolToInchiKey(mol)

    official_name = None
    iupac_name = None
    mol_formula = None
    pubchem_cid = None
    chembl_id = None
    max_phase = None
    bioactivity_count = None
    potent_bioactivity_count = None
    mechanisms: List[str] = []

    # 1. PubChem PUG-REST POST lookup
    try:
        pubchem_url = (
            "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/"
            "property/Title,IUPACName,MolecularFormula/JSON"
        )
        resp = requests.post(pubchem_url, data={"smiles": canon_smi}, timeout=2)
        if resp.status_code == 200:
            props_list = resp.json().get("PropertyTable", {}).get("Properties", [])
            if props_list:
                p0 = props_list[0]
                pubchem_cid = p0.get("CID")
                official_name = p0.get("Title") or official_name
                iupac_name = p0.get("IUPACName")
                mol_formula = p0.get("MolecularFormula")
    except Exception:
        pass

    # 2. ChEMBL REST API molecule lookup (canonical SMILES, then InChIKey fallback)
    try:
        chembl_mol_url = "https://www.ebi.ac.uk/chembl/api/data/molecule.json"
        m_data = None
        for params in (
            {"molecule_structures__canonical_smiles__exact": canon_smi, "limit": 1},
            {"molecule_structures__standard_inchi_key__exact": inchi_key, "limit": 1},
        ):
            resp = requests.get(chembl_mol_url, params=params, headers={"Accept": "application/json"}, timeout=2)
            if resp.status_code == 200:
                mols = resp.json().get("molecules", [])
                if mols:
                    m_data = mols[0]
                    break
        if m_data:
            chembl_id = m_data.get("molecule_chembl_id")
            max_phase = m_data.get("max_phase")
            if not official_name and m_data.get("pref_name"):
                official_name = m_data.get("pref_name")
    except Exception:
        pass

    # 3. ChEMBL bioactivity counts (total and potent pChEMBL >= 6.0) + mechanism of action
    if chembl_id:
        try:
            resp = requests.get(
                "https://www.ebi.ac.uk/chembl/api/data/activity.json",
                params={"molecule_chembl_id": chembl_id, "limit": 1},
                headers={"Accept": "application/json"},
                timeout=2
            )
            if resp.status_code == 200:
                bioactivity_count = resp.json().get("page_meta", {}).get("total_count")
        except Exception:
            pass

        try:
            resp_pot = requests.get(
                "https://www.ebi.ac.uk/chembl/api/data/activity.json",
                params={"molecule_chembl_id": chembl_id, "pchembl_value__gte": 6.0, "limit": 5},
                headers={"Accept": "application/json"},
                timeout=2
            )
            if resp_pot.status_code == 200:
                potent_bioactivity_count = resp_pot.json().get("page_meta", {}).get("total_count")
        except Exception:
            pass

        try:
            resp_mech = requests.get(
                "https://www.ebi.ac.uk/chembl/api/data/mechanism.json",
                params={"molecule_chembl_id": chembl_id, "limit": 5},
                headers={"Accept": "application/json"},
                timeout=2
            )
            if resp_mech.status_code == 200:
                for m_item in resp_mech.json().get("mechanisms", []):
                    moa = m_item.get("mechanism_of_action")
                    if moa and moa not in mechanisms:
                        mechanisms.append(moa)
        except Exception:
            pass

    found = bool(pubchem_cid is not None or chembl_id is not None)
    if not found:
        return fallback

    moa_str = "; ".join(mechanisms[:2]) if mechanisms else None
    moa_lower = (moa_str or "").lower()
    has_oncology_mech = any(kw in moa_lower for kw in ONCOLOGY_MECH_KEYWORDS)
    has_potency = (potent_bioactivity_count is not None and int(potent_bioactivity_count) >= 1)
    has_oncology_evidence = bool(has_oncology_mech and (has_potency or (max_phase is not None and float(max_phase) >= 1.0)))

    return {
        "found": True,
        "official_name": official_name,
        "iupac_name": iupac_name,
        "molecular_formula": mol_formula,
        "pubchem_cid": pubchem_cid,
        "chembl_id": chembl_id,
        "max_phase": max_phase,
        "clinical_phase_label": _format_clinical_phase(max_phase),
        "bioactivity_count": bioactivity_count,
        "potent_bioactivity_count": potent_bioactivity_count,
        "mechanism_of_action": moa_str,
        "has_oncology_evidence": has_oncology_evidence,
        "source_status": "Resolved via PubChem / ChEMBL"
    }

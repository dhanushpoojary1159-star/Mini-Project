"""
build_dataset.py
Expands data/cleaned_dataset.csv and data/morgan_fingerprints_features.csv
via the official ChEMBL REST API to ~450-500 active oncology compounds
(including major FDA anticancer drugs) and ~450-500 inactive controls.
"""

import os
import time
from typing import Dict, List, Any, Optional
import requests
import pandas as pd
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, QED, rdMolDescriptors

from core.chemistry import generate_morgan_fingerprint, get_molecular_properties

RDLogger.DisableLog('rdApp.*')

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CLEANED_CSV_PATH = os.path.join(DATA_DIR, "cleaned_dataset.csv")
FP_CSV_PATH = os.path.join(DATA_DIR, "morgan_fingerprints_features.csv")

CHEMBL_BASE = "https://www.ebi.ac.uk/chembl/api/data"
HEADERS = {"Accept": "application/json"}

NAMED_ACTIVE_DRUGS = {
    "Erlotinib": "C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1",
    "Gefitinib": "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
    "Osimertinib": "C=CC(=O)Nc1cc(Nc2nccc(-c3cn(C)c4ccccc34)n2)c(OC)cc1N(C)CCN(C)C",
    "Imatinib": "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
    "Olaparib": "O=C(c1cc(Cc2n[nH]c(=O)c3ccccc23)ccc1F)N1CCN(C(=O)C2CC2)CC1",
    "Paclitaxel": "CC(=O)O[C@H]1C(=O)[C@@]2(C)[C@H](O)C[C@H]3OC[C@]3(OC(C)=O)[C@H]2[C@H](OC(=O)c4ccccc4)[C@]5(O)C[C@@H](OC(=O)[C@H](O)[C@@H](NC(=O)c6ccccc6)c7ccccc7)C(=C1C5(C)C)C",
    "Docetaxel": "CC(=O)O[C@H]1C(=O)[C@@]2(C)[C@H](O)C[C@H]3OC[C@]3(O)[C@H]2[C@H](OC(=O)c4ccccc4)[C@]5(O)C[C@@H](OC(=O)[C@H](O)[C@@H](NC(=O)OC(C)(C)C)c6ccccc6)C(=C1C5(C)C)C",
    "Doxorubicin": "COc1cccc2C(=O)c3c(O)c4C(O)(C(=O)CO)CC(O)(C(=O)c4c(O)c3C(=O)c12)C",
    "Bexarotene": "Cc1cc2c(cc1C(=C)c1ccc(C(=O)O)cc1)C(C)(C)CCC2(C)C",
    "Sorafenib": "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1",
    "Tamoxifen": "CC/C(=C(/c1ccccc1)c1ccc(OCCN(C)C)cc1)c1ccccc1",
    "Methotrexate": "CN(Cc1cnc2nc(N)nc(N)c2n1)c1ccc(C(=O)N[C@@H](CCC(=O)O)C(=O)O)cc1",
}

NAMED_INACTIVE_CONTROLS = {
    "Aspirin": ("CHEMBL25", "CC(=O)Oc1ccccc1C(=O)O"),
    "Caffeine": ("CHEMBL113", "Cn1c(=O)c2c(ncn2C)n(C)c1=O"),
    "Paracetamol": ("CHEMBL112", "CC(=O)Nc1ccc(O)cc1"),
    "Ibuprofen": ("CHEMBL521", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"),
}

ONCOLOGY_TARGETS = [
    "CHEMBL203",   # EGFR
    "CHEMBL5145",  # BRAF
    "CHEMBL226",   # CDK4
    "CHEMBL3105",  # PARP1
    "CHEMBL1862",  # ABL1
    "CHEMBL279",   # VEGFR2
    "CHEMBL206",   # ESR1
]


def _fetch_molecules_by_ids(chembl_ids: List[str]) -> List[Dict[str, Any]]:
    """Fetches molecule records from ChEMBL in batches of 50."""
    out = []
    for i in range(0, len(chembl_ids), 50):
        batch = chembl_ids[i:i + 50]
        try:
            resp = requests.get(
                f"{CHEMBL_BASE}/molecule.json",
                params={"molecule_chembl_id__in": ",".join(batch), "limit": 50},
                headers=HEADERS,
                timeout=12
            )
            if resp.status_code == 200:
                out.extend(resp.json().get("molecules", []))
        except Exception as e:
            print(f"[build_dataset] Batch fetch warning: {e}")
    return out


def _make_row(chembl_id: str, name: str, max_phase: float, smiles: str, label: int) -> Optional[Dict[str, Any]]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    canon_smi = Chem.MolToSmiles(mol, canonical=True)
    props = get_molecular_properties(mol)
    return {
        "Compound ChEMBL ID": chembl_id,
        "Name": name or chembl_id,
        "Max Phase": max_phase,
        "Molecular Weight": props["molecular_weight"],
        "Targets": 1,
        "Bioactivities": 1,
        "AlogP": props["alogp"],
        "Polar Surface Area": props["polar_surface_area"],
        "HBA": props["hba"],
        "HBD": props["hbd"],
        "#RO5 Violations": props["ro5_violations"],
        "#Rotatable Bonds": props["rotatable_bonds"],
        "QED Weighted": props["qed_score"],
        "Aromatic Rings": props["aromatic_rings"],
        "Heavy Atoms": props["heavy_atoms"],
        "Np Likeness Score": 0.0,
        "Molecular Formula": rdMolDescriptors.CalcMolFormula(mol),
        "Inchi Key": Chem.MolToInchiKey(mol),
        "Withdrawn Flag": 0,
        "smiles": canon_smi,
        "mol_wt_rdkit": props["molecular_weight"],
        "clinical_label": int(label),
    }


def build_expanded_dataset(target_per_class: int = 450):
    print("=" * 70)
    print("BUILDING EXPANDED CHEMBL ONCOLOGY DATASET")
    print("=" * 70)

    records_by_smi: Dict[str, Dict[str, Any]] = {}

    # 1. Seed from existing cleaned_dataset.csv
    if os.path.exists(CLEANED_CSV_PATH):
        df_orig = pd.read_csv(CLEANED_CSV_PATH)
        for _, r in df_orig.iterrows():
            row = _make_row(
                str(r.get("Compound ChEMBL ID", "")),
                str(r.get("Name", "")) if pd.notna(r.get("Name")) else "",
                float(r.get("Max Phase", 0.0)) if pd.notna(r.get("Max Phase")) else 0.0,
                str(r.get("smiles", "")),
                int(r.get("clinical_label", 0))
            )
            if row:
                records_by_smi[row["smiles"]] = row
        print(f"[1/4] Loaded {len(records_by_smi)} existing compounds from cleaned_dataset.csv")

    # 2. Ensure all 12 named FDA anticancer drugs are included as Active (1)
    for drug_name, smi in NAMED_ACTIVE_DRUGS.items():
        row = _make_row(f"FDA_{drug_name.upper()}", drug_name, 4.0, smi, 1)
        if row:
            records_by_smi[row["smiles"]] = row

    # Ensure named inactive controls are included as Inactive (0)
    for ctrl_name, (cid, smi) in NAMED_INACTIVE_CONTROLS.items():
        row = _make_row(cid, ctrl_name, 0.0, smi, 0)
        if row:
            records_by_smi[row["smiles"]] = row

    # 3. Fetch potent active compounds (pChEMBL >= 6.0) across ChEMBL oncology targets
    active_ids: List[str] = []
    for tid in ONCOLOGY_TARGETS:
        try:
            resp = requests.get(
                f"{CHEMBL_BASE}/activity.json",
                params={"target_chembl_id": tid, "pchembl_value__gte": 6.0, "limit": 100},
                headers=HEADERS,
                timeout=12
            )
            if resp.status_code == 200:
                for act in resp.json().get("activities", []):
                    cid = act.get("molecule_chembl_id")
                    if cid and cid not in active_ids:
                        active_ids.append(cid)
        except Exception as e:
            print(f"[build_dataset] Target {tid} fetch warning: {e}")

    print(f"[2/4] Collected {len(active_ids)} candidate active ChEMBL IDs across {len(ONCOLOGY_TARGETS)} oncology targets")
    active_mols = _fetch_molecules_by_ids(active_ids[:550])
    for m in active_mols:
        cid = m.get("molecule_chembl_id")
        smi = (m.get("molecule_structures") or {}).get("canonical_smiles")
        if not cid or not smi:
            continue
        name = m.get("pref_name") or cid
        phase = float(m.get("max_phase") or 0.0)
        row = _make_row(cid, name, phase, smi, 1)
        if row and row["smiles"] not in records_by_smi:
            records_by_smi[row["smiles"]] = row

    # 4. Fetch inactive / weak-bioactivity ChEMBL compounds (IC50 >= 25,000 nM, max_phase=0)
    inactive_ids: List[str] = []
    for offset in [0, 200, 400]:
        try:
            resp = requests.get(
                f"{CHEMBL_BASE}/activity.json",
                params={
                    "standard_type": "IC50",
                    "standard_units": "nM",
                    "standard_value__gte": 25000,
                    "limit": 200,
                    "offset": offset
                },
                headers=HEADERS,
                timeout=12
            )
            if resp.status_code == 200:
                for act in resp.json().get("activities", []):
                    cid = act.get("molecule_chembl_id")
                    if cid and cid not in inactive_ids and cid not in active_ids:
                        inactive_ids.append(cid)
        except Exception as e:
            print(f"[build_dataset] Inactive fetch warning: {e}")

    print(f"[3/4] Collected {len(inactive_ids)} candidate inactive ChEMBL IDs")
    inactive_mols = _fetch_molecules_by_ids(inactive_ids[:450])
    for m in inactive_mols:
        cid = m.get("molecule_chembl_id")
        smi = (m.get("molecule_structures") or {}).get("canonical_smiles")
        if not cid or not smi:
            continue
        phase = float(m.get("max_phase") or 0.0)
        if phase > 0:
            continue
        name = m.get("pref_name") or cid
        row = _make_row(cid, name, 0.0, smi, 0)
        if row and row["smiles"] not in records_by_smi:
            records_by_smi[row["smiles"]] = row

    # Balance up to target_per_class each
    all_rows = list(records_by_smi.values())
    actives = [r for r in all_rows if r["clinical_label"] == 1]
    inactives = [r for r in all_rows if r["clinical_label"] == 0]

    # Ensure named drugs are always first so they are never truncated
    named_smi_set = {
        Chem.MolToSmiles(Chem.MolFromSmiles(s), canonical=True)
        for s in NAMED_ACTIVE_DRUGS.values()
        if Chem.MolFromSmiles(s)
    }
    actives.sort(key=lambda r: (r["smiles"] not in named_smi_set, r["Compound ChEMBL ID"]))
    actives = actives[:target_per_class]
    inactives = inactives[:target_per_class]

    final_rows = actives + inactives
    df_final = pd.DataFrame(final_rows)
    df_final.to_csv(CLEANED_CSV_PATH, index=False)

    # Regenerate 2048-bit morgan_fingerprints_features.csv
    fp_records = []
    bit_cols = [f"bit_{i}" for i in range(2048)]
    for _, r in df_final.iterrows():
        mol = Chem.MolFromSmiles(r["smiles"])
        fp = generate_morgan_fingerprint(mol, radius=2, n_bits=2048, use_chirality=False)
        fp_records.append([r["Compound ChEMBL ID"], int(r["clinical_label"])] + fp.tolist())

    df_fp = pd.DataFrame(fp_records, columns=["chembl_id", "clinical_label"] + bit_cols)
    df_fp.to_csv(FP_CSV_PATH, index=False)

    print(f"[4/4] Saved {len(df_final)} compounds ({len(actives)} Active, {len(inactives)} Inactive) to:")
    print(f"      - {CLEANED_CSV_PATH}")
    print(f"      - {FP_CSV_PATH}")


if __name__ == "__main__":
    build_expanded_dataset(target_per_class=450)

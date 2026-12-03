"""
build_generalized_dataset.py
Automated Multi-Target ChEMBL Dataset Builder:
Queries official ChEMBL REST API (/drug_indication.json, /molecule.json, /activity.json)
to collect:
- ~600-1,000 diverse Active oncology compounds (Phase 3/4 antineoplastic drugs + potent hits pChEMBL >= 6.5
  across PARP, EGFR, VEGFR, BCR-ABL, CDK4/6, Tubulin, Topoisomerase, and MCF-7/A549 assays)
- ~600-1,000 Inactive compounds (Phase 4 non-oncology drugs across cardiovascular/CNS/anti-infective
  classes + confirmed inactive assay records standard_value >= 30,000 nM)
Deduplicates by RDKit canonical SMILES and saves to data/cleaned_dataset.csv
and data/morgan_fingerprints_features.csv.
"""

import os
from typing import Dict, List, Any, Optional, Set
import requests
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

from core.chemistry import generate_morgan_fingerprint, get_molecular_properties

RDLogger.DisableLog('rdApp.*')

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CLEANED_CSV_PATH = os.path.join(DATA_DIR, "cleaned_dataset.csv")
FP_CSV_PATH = os.path.join(DATA_DIR, "morgan_fingerprints_features.csv")

CHEMBL_BASE = "https://www.ebi.ac.uk/chembl/api/data"
HEADERS = {"Accept": "application/json"}

ONCOLOGY_TERMS = (
    "neoplasm", "cancer", "carcinoma", "leukemia", "leukaemia",
    "lymphoma", "melanoma", "myeloma", "sarcoma", "tumor", "tumour",
    "glioblastoma", "antineoplastic"
)

# Diverse ChEMBL oncology targets & cell lines
ONCOLOGY_TARGETS = [
    "CHEMBL3105",     # PARP1
    "CHEMBL203",      # EGFR
    "CHEMBL279",      # VEGFR2
    "CHEMBL1862",     # ABL1 (BCR-ABL)
    "CHEMBL226",      # CDK4
    "CHEMBL3430912",  # CDK6
    "CHEMBL2095182",  # Tubulin beta
    "CHEMBL1806",     # DNA topoisomerase II alpha
    "CHEMBL387",      # MCF-7 cell line
    "CHEMBL392",      # A549 cell line
]


def _fetch_molecules_by_ids(chembl_ids: List[str], batch_size: int = 50) -> List[Dict[str, Any]]:
    out = []
    for i in range(0, len(chembl_ids), batch_size):
        batch = chembl_ids[i:i + batch_size]
        for attempt in range(2):
            try:
                resp = requests.get(
                    f"{CHEMBL_BASE}/molecule.json",
                    params={"molecule_chembl_id__in": ",".join(batch), "limit": batch_size},
                    headers=HEADERS,
                    timeout=30
                )
                if resp.status_code == 200:
                    out.extend(resp.json().get("molecules", []))
                    break
            except Exception as e:
                if attempt == 1:
                    print(f"[build_generalized_dataset] Batch fetch warning: {e}")
    return out


def _make_row(chembl_id: str, name: str, max_phase: float, smiles: str, label: int) -> Optional[Dict[str, Any]]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumHeavyAtoms() < 4:
        return None
    canon_smi = Chem.MolToSmiles(mol, canonical=True)
    props = get_molecular_properties(mol)
    return {
        "Compound ChEMBL ID": chembl_id,
        "Name": name or chembl_id,
        "Max Phase": max_phase,
        "Targets": 1,
        "Bioactivities": 1,
        "Molecular Weight": props["molecular_weight"],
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


def _fetch_indication_ids(query_terms: List[str], min_phase: int = 3, limit_per_term: int = 200) -> Set[str]:
    ids: Set[str] = set()
    for term in query_terms:
        try:
            resp = requests.get(
                f"{CHEMBL_BASE}/drug_indication.json",
                params={
                    "mesh_heading__icontains": term,
                    "max_phase_for_ind__gte": min_phase,
                    "limit": limit_per_term
                },
                headers=HEADERS,
                timeout=15
            )
            if resp.status_code == 200:
                for item in resp.json().get("drug_indications", []):
                    cid = item.get("molecule_chembl_id")
                    if cid:
                        ids.add(cid)
        except Exception as e:
            print(f"[build_generalized_dataset] Indication '{term}' warning: {e}")
    return ids


def build_generalized_dataset(target_per_class: int = 750):
    print("=" * 72)
    print("AUTOMATED MULTI-TARGET CHEMBL GENERALIZED DATASET BUILDER")
    print("=" * 72)

    active_records: Dict[str, Dict[str, Any]] = {}
    inactive_records: Dict[str, Dict[str, Any]] = {}

    # 0. Seed from existing cleaned_dataset.csv if present
    if os.path.exists(CLEANED_CSV_PATH):
        df_existing = pd.read_csv(CLEANED_CSV_PATH)
        for _, r in df_existing.iterrows():
            row = _make_row(
                str(r.get("Compound ChEMBL ID", "")),
                str(r.get("Name", "")) if pd.notna(r.get("Name")) else "",
                float(r.get("Max Phase", 0.0)) if pd.notna(r.get("Max Phase")) else 0.0,
                str(r.get("smiles", "")),
                int(r.get("clinical_label", 0))
            )
            if row:
                if row["clinical_label"] == 1:
                    active_records[row["smiles"]] = row
                else:
                    inactive_records[row["smiles"]] = row
        print(f"[0/5] Seeded {len(active_records)} actives and {len(inactive_records)} inactives from existing CSV")

    # 1. Fetch Phase 3/4 antineoplastic drugs via /drug_indication.json if we need more actives
    oncology_ind_ids: Set[str] = set()
    if len(active_records) < target_per_class:
        oncology_ind_ids = _fetch_indication_ids(
            ["Neoplasms", "Carcinoma", "Leukemia", "Lymphoma"],
            min_phase=3,
            limit_per_term=250
        )
        print(f"[1/5] Fetched {len(oncology_ind_ids)} Phase 3/4 antineoplastic drug IDs from /drug_indication.json")
        for m in _fetch_molecules_by_ids(list(oncology_ind_ids)):
            cid = m.get("molecule_chembl_id")
            smi = (m.get("molecule_structures") or {}).get("canonical_smiles")
            if not cid or not smi:
                continue
            row = _make_row(cid, m.get("pref_name") or cid, float(m.get("max_phase") or 3.0), smi, 1)
            if row:
                active_records[row["smiles"]] = row
    else:
        print(f"[1/5] Skipping extra active indication fetch ({len(active_records)} actives already available)")

    # 2. Fetch potent hits (pchembl_value >= 6.5) if still < target_per_class
    potent_ids: Set[str] = set()
    if len(active_records) < target_per_class:
        for tid in ONCOLOGY_TARGETS:
            try:
                resp = requests.get(
                    f"{CHEMBL_BASE}/activity.json",
                    params={"target_chembl_id": tid, "pchembl_value__gte": 6.5, "limit": 120},
                    headers=HEADERS,
                    timeout=25
                )
                if resp.status_code == 200:
                    for act in resp.json().get("activities", []):
                        cid = act.get("molecule_chembl_id")
                        if cid and cid not in oncology_ind_ids:
                            potent_ids.add(cid)
            except Exception as e:
                print(f"[build_generalized_dataset] Target {tid} warning: {e}")

        print(f"[2/5] Collected {len(potent_ids)} potent hit IDs (pChEMBL >= 6.5)")
        for m in _fetch_molecules_by_ids(list(potent_ids)[:800]):
            cid = m.get("molecule_chembl_id")
            smi = (m.get("molecule_structures") or {}).get("canonical_smiles")
            if not cid or not smi:
                continue
            row = _make_row(cid, m.get("pref_name") or cid, float(m.get("max_phase") or 0.0), smi, 1)
            if row and row["smiles"] not in active_records:
                active_records[row["smiles"]] = row
    else:
        print(f"[2/5] Skipping extra active target fetch ({len(active_records)} actives already available)")

    # 3. Fetch Phase 4 non-oncology drugs in fast paginated /drug_indication.json calls
    non_onc_ids: Set[str] = set()
    active_cids = {r["Compound ChEMBL ID"] for r in active_records.values()}
    for offset in [0, 500, 1000]:
        try:
            resp = requests.get(
                f"{CHEMBL_BASE}/drug_indication.json",
                params={"max_phase_for_ind": 4, "limit": 500, "offset": offset},
                headers=HEADERS,
                timeout=30
            )
            if resp.status_code == 200:
                for item in resp.json().get("drug_indications", []):
                    cid = item.get("molecule_chembl_id")
                    mesh = str(item.get("mesh_heading", "")).lower()
                    efo = str(item.get("efo_term", "")).lower()
                    if any(t in mesh or t in efo for t in ONCOLOGY_TERMS):
                        continue
                    if cid and cid not in active_cids:
                        non_onc_ids.add(cid)
        except Exception as e:
            print(f"[build_generalized_dataset] Phase 4 offset={offset} warning: {e}")

    print(f"[3/5] Fetched {len(non_onc_ids)} Phase 4 non-oncology drug IDs from /drug_indication.json")
    for m in _fetch_molecules_by_ids(list(non_onc_ids)[:500]):
        cid = m.get("molecule_chembl_id")
        smi = (m.get("molecule_structures") or {}).get("canonical_smiles")
        if not cid or not smi:
            continue
        row = _make_row(cid, m.get("pref_name") or cid, 0.0, smi, 0)
        if row and row["smiles"] not in active_records:
            inactive_records[row["smiles"]] = row

    # 4. Fetch confirmed inactive assay records (standard_value >= 30,000 nM)
    inactive_assay_ids: Set[str] = set()
    for offset in [0, 500]:
        try:
            resp = requests.get(
                f"{CHEMBL_BASE}/activity.json",
                params={
                    "standard_type": "IC50",
                    "standard_units": "nM",
                    "standard_value__gte": 30000,
                    "limit": 500,
                    "offset": offset
                },
                headers=HEADERS,
                timeout=30
            )
            if resp.status_code == 200:
                for act in resp.json().get("activities", []):
                    cid = act.get("molecule_chembl_id")
                    if cid and cid not in active_cids and cid not in non_onc_ids:
                        inactive_assay_ids.add(cid)
        except Exception as e:
            print(f"[build_generalized_dataset] Inactive offset={offset} warning: {e}")

    print(f"[4/5] Collected {len(inactive_assay_ids)} confirmed inactive IC50 >= 30,000 nM IDs")
    for m in _fetch_molecules_by_ids(list(inactive_assay_ids)[:650]):
        cid = m.get("molecule_chembl_id")
        smi = (m.get("molecule_structures") or {}).get("canonical_smiles")
        if not cid or not smi:
            continue
        if float(m.get("max_phase") or 0.0) > 0:
            continue
        row = _make_row(cid, m.get("pref_name") or cid, 0.0, smi, 0)
        if row and row["smiles"] not in active_records and row["smiles"] not in inactive_records:
            inactive_records[row["smiles"]] = row

    # 5. Balance & Save
    actives = list(active_records.values())[:target_per_class]
    inactives = list(inactive_records.values())[:target_per_class]
    final_rows = actives + inactives
    df_final = pd.DataFrame(final_rows)
    df_final.to_csv(CLEANED_CSV_PATH, index=False)

    bit_cols = [f"bit_{i}" for i in range(2048)]
    fp_records = []
    for _, r in df_final.iterrows():
        mol = Chem.MolFromSmiles(r["smiles"])
        fp = generate_morgan_fingerprint(mol, radius=2, n_bits=2048, use_chirality=False)
        fp_records.append([r["Compound ChEMBL ID"], int(r["clinical_label"])] + fp.tolist())

    df_fp = pd.DataFrame(fp_records, columns=["chembl_id", "clinical_label"] + bit_cols)
    df_fp.to_csv(FP_CSV_PATH, index=False)

    print(f"[5/5] Saved {len(df_final)} deduplicated compounds ({len(actives)} Active, {len(inactives)} Inactive)")
    print(f"      - {CLEANED_CSV_PATH}")
    print(f"      - {FP_CSV_PATH}")


if __name__ == "__main__":
    build_generalized_dataset(target_per_class=750)

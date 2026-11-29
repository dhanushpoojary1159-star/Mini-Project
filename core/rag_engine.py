"""
Quantum Cancer Therapeutics Discovery - Table-RAG Module
Implements Stage 6 of the VTU Synopsis:
- Structured storage of screening outputs, molecular properties, and model inferences.
- Query intent parsing and tabular retrieval.
- Evidence-grounded synthesis answering exploratory scientific queries.
- Session-scoped retrieval from live screening results; no background dataset records.
"""

from datetime import datetime
from typing import Dict, Any, List, Optional
import pandas as pd


class TableRAGEngine:
    """
    Table-RAG engine for cancer therapeutics screening.
    Retrieves tabular molecular records and synthesizes evidence-grounded scientific summaries.
    Stores and retrieves only records supplied by live screening workflows.
    """
    def __init__(self):
        self.history_records: List[Dict[str, Any]] = []

    def add_inference_record(
        self,
        smiles: str,
        compound_name: str,
        props: Dict[str, Any],
        predictions: Dict[str, Any],
        source: str = "User Screening",
        record_store: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Stores an inference result with complete physicochemical properties
        and multi-model predictions in the selected record store.
        """
        target_records = self.history_records if record_store is None else record_store
        existing_index = next(
            (i for i, existing in enumerate(target_records) if existing.get("smiles") == smiles),
            None
        )
        if existing_index is None:
            compound_id = f"CAND-{len(target_records) + 1:04d}"
        else:
            compound_id = target_records[existing_index]["compound_id"]

        svm_res = predictions.get("svm", {})
        rf_res = predictions.get("rf", {})
        qsvm_res = predictions.get("qsvm", {})

        # Compute consensus: if 2 or more models predict Active
        active_votes = sum(
            1 for p in [svm_res.get("prediction"), rf_res.get("prediction"), qsvm_res.get("prediction")]
            if p == "Active"
        )
        total_models = sum(1 for m in [svm_res, rf_res, qsvm_res] if m)
        consensus = "Active" if (active_votes >= 2 or (total_models == 1 and active_votes == 1)) else "Inactive"

        record = {
            "compound_id": compound_id,
            "compound_name": compound_name or compound_id,
            "smiles": smiles,
            "molecular_weight": props.get("molecular_weight", 0.0),
            "alogp": props.get("alogp", 0.0),
            "polar_surface_area": props.get("polar_surface_area", 0.0),
            "hbd": props.get("hbd", 0),
            "hba": props.get("hba", 0),
            "ro5_violations": props.get("ro5_violations", 0),
            "is_druglike": props.get("is_druglike", True),
            "svm_pred": svm_res.get("prediction", "N/A"),
            "svm_conf": svm_res.get("confidence", 0.0),
            "rf_pred": rf_res.get("prediction", "N/A"),
            "rf_conf": rf_res.get("confidence", 0.0),
            "qsvm_pred": qsvm_res.get("prediction", "N/A"),
            "qsvm_conf": qsvm_res.get("confidence", 0.0),
            "consensus": consensus,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "source": source
        }
        if existing_index is None:
            target_records.append(record)
        else:
            target_records[existing_index] = record
        return record

    def get_table_df(
        self, records: Optional[List[Dict[str, Any]]] = None
    ) -> pd.DataFrame:
        """Returns screening records as a DataFrame, deduplicated by molecular structure."""
        source_records = self.history_records if records is None else records
        if not source_records:
            return pd.DataFrame()
        unique_records: Dict[str, Dict[str, Any]] = {}
        for index, record in enumerate(source_records):
            smiles = record.get("smiles")
            identity = str(smiles) if smiles else str(record.get("compound_id", index))
            unique_records[identity] = record
        return pd.DataFrame(unique_records.values())

    def query_rag(
        self, query: str, records: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, Any]:
        """
        Table-RAG Pipeline:
        1. Query parsing & intent classification
        2. Structured table retrieval
        3. Evidence-grounded synthesis
        """
        df = self.get_table_df(records)
        if df.empty:
            return {
                "query": query,
                "summary": "No compounds have been screened in this session.",
                "retrieved_count": 0,
                "retrieved_records": []
            }

        q_lower = query.lower()

        # Filtering logic based on intent
        filtered_df = df.copy()

        if "inactive" in q_lower or "negative" in q_lower:
            filtered_df = filtered_df[filtered_df["consensus"] == "Inactive"]
        elif "active" in q_lower or "promising" in q_lower or "hit" in q_lower:
            filtered_df = filtered_df[filtered_df["consensus"] == "Active"]

        if "high confidence" in q_lower or "confident" in q_lower:
            filtered_df = filtered_df[(filtered_df["svm_conf"] >= 0.70) | (filtered_df["rf_conf"] >= 0.70)]

        if "lipinski" in q_lower or "rule of 5" in q_lower or "druglike" in q_lower or "drug-like" in q_lower:
            filtered_df = filtered_df[filtered_df["is_druglike"] == True]

        if "disagree" in q_lower or "diverge" in q_lower or "difference" in q_lower or "qsvm vs" in q_lower:
            filtered_df = filtered_df[filtered_df["svm_pred"] != filtered_df["qsvm_pred"]]

        if "small molecule" in q_lower or "mw <" in q_lower or "molecular weight" in q_lower:
            filtered_df = filtered_df[filtered_df["molecular_weight"] <= 400.0]

        # Specific compound name match; preserve any filters already applied.
        compound_names = df["compound_name"].dropna().astype(str)
        for name in compound_names.unique():
            if name.lower() in q_lower:
                filtered_df = filtered_df[
                    filtered_df["compound_name"].astype(str).str.lower() == name.lower()
                ]
                break

        if len(filtered_df) == 0:
            return {
                "query": query,
                "summary": (
                    "### [Table-RAG] Discovery Summary\n"
                    f"**Query Intent:** `{query}`\n"
                    "- No current-session compounds match these criteria."
                ),
                "retrieved_count": 0,
                "retrieved_records": []
            }

        # Synthesize evidence-grounded summary
        total_retrieved = len(filtered_df)
        active_count = int((filtered_df["consensus"] == "Active").sum())
        inactive_count = total_retrieved - active_count
        avg_mw = round(float(filtered_df["molecular_weight"].mean()), 2) if total_retrieved > 0 else 0.0
        avg_logp = round(float(filtered_df["alogp"].mean()), 2) if total_retrieved > 0 else 0.0
        druglike_pct = round(100.0 * float(filtered_df["is_druglike"].mean()), 1) if total_retrieved > 0 else 0.0

        summary_lines = [
            f"### [Table-RAG] Discovery Summary",
            f"**Query Intent:** `{query}`",
            f"- **Retrieved Records:** {total_retrieved} current-session candidate molecules match the criteria.",
            f"- **Bioactivity Breakdown:** **{active_count} Active** ({round(100*active_count/max(1,total_retrieved), 1)}%) | **{inactive_count} Inactive**.",
            f"- **Physicochemical Profile:** Mean MW = **{avg_mw} g/mol**, Mean AlogP = **{avg_logp}**, Lipinski Rule of 5 Compliance = **{druglike_pct}%**.",
            ""
        ]

        # Top highlighted candidates
        if active_count > 0:
            top_actives = filtered_df[filtered_df["consensus"] == "Active"].head(5)
            summary_lines.append("**Top Retrieved Active Cancer Candidates:**")
            for _, row in top_actives.iterrows():
                summary_lines.append(
                    f"1. **{row['compound_name']}** (ID: `{row['compound_id']}`) — "
                    f"SVM Conf: `{row['svm_conf']}`, RF Conf: `{row['rf_conf']}`, QSVM Conf: `{row['qsvm_conf']}` | "
                    f"MW: `{row['molecular_weight']}`, LogP: `{row['alogp']}`"
                )
            summary_lines.append("")

        valid_predictions = {"Active", "Inactive"}
        divergent = filtered_df[
            filtered_df["svm_pred"].isin(valid_predictions)
            & filtered_df["qsvm_pred"].isin(valid_predictions)
            & (filtered_df["svm_pred"] != filtered_df["qsvm_pred"])
        ]
        if len(divergent) == 1 and total_retrieved == 1:
            row = divergent.iloc[0]
            summary_lines.append(
                f"> **Model divergence for {row['compound_name']}:** Classical SVM (RBF) predicts "
                f"**{row['svm_pred']}**, while QSVM predicts **{row['qsvm_pred']}**. Individual compounds "
                "near a decision boundary in the high-dimensional Morgan fingerprint space can show kernel "
                "variance between RBF and quantum feature maps. Treat this as model uncertainty for this "
                "molecule, not as a contradictory measurement."
            )
        elif len(divergent):
            summary_lines.append(
                f"> **Model divergence:** Classical SVM (RBF) and QSVM differ for "
                f"**{len(divergent)} of {total_retrieved}** retrieved compounds. Molecules near a decision "
                "boundary in the high-dimensional Morgan fingerprint space can show kernel variance between "
                "RBF and quantum feature maps."
            )
        else:
            summary_lines.append(
                "> Classical SVM (RBF) and QSVM predictions agree for the retrieved compounds where both "
                "model predictions are available."
            )

        summary_text = "\n".join(summary_lines)

        return {
            "query": query,
            "summary": summary_text,
            "retrieved_count": total_retrieved,
            "retrieved_records": filtered_df.to_dict(orient="records")
        }


# Singleton instance
rag_engine = TableRAGEngine()

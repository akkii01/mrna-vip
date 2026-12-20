"""Automated Pytest Verification Suite for Moderna mRNA-VIP (FR-1.1 through FR-5.3)."""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.attention import encode_sequence, self_attention
from src.data_pipeline import validate_columns
from src.rag_index import query_guidelines
from src.report_generator import generate_report
from src.schemas import ClinicalSafetyReport


def test_fr1_data_validation_and_clean_csv():
    """FR-1.1, FR-1.2, FR-1.7: Column validation error, zero nulls, and reloadable joblib model."""
    bad_df = pd.DataFrame({"Patient_ID": ["P1"], "Age": [30]})
    with pytest.raises(ValueError, match="Biomarker_Level"):
        validate_columns(bad_df)

    clean_df = pd.read_csv(ROOT / "data/patient_records_clean.csv", keep_default_na=False)
    assert len(clean_df) == 500
    assert clean_df.isnull().sum().sum() == 0
    assert (clean_df["Prior_Reaction_History"] == "None").sum() >= 291

    model = joblib.load(ROOT / "outputs/risk_model.joblib")
    assert hasattr(model, "predict_proba")


def test_fr2_self_attention_validation_and_math():
    """FR-2.1 to FR-2.5: Encoding shape, invalid base rejection, row-sums == 1.0, heatmap exists."""
    X = encode_sequence("ACGU")
    assert X.shape == (4, 8)

    with pytest.raises(ValueError):
        encode_sequence("ACGX")

    X15 = encode_sequence("ACGUACGUACGGCUA")
    weights, out = self_attention(X15)
    assert weights.shape == (15, 15)
    assert np.allclose(weights.sum(axis=1), 1.0, atol=1e-6)
    assert (ROOT / "outputs/figures/attention_heatmap.png").exists()


def test_fr3_rag_persistence_and_latency():
    """FR-3.3, FR-3.4, FR-3.5: Persisted ChromaDB query returns k=3 chunks with 0 < latency < 5s."""
    chunks, latency = query_guidelines("What are the storage requirements below -20C?", k=3)
    assert len(chunks) == 3
    assert 0.0 < latency < 5.0


def test_fr4_schema_retry_and_dose_guardrail():
    """FR-4.1, FR-4.3, FR-4.4, FR-4.5: Pydantic validation, 1-retry on malformed output, dose cap."""
    with pytest.raises(ValidationError):
        ClinicalSafetyReport(Eligible_For_Vaccine="not_a_bool", Recommended_Dose_mg=-1)

    calls = {"n": 0}

    def flaky_llm(_prompt: str) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            return "{malformed json"
        return ClinicalSafetyReport(
            Eligible_For_Vaccine=True,
            Recommended_Dose_mg=0.120,  # exceeds 100 mcg (0.100 mg) guideline cap
            Reasoning_Steps=["Test step"],
            FDA_Safety_Warnings_Cited=["Doses above 100 micrograms require secondary review."],
        ).model_dump_json()

    rep, _lat, attempts = generate_report(
        risk_label="Low",
        risk_probability=0.20,
        guideline_chunks=["Doses above 100 micrograms require secondary clinician review."],
        patient_summary="40-year-old test patient, candidate dose 120mcg",
        candidate_dose_mcg=120.0,
        llm_callable=flaky_llm,
    )
    assert attempts == 2  # exactly 1 retry triggered
    assert rep.Eligible_For_Vaccine is False  # FR-4.4 guardrail enforced
    assert len(rep.Disclaimer) >= 10


def test_fr5_dashboard_and_deliverables():
    """FR-5.1, FR-5.3 & Sec 10: 3-panel dashboard exists at >= 150 DPI + reports exist."""
    dash_path = ROOT / "outputs/figures/dashboard.png"
    assert dash_path.exists()
    with Image.open(dash_path) as img:
        dpi = img.info.get("dpi", (0, 0))
        assert dpi[0] >= 149 and dpi[1] >= 149

    assert (ROOT / "outputs/reports/Moderna_mRNA_VIP_Report.md").exists()
    assert (ROOT / "outputs/reports/Moderna_mRNA_VIP_Report.pdf").exists()
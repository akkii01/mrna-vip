"""Module 4: Strict Pydantic Output Schema for Clinical Safety Reports (FR-4.1, FR-4.5)."""

from typing import List
from pydantic import BaseModel, Field, field_validator

REQUIRED_DISCLAIMER = (
    "DISCLAIMER: Student engineering project output for demonstration only — "
    "not real clinical or regulatory guidance. Do not use for medical decision-making."
)


class ClinicalSafetyReport(BaseModel):
    """FR-4.1: Enforces exact required fields and types for every generated safety report."""

    Eligible_For_Vaccine: bool = Field(
        ..., description="Whether the patient is eligible given risk score and guidelines"
    )
    Recommended_Dose_mg: float = Field(
        ..., ge=0.0, description="Recommended dose in mg (e.g., 50 mcg = 0.05 mg)"
    )
    Reasoning_Steps: List[str] = Field(
        ..., min_length=1, description="Ordered reasoning steps grounded in Modules 1 and 3"
    )
    FDA_Safety_Warnings_Cited: List[str] = Field(
        ..., min_length=1, description="Guideline excerpts cited from Module 3 RAG chunks"
    )
    Disclaimer: str = Field(
        default=REQUIRED_DISCLAIMER,
        min_length=10,
        description="Mandatory safety disclaimer present in every report",
    )

    @field_validator("Disclaimer")
    @classmethod
    def disclaimer_must_not_be_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("Disclaimer field must be non-empty.")
        return v.strip()
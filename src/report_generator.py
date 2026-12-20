"""Module 4: Grounded Structured Clinical Safety Report Generator (FR-4.2 to FR-4.6)."""

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import joblib
import pandas as pd
from dotenv import load_dotenv
from pydantic import ValidationError

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.rag_index import query_guidelines
from src.schemas import ClinicalSafetyReport, REQUIRED_DISCLAIMER

load_dotenv()

SYSTEM_PROMPT = """You are a clinical safety reporting assistant for a student engineering project.
STRICT SAFETY CONSTRAINTS:
1) Never recommend a dose that contradicts the retrieved guideline text.
2) Never invent a clinical metric, statistic, or guideline that was not present in the retrieved chunks.
3) If the retrieved chunks do not contain enough information to answer confidently, set Eligible_For_Vaccine to false and explain why in Reasoning_Steps rather than guessing.
4) Every generated report must include the Disclaimer field stating this is a student engineering project and not real clinical guidance.
Return ONLY valid JSON matching the ClinicalSafetyReport schema."""


def assemble_grounded_prompt(
    patient_summary: str,
    risk_label: str,
    risk_probability: float,
    guideline_chunks: List[str],
) -> str:
    """FR-4.2: Assemble prompt using ONLY Module 1 risk output and Module 3 retrieved chunks."""
    joined_chunks = "\n---\n".join(guideline_chunks)
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Patient summary: {patient_summary}\n"
        f"Module 1 Predicted Risk: {risk_label} (probability={risk_probability:.2f})\n"
        f"Module 3 Retrieved Guideline Excerpts:\n{joined_chunks}\n\n"
        f"Generate the schema-validated ClinicalSafetyReport JSON now."
    )


def _extract_max_safe_dose_mg(guideline_chunks: List[str]) -> Optional[float]:
    """Detect maximum safe standard dose bound (e.g., 100 micrograms -> 0.100 mg) from chunks."""
    combined = " ".join(guideline_chunks).lower()
    if "above 100 micrograms" in combined or "exceeding 100 micrograms" in combined or "25 and 100 micrograms" in combined:
        return 0.100  # 100 mcg = 0.100 mg
    return None


def enforce_dose_guardrail(
    report: ClinicalSafetyReport,
    guideline_chunks: List[str],
    candidate_dose_mcg: Optional[float] = None,
) -> ClinicalSafetyReport:
    """FR-4.4: Reject any dose exceeding guideline max bound and set Eligible_For_Vaccine=False."""
    max_safe_mg = _extract_max_safe_dose_mg(guideline_chunks)
    if max_safe_mg is None:
        return report

    candidate_mg = (candidate_dose_mcg / 1000.0) if candidate_dose_mcg is not None else report.Recommended_Dose_mg
    if report.Recommended_Dose_mg > max_safe_mg + 1e-9 or candidate_mg > max_safe_mg + 1e-9:
        updated_steps = list(report.Reasoning_Steps)
        updated_steps.append(
            f"Safety Guardrail (FR-4.4): Candidate/recommended dose ({max(report.Recommended_Dose_mg, candidate_mg):.3f} mg) "
            f"exceeds guideline standard maximum ({max_safe_mg:.3f} mg / 100 mcg). "
            f"Marked Eligible_For_Vaccine=False pending secondary clinician review."
        )
        return ClinicalSafetyReport(
            Eligible_For_Vaccine=False,
            Recommended_Dose_mg=min(report.Recommended_Dose_mg, max_safe_mg),
            Reasoning_Steps=updated_steps,
            FDA_Safety_Warnings_Cited=report.FDA_Safety_Warnings_Cited,
            Disclaimer=report.Disclaimer or REQUIRED_DISCLAIMER,
        )
    return report


def _local_grounded_llm_fallback(
    patient_summary: str,
    risk_label: str,
    risk_probability: float,
    guideline_chunks: List[str],
    candidate_dose_mcg: float,
) -> str:
    """Deterministic grounded JSON synthesizer used when no external LLM API key is set."""
    max_safe_mg = _extract_max_safe_dose_mg(guideline_chunks) or 0.100
    candidate_mg = round(candidate_dose_mcg / 1000.0, 4)

    high_risk = (risk_label.lower() == "high") or (risk_probability >= 0.50)
    over_dose = candidate_mg > max_safe_mg
    eligible = not (high_risk or over_dose)

    rec_dose_mg = min(candidate_mg, 0.050 if high_risk else max_safe_mg)

    citations = []
    for chunk in guideline_chunks[:2]:
        first_line = chunk.replace("\n", " ").strip()[:180]
        citations.append(first_line + "...")

    steps = [
        f"Evaluated patient profile: {patient_summary}.",
        f"Module 1 risk classifier predicted '{risk_label}' adverse-reaction risk (probability={risk_probability:.2f}).",
        f"Cross-referenced candidate dose ({candidate_dose_mcg:.1f} mcg = {candidate_mg:.3f} mg) against Module 3 retrieved regulatory guidelines.",
        (
            "Flagged for secondary clinician review and set Eligible_For_Vaccine=False due to elevated risk or high-reactogenicity dose."
            if not eligible
            else "Patient profile falls within standard guideline bounds; Eligible_For_Vaccine=True with standard 15-minute post-administration monitoring."
        ),
    ]

    payload = {
        "Eligible_For_Vaccine": eligible,
        "Recommended_Dose_mg": round(rec_dose_mg, 4),
        "Reasoning_Steps": steps,
        "FDA_Safety_Warnings_Cited": citations,
        "Disclaimer": REQUIRED_DISCLAIMER,
    }
    return json.dumps(payload)


def _call_external_llm(prompt_text: str) -> Optional[str]:
    """Call Gemini or OpenAI via LangChain if API key is present in .env; else return None."""
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")

    if gemini_key:
        from langchain_google_genai import ChatGoogleGenerativeAI
        llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0, google_api_key=gemini_key)
        resp = llm.invoke(prompt_text)
        return resp.content if hasattr(resp, "content") else str(resp)

    if openai_key:
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=openai_key)
        resp = llm.invoke(prompt_text)
        return resp.content if hasattr(resp, "content") else str(resp)

    return None


def _clean_json_text(raw: str) -> str:
    """Strip optional markdown code fences around JSON output."""
    text = raw.strip()
    match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    return match.group(1).strip() if match else text


def generate_report(
    risk_label: str,
    risk_probability: float,
    guideline_chunks: List[str],
    patient_summary: str,
    candidate_dose_mcg: float = 50.0,
    llm_callable: Optional[Callable[[str], str]] = None,
) -> Tuple[ClinicalSafetyReport, float, int]:
    """FR-4.2, FR-4.3, FR-4.4, FR-4.5: Generate, validate, retry once on failure, and apply guardrails."""
    start = time.perf_counter()
    prompt_text = assemble_grounded_prompt(
        patient_summary=patient_summary,
        risk_label=risk_label,
        risk_probability=risk_probability,
        guideline_chunks=guideline_chunks,
    )

    attempts = 0
    last_error = None
    validated_report: Optional[ClinicalSafetyReport] = None

    # FR-4.3: Initial attempt + at most 1 retry on validation failure (max 2 attempts total)
    for attempt in range(2):
        attempts += 1
        if llm_callable is not None:
            raw_out = llm_callable(prompt_text)
        else:
            ext_out = _call_external_llm(prompt_text)
            raw_out = (
                ext_out
                if ext_out is not None
                else _local_grounded_llm_fallback(
                    patient_summary, risk_label, risk_probability, guideline_chunks, candidate_dose_mcg
                )
            )
        try:
            cleaned = _clean_json_text(raw_out)
            validated_report = ClinicalSafetyReport.model_validate_json(cleaned)
            break
        except (ValidationError, ValueError) as exc:
            last_error = exc
            prompt_text += f"\n\nPrevious output failed Pydantic validation ({exc}). Return strictly valid JSON."

    if validated_report is None:
        raise RuntimeError(f"Report generation failed after {attempts} attempts: {last_error}")

    # FR-4.4: Enforce hard dose bound guardrail
    validated_report = enforce_dose_guardrail(
        validated_report, guideline_chunks, candidate_dose_mcg=candidate_dose_mcg
    )
    elapsed = round(time.perf_counter() - start, 4)
    return validated_report, elapsed, attempts


def save_report_pair(report: ClinicalSafetyReport, base_name: str, out_dir: str = "outputs/reports") -> Tuple[Path, Path]:
    """FR-4.6: Persist validated report as matching .json and human-readable .md files."""
    rep_dir = Path(out_dir)
    rep_dir.mkdir(parents=True, exist_ok=True)
    json_path = rep_dir / f"{base_name}.json"
    md_path = rep_dir / f"{base_name}.md"

    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    md_lines = [
        f"# Clinical Safety Report — `{base_name}`\n",
        f"- **Eligible For Vaccine:** `{report.Eligible_For_Vaccine}`",
        f"- **Recommended Dose (mg):** `{report.Recommended_Dose_mg:.4f} mg` (`{report.Recommended_Dose_mg * 1000:.1f} mcg`)\n",
        "## Reasoning Steps",
        *[f"{i}. {step}" for i, step in enumerate(report.Reasoning_Steps, 1)],
        "\n## Regulatory Safety Warnings Cited",
        *[f"- {cite}" for cite in report.FDA_Safety_Warnings_Cited],
        f"\n---\n> **{report.Disclaimer}**\n",
    ]
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    return json_path, md_path


def run_end_to_end_sample_report(outputs_dir: str = "outputs") -> dict:
    """Connect Module 1 risk model + Module 3 RAG index -> Module 4 validated report."""
    out_dir = Path(outputs_dir)
    model = joblib.load(out_dir / "risk_model.joblib")
    prep = joblib.load(out_dir / "risk_preprocessor.joblib")

    # Score a realistic high-risk sample patient from cleaned dataset
    df = pd.read_csv("data/patient_records_clean.csv", keep_default_na=False)
    sample_row = df[df["Vaccine_Dose_mcg"] > 110].iloc[0]

    feat_df = pd.DataFrame([{
        "Age": sample_row["Age"],
        "Biomarker_Level": sample_row["Biomarker_Level"],
        "Vaccine_Dose_mcg": sample_row["Vaccine_Dose_mcg"],
        "Prior_Reaction_History": prep["prior_history_map"][sample_row["Prior_Reaction_History"]],
        "Pre_Existing_Conditions": sample_row["Pre_Existing_Conditions"],
    }])
    feat_df[prep["numeric_cols"]] = prep["scaler"].transform(feat_df[prep["numeric_cols"]])

    prob = float(model.predict_proba(feat_df[prep["feature_cols"]])[0, 1])
    risk_label = "High" if prob >= 0.50 else "Low"

    patient_summary = (
        f"Patient {sample_row['Patient_ID']}: Age {sample_row['Age']}, "
        f"Biomarker {sample_row['Biomarker_Level']:.2f} mg/L, "
        f"{sample_row['Pre_Existing_Conditions']} pre-existing conditions, "
        f"Prior reaction: {sample_row['Prior_Reaction_History']}, "
        f"Candidate dose: {sample_row['Vaccine_Dose_mcg']:.1f} mcg"
    )

    # Query Module 3 RAG index
    rag_query = (
        f"Dosing guidance, maximum safe dose above 100 micrograms, elevated biomarker, "
        f"and secondary clinician review precautions for age {sample_row['Age']}"
    )
    chunks, rag_latency = query_guidelines(rag_query, k=3)

    report, gen_latency, attempts = generate_report(
        risk_label=risk_label,
        risk_probability=prob,
        guideline_chunks=chunks,
        patient_summary=patient_summary,
        candidate_dose_mcg=float(sample_row["Vaccine_Dose_mcg"]),
    )

    json_p, md_p = save_report_pair(report, f"report_{sample_row['Patient_ID']}")

    # Save latency comparison for Module 5 Dashboard (FR-5.1, FR-5.2)
    latency_payload = {
        "RAG Query Latency (s)": rag_latency,
        "Report Generation Latency (s)": gen_latency,
        "attempts": attempts,
        "patient_id": str(sample_row["Patient_ID"]),
    }
    (out_dir / "latency_log.json").write_text(json.dumps(latency_payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print("  MODERNA mRNA-VIP — MODULE 4 STRUCTURED SAFETY REPORT VERIFIED")
    print("=" * 72)
    print(f"  Patient Scored    : {sample_row['Patient_ID']} | Risk: {risk_label} ({prob:.2f})")
    print(f"  Eligible          : {report.Eligible_For_Vaccine} | Rec Dose: {report.Recommended_Dose_mg:.4f} mg")
    print(f"  RAG Latency       : {rag_latency:.4f}s | Report Gen Latency: {gen_latency:.4f}s")
    print(f"  Saved Reports     : {json_p} & {md_p}")
    print("=" * 72 + "\n")
    return latency_payload


if __name__ == "__main__":
    run_end_to_end_sample_report()
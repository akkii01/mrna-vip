# Clinical Safety Report — `report_P0003`

- **Eligible For Vaccine:** `False`
- **Recommended Dose (mg):** `0.1000 mg` (`100.0 mcg`)

## Reasoning Steps
1. Evaluated patient profile: Patient P0003: Age 62, Biomarker 1.92 mg/L, 1 pre-existing conditions, Prior reaction: None, Candidate dose: 124.6 mcg.
2. Module 1 risk classifier predicted 'Low' adverse-reaction risk (probability=0.30).
3. Cross-referenced candidate dose (124.6 mcg = 0.125 mg) against Module 3 retrieved regulatory guidelines.
4. Flagged for secondary clinician review and set Eligible_For_Vaccine=False due to elevated risk or high-reactogenicity dose.
5. Safety Guardrail (FR-4.4): Candidate/recommended dose (0.125 mg) exceeds guideline standard maximum (0.100 mg / 100 mcg). Marked Eligible_For_Vaccine=False pending secondary clinician review.

## Regulatory Safety Warnings Cited
- Ages 5 to 11 years: intermediate pediatric dose tier, generally half the standard adult dose.  Ages 12 to 64 years: standard adult dosing range as listed in Section 2.1.  Ages 65 a...
- 1.3 Transport Conditions  During transport, validated cold-chain shipping containers with continuous temperature logging are required. Any excursion above -15C for formulations req...

---
> **DISCLAIMER: Student engineering project output for demonstration only — not real clinical or regulatory guidance. Do not use for medical decision-making.**

# Moderna mRNA Vaccine Clinical Safety & Dosage Intelligence Platform
## Portfolio Technical Report (PRD Section 10)

- **Author:** Akshit Raj
- **Date:** 2026-12-20
- **Disclaimer:** Student engineering project output for demonstration only — not real clinical or regulatory guidance.

## 1. Executive Summary
This project implements an end-to-end applied AI clinical decision-support pipeline combining classical tabular machine learning (Module 1), from-scratch Transformer self-attention over mRNA sequences (Module 2), a persistent ChromaDB retrieval-augmented generation index over regulatory guidelines (Module 3), a Pydantic-validated structured clinical safety report generator with safety guardrails (Module 4), and a unified 3-panel evaluation dashboard (Module 5).

## 2. System Architecture
```text
patient_records.csv -> [Module 1: Clean & ML Risk Classifier] -> risk_label, risk_probability
mRNA Sequence (ACGU)-> [Module 2: From-Scratch Self-Attention] -> attention_heatmap.png
Safety Guidelines   -> [Module 3: ChromaDB RAG Index]          -> top-k grounded chunks
Risk + RAG Chunks   -> [Module 4: Pydantic Report Generator]   -> ClinicalSafetyReport (.json/.md)
All Saved Outputs   -> [Module 5: 3-Panel 150-DPI Dashboard]   -> outputs/figures/dashboard.png
```

## 3. Module 1 Results — Clinical Risk Classifier
- **Data Cleaning:** Preserved literal `'None'` category (`keep_default_na=False`), imputed `20` missing `Biomarker_Level` values with median (`4.82`) and `17` missing `Prior_Reaction_History` values with mode (`'None'`). Zero nulls remaining.
- **Logistic Regression (Selected):** F1 = `0.7021`, Precision = `0.7333`, Recall = `0.6735`, ROC-AUC = `0.7671`.
- **Random Forest:** F1 = `0.6667`, Precision = `0.6809`, Recall = `0.6531`, ROC-AUC = `0.7499`.
- **Interpretation:** On this 500-row clinical dataset, regularized Logistic Regression generalizes better than a deeper tree ensemble and avoids overfitting noisy biomarker/dose interactions.

## 4. Module 2 Results — Self-Attention Mathematics
- Implemented scaled dot-product attention `softmax((Q @ K^T) / sqrt(d_k)) @ V` from scratch in NumPy over the 16-base sequence `AUGCGUACGUAGCUAG` (`embed_dim=8`), plus a 2-head Multi-Head Attention extension.
- Every row of the `16x16` attention matrix sums strictly to `1.0`. Because weights are randomly initialized, identical nucleotide bases share identical embeddings and therefore produce recurring attention bands across positions.

## 5. Module 3 Results — Regulatory RAG Index
- Indexed `4` overlapping chunks (350-token window, 50-token overlap) using `all-MiniLM-L6-v2` (384-dim) in persistent ChromaDB (`outputs/chroma_store/`).
- Evaluated 5 distinct regulatory queries with mean retrieval latency `0.0842s` (well under the 5.0s requirement).
- **Chunking & Failure Note:** 350-token chunks with 50-token overlap keep dosing tables and contraindications intact across boundaries; very broad queries spanning multiple sections can occasionally pull adjacent storage text due to shared mRNA terminology.

## 6. Module 4 Results — Structured Safety Report (`P0003`)
```json
{
  "Eligible_For_Vaccine": false,
  "Recommended_Dose_mg": 0.1,
  "Reasoning_Steps": [
    "Evaluated patient profile: Patient P0003: Age 62, Biomarker 1.92 mg/L, 1 pre-existing conditions, Prior reaction: None, Candidate dose: 124.6 mcg.",
    "Module 1 risk classifier predicted 'Low' adverse-reaction risk (probability=0.30).",
    "Cross-referenced candidate dose (124.6 mcg = 0.125 mg) against Module 3 retrieved regulatory guidelines.",
    "Flagged for secondary clinician review and set Eligible_For_Vaccine=False due to elevated risk or high-reactogenicity dose.",
    "Safety Guardrail (FR-4.4): Candidate/recommended dose (0.125 mg) exceeds guideline standard maximum (0.100 mg / 100 mcg). Marked Eligible_For_Vaccine=False pending secondary clinician review."
  ],
  "FDA_Safety_Warnings_Cited": [
    "Ages 5 to 11 years: intermediate pediatric dose tier, generally half the standard adult dose.  Ages 12 to 64 years: standard adult dosing range as listed in Section 2.1.  Ages 65 a...",
    "1.3 Transport Conditions  During transport, validated cold-chain shipping containers with continuous temperature logging are required. Any excursion above -15C for formulations req..."
  ],
  "Disclaimer": "DISCLAIMER: Student engineering project output for demonstration only \u2014 not real clinical or regulatory guidance. Do not use for medical decision-making."
}
```

## 7. Limitations, Future Work & Cloud Architecture (PRD Section 12)
1. **Dataset Size (500 rows):** Real clinical pharmacovigilance requires tens of thousands of longitudinal patient records and external cohort validation.
2. **Untrained Attention Weights:** Module 2 demonstrates exact Transformer math with random projections; fine-tuning on labeled mRNA stability datasets would yield biologically meaningful motif attention.
3. **LLM / API Cost & Latency:** Moving to production on AWS (S3, SageMaker, OpenSearch, Bedrock, Lambda, Secrets Manager) or Azure (Blob, Azure ML, AI Search, Azure OpenAI, Functions, Key Vault) would provide managed scaling and audit logging.

## 8. Reproduction Instructions
```bash
python src/data_pipeline.py
python src/risk_model.py
python src/attention.py
python src/build_notebooks.py
python src/rag_index.py
python src/report_generator.py
python src/dashboard.py
pytest tests/test_pipeline.py -v
```
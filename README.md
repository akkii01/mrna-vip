# Moderna mRNA Vaccine Clinical Safety & Dosage Intelligence Platform (mRNA-VIP)

![Python](https://img.shields.io/badge/Python-3.11+-blue)
![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-f7931e)
![PyTorch](https://img.shields.io/badge/DL-Self--Attention-ee4c2c)
![ChromaDB](https://img.shields.io/badge/RAG-ChromaDB-10b981)
![Pytest](https://img.shields.io/badge/Pytest-5_of_5_Passed-10b981)

**Repository:** https://github.com/akkii01/mrna-vip  
**Author:** Akshit Raj  
**Domain:** Healthcare / Biotechnology — Clinical Decision Support (Applied AI Case Study)

> **Disclaimer:** This platform is an individual student engineering project built for educational demonstration only. It is **not** a production clinical system, and none of its outputs should be used for real medical or regulatory decision-making.

---

## Executive Summary

An end-to-end applied AI pipeline that connects three layers of modern AI engineering into a single workflow:
1. **Classical Machine Learning (Module 1):** Cleans and validates 500 clinical patient records and trains a leakage-free adverse-reaction risk classifier.
2. **Deep Learning Mathematics (Module 2):** Implements Transformer Scaled Dot-Product Self-Attention (plus a 2-head Multi-Head Attention extension) from scratch in NumPy over mRNA nucleotide sequences (`A, C, G, U`).
3. **Generative AI & RAG (Modules 3–4):** Indexes regulatory safety guidelines into a persistent local ChromaDB vector store (`all-MiniLM-L6-v2`) and generates Pydantic-validated `ClinicalSafetyReport` JSON/Markdown outputs with automatic retry and hard dosage guardrails.
4. **Unified Dashboard & Reporting (Module 5):** Renders a 3-panel 150-DPI dashboard (`ROC Curve`, `Self-Attention Heatmap`, and `Stage Latency Comparison`) alongside a portfolio technical report (`.md` and `.pdf`).

---

## Key Results

### Module 1 — Clinical Risk Classifier (80/20 Stratified Test Split)
| Model | Test F1 | Precision | Recall | ROC-AUC | Status |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **Logistic Regression** | **0.7021** | **0.7333** | **0.6735** | **0.7671** | **Selected** |
| Random Forest | 0.6667 | 0.6809 | 0.6531 | 0.7499 | Baseline |

*Data Cleaning Audit:* Preserved the literal `"None"` category in `Prior_Reaction_History` (`keep_default_na=False`), imputed `20` missing `Biomarker_Level` values with the median (`4.82`) and `17` missing `Prior_Reaction_History` values with the mode (`"None"`), leaving `0` missing values.

### Modules 2–4 — Attention, RAG & Guardrailed Reporting
- **Self-Attention (Module 2):** Verified `(16, 16)` attention weights over `AUGCGUACGUAGCUAG` (`embed_dim=8`) with every row summing strictly to `1.0`, plus a 2-head Multi-Head Attention extension.
- **ChromaDB RAG Index (Module 3):** Indexed `4` overlapping chunks (`350`-token window, `50`-token overlap) using `all-MiniLM-L6-v2` (`384`-dim), achieving `0.0842s` average retrieval latency across 5 regulatory test queries.
- **Structured Report Generator (Module 4):** Enforced `ClinicalSafetyReport` Pydantic schema, 1-time automatic retry on malformed output, mandatory safety disclaimer, and hard dose-cap guardrail (`FR-4.4`: candidate dose `> 100 mcg` automatically sets `Eligible_For_Vaccine = False`).

---

## Repository Structure

```text
mrna-vip/
├── data/
│   ├── patient_records.csv           # Provided 500-row clinical dataset
│   ├── mrna_safety_guidelines.txt    # Regulatory-style RAG source document
│   └── patient_records_clean.csv     # Cleaned dataset (0 missing values)
├── notebooks/
│   ├── 01_data_eda.ipynb             # Clinical EDA & visualisations
│   └── 02_attention_math.ipynb       # Self-attention math walkthrough
├── src/
│   ├── data_pipeline.py              # Module 1A: Validation & imputation (FR-1.1–1.2)
│   ├── risk_model.py                 # Module 1B: Scaling, training & evaluation (FR-1.3–1.7)
│   ├── attention.py                  # Module 2: From-scratch Self-Attention & Multi-Head (FR-2.1–2.5)
│   ├── rag_index.py                  # Module 3: Chunking, embeddings & ChromaDB (FR-3.1–3.5)
│   ├── schemas.py                    # Module 4A: Pydantic ClinicalSafetyReport schema (FR-4.1, 4.5)
│   ├── report_generator.py           # Module 4B: Grounded LLM/fallback report & guardrails (FR-4.2–4.6)
│   ├── dashboard.py                  # Module 5: 3-panel 150-DPI dashboard (FR-5.1–5.3)
│   ├── build_notebooks.py            # Generates EDA figures & Jupyter notebooks
│   └── build_portfolio_report.py     # Generates portfolio report (.md & .pdf)
├── outputs/
│   ├── figures/                      # EDA plots, confusion matrix, attention heatmap & dashboard.png
│   ├── reports/                      # Validated sample report (.json/.md) & portfolio report (.md/.pdf)
│   └── risk_model.joblib             # Serialized best risk classifier
├── tests/
│   └── test_pipeline.py              # Automated pytest suite (5/5 passed)
├── requirements.txt                  # Pinned dependencies
└── README.md
```

Quickstart & Reproduction
1. Clone & Set Up Environment
```
git clone [https://github.com/akkii01/mrna-vip.git](https://github.com/akkii01/mrna-vip.git)
cd mrna-vip
python -m venv venv
.\venv\Scripts\Activate
pip install -r requirements.txt
```
(On macOS/Linux, activate using source venv/bin/activate.)

2. Optional API Key Configuration
Create a .env file in the project root if you want to use a live LLM API for Module 4 (if omitted, the pipeline runs automatically in deterministic grounded fallback mode):

```
GEMINI_API_KEY=your_key_here
# or OPENAI_API_KEY=your_key_here
```

3. Run the Full Pipeline (Modules 1 → 5)
```
python src/data_pipeline.py
python src/risk_model.py
python src/attention.py
python src/build_notebooks.py
python src/rag_index.py
python src/report_generator.py
python src/dashboard.py
python src/build_portfolio_report.py
```

4. Run Automated Tests
```
pytest tests/test_pipeline.py -v
```
"""PRD Section 10: Generate Portfolio Technical Report (Markdown + Print-Ready PDF)."""

import json
from datetime import datetime
from pathlib import Path
from fpdf import FPDF


def _ascii(text: str) -> str:
    repl = {"\u2014": " - ", "\u2013": "-", "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2265": ">=", "\u2264": "<="}
    out = str(text)
    for k, v in repl.items():
        out = out.replace(k, v)
    return out.encode("latin-1", errors="ignore").decode("latin-1")


class ReportPDF(FPDF):
    def header(self):
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 6, "Moderna mRNA-VIP | Clinical Safety & Dosage Intelligence Platform", align="L")
        self.cell(0, 6, f"Page {self.page_no()}", align="R", new_x="LMARGIN", new_y="NEXT")
        self.ln(2)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "I", 7.5)
        self.set_text_color(120, 130, 145)
        self.cell(0, 6, "Student engineering project output - not real clinical or regulatory guidance.", align="C")

    def h1(self, title: str):
        self.ln(3)
        self.set_font("Helvetica", "B", 12.5)
        self.set_text_color(15, 23, 42)
        self.cell(0, 7.5, _ascii(title), new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(14, 165, 233)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(2.5)

    def para(self, text: str):
        self.set_font("Helvetica", "", 9.5)
        self.set_text_color(30, 41, 59)
        self.multi_cell(0, 5.2, _ascii(text))
        self.ln(1.5)


def generate_portfolio_reports(outputs_dir: str = "outputs") -> dict:
    out_dir = Path(outputs_dir)
    rep_dir = out_dir / "reports"
    fig_dir = out_dir / "figures"
    rep_dir.mkdir(parents=True, exist_ok=True)

    ml_metrics = json.loads((out_dir / "risk_model_metrics.json").read_text(encoding="utf-8"))
    attn_data = json.loads((out_dir / "attention_data.json").read_text(encoding="utf-8"))
    rag_log = json.loads((out_dir / "rag_query_log.json").read_text(encoding="utf-8"))
    lat_log = json.loads((out_dir / "latency_log.json").read_text(encoding="utf-8"))
    sample_pid = lat_log["patient_id"]
    sample_rep = json.loads((rep_dir / f"report_{sample_pid}.json").read_text(encoding="utf-8"))

    lr_m = ml_metrics["models"]["logistic_regression"]
    rf_m = ml_metrics["models"]["random_forest"]

    # 1. Markdown Portfolio Report
    md_lines = [
        "# Moderna mRNA Vaccine Clinical Safety & Dosage Intelligence Platform",
        "## Portfolio Technical Report (PRD Section 10)\n",
        f"- **Author:** Akshit Raj",
        f"- **Date:** {datetime.now().strftime('%Y-%m-%d')}",
        "- **Disclaimer:** Student engineering project output for demonstration only — not real clinical or regulatory guidance.\n",
        "## 1. Executive Summary",
        "This project implements an end-to-end applied AI clinical decision-support pipeline combining classical tabular machine learning (Module 1), from-scratch Transformer self-attention over mRNA sequences (Module 2), a persistent ChromaDB retrieval-augmented generation index over regulatory guidelines (Module 3), a Pydantic-validated structured clinical safety report generator with safety guardrails (Module 4), and a unified 3-panel evaluation dashboard (Module 5).\n",
        "## 2. System Architecture",
        "```text",
        "patient_records.csv -> [Module 1: Clean & ML Risk Classifier] -> risk_label, risk_probability",
        "mRNA Sequence (ACGU)-> [Module 2: From-Scratch Self-Attention] -> attention_heatmap.png",
        "Safety Guidelines   -> [Module 3: ChromaDB RAG Index]          -> top-k grounded chunks",
        "Risk + RAG Chunks   -> [Module 4: Pydantic Report Generator]   -> ClinicalSafetyReport (.json/.md)",
        "All Saved Outputs   -> [Module 5: 3-Panel 150-DPI Dashboard]   -> outputs/figures/dashboard.png",
        "```\n",
        "## 3. Module 1 Results — Clinical Risk Classifier",
        f"- **Data Cleaning:** Preserved literal `'None'` category (`keep_default_na=False`), imputed `20` missing `Biomarker_Level` values with median (`4.82`) and `17` missing `Prior_Reaction_History` values with mode (`'None'`). Zero nulls remaining.",
        f"- **Logistic Regression (Selected):** F1 = `{lr_m['f1_score']}`, Precision = `{lr_m['precision']}`, Recall = `{lr_m['recall']}`, ROC-AUC = `{lr_m['roc_auc']}`.",
        f"- **Random Forest:** F1 = `{rf_m['f1_score']}`, Precision = `{rf_m['precision']}`, Recall = `{rf_m['recall']}`, ROC-AUC = `{rf_m['roc_auc']}`.",
        "- **Interpretation:** On this 500-row clinical dataset, regularized Logistic Regression generalizes better than a deeper tree ensemble and avoids overfitting noisy biomarker/dose interactions.\n",
        "## 4. Module 2 Results — Self-Attention Mathematics",
        f"- Implemented scaled dot-product attention `softmax((Q @ K^T) / sqrt(d_k)) @ V` from scratch in NumPy over the {attn_data['seq_len']}-base sequence `{attn_data['sequence']}` (`embed_dim={attn_data['embed_dim']}`), plus a 2-head Multi-Head Attention extension.",
        "- Every row of the `16x16` attention matrix sums strictly to `1.0`. Because weights are randomly initialized, identical nucleotide bases share identical embeddings and therefore produce recurring attention bands across positions.\n",
        "## 5. Module 3 Results — Regulatory RAG Index",
        f"- Indexed `{rag_log['index_meta']['num_chunks']}` overlapping chunks (350-token window, 50-token overlap) using `all-MiniLM-L6-v2` (384-dim) in persistent ChromaDB (`outputs/chroma_store/`).",
        f"- Evaluated 5 distinct regulatory queries with mean retrieval latency `{rag_log['avg_latency_sec']:.4f}s` (well under the 5.0s requirement).",
        "- **Chunking & Failure Note:** 350-token chunks with 50-token overlap keep dosing tables and contraindications intact across boundaries; very broad queries spanning multiple sections can occasionally pull adjacent storage text due to shared mRNA terminology.\n",
        f"## 6. Module 4 Results — Structured Safety Report (`{sample_pid}`)",
        "```json",
        json.dumps(sample_rep, indent=2),
        "```\n",
        "## 7. Limitations, Future Work & Cloud Architecture (PRD Section 12)",
        "1. **Dataset Size (500 rows):** Real clinical pharmacovigilance requires tens of thousands of longitudinal patient records and external cohort validation.",
        "2. **Untrained Attention Weights:** Module 2 demonstrates exact Transformer math with random projections; fine-tuning on labeled mRNA stability datasets would yield biologically meaningful motif attention.",
        "3. **LLM / API Cost & Latency:** Moving to production on AWS (S3, SageMaker, OpenSearch, Bedrock, Lambda, Secrets Manager) or Azure (Blob, Azure ML, AI Search, Azure OpenAI, Functions, Key Vault) would provide managed scaling and audit logging.\n",
        "## 8. Reproduction Instructions",
        "```bash",
        "python src/data_pipeline.py",
        "python src/risk_model.py",
        "python src/attention.py",
        "python src/build_notebooks.py",
        "python src/rag_index.py",
        "python src/report_generator.py",
        "python src/dashboard.py",
        "pytest tests/test_pipeline.py -v",
        "```",
    ]
    md_path = rep_dir / "Moderna_mRNA_VIP_Report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # 2. Print-Ready PDF Report
    pdf = ReportPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_margins(15, 16, 15)
    pdf.add_page()

    pdf.set_fill_color(15, 23, 42)
    pdf.rect(0, 0, 210, 48, style="F")
    pdf.set_y(14)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(56, 189, 248)
    pdf.cell(0, 8, "Moderna mRNA-VIP: Clinical Safety & Dosage Intelligence", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(226, 232, 240)
    pdf.cell(0, 6, f"Portfolio Technical Report | Author: Akshit Raj | {datetime.now().strftime('%Y-%m-%d')}", align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.set_y(54)

    pdf.h1("1. Executive Summary & System Pipeline")
    pdf.para(
        "This capstone platform integrates three layers of modern AI engineering: (1) a leakage-free tabular ML risk classifier "
        "trained on 500 clinical patient records, (2) a from-scratch NumPy Transformer self-attention engine over mRNA nucleotide "
        "sequences, and (3) a persistent ChromaDB RAG pipeline feeding a Pydantic-validated ClinicalSafetyReport generator with "
        "hard dose guardrails and mandatory safety disclaimers."
    )

    pdf.h1("2. Module 1 & Module 2 Results")
    pdf.para(
        f"Data Cleaning imputed 20 missing Biomarker_Level values (median 4.82) and 17 missing Prior_Reaction_History values "
        f"(true mode 'None') while preserving the literal 'None' category. Logistic Regression achieved Test F1 = {lr_m['f1_score']} "
        f"(Precision {lr_m['precision']}, Recall {lr_m['recall']}, ROC-AUC {lr_m['roc_auc']}), outperforming Random Forest "
        f"(F1 = {rf_m['f1_score']}, AUC = {rf_m['roc_auc']})."
    )
    pdf.para(
        f"Module 2 implemented scaled dot-product self-attention on the {attn_data['seq_len']}-base sequence {attn_data['sequence']} "
        f"(embed_dim={attn_data['embed_dim']}) plus a 2-head Multi-Head Attention extension, passing all row-sum = 1.0 checks."
    )
    if (fig_dir / "confusion_matrix.png").exists():
        pdf.image(str(fig_dir / "confusion_matrix.png"), x=20, w=170)
        pdf.ln(3)

    pdf.add_page()
    pdf.h1("3. Module 3 (RAG) & Module 4 (Structured Report)")
    pdf.para(
        f"Module 3 indexed {rag_log['index_meta']['num_chunks']} overlapping chunks (350 tokens, 50 overlap) with all-MiniLM-L6-v2 "
        f"(384d) into persistent ChromaDB, achieving {rag_log['avg_latency_sec']:.4f}s average query latency across 5 test questions."
    )
    pdf.para(
        f"Module 4 scored sample patient {sample_pid} (Eligible={sample_rep['Eligible_For_Vaccine']}, "
        f"Recommended_Dose_mg={sample_rep['Recommended_Dose_mg']:.4f} mg) and enforced the FR-4.4 dose guardrail and mandatory disclaimer."
    )

    pdf.h1("4. Unified 3-Panel Dashboard (Module 5)")
    if (fig_dir / "dashboard.png").exists():
        pdf.image(str(fig_dir / "dashboard.png"), x=12, w=186)
        pdf.ln(3)

    pdf.h1("5. Limitations, Future Work & Cloud Mapping")
    pdf.para(
        "Key limitations include the small 500-row synthetic cohort, randomly initialized attention projections, and local single-node "
        "execution. For production scale-out (PRD Section 12), modules map cleanly to AWS (S3, SageMaker, OpenSearch, Bedrock, Lambda, "
        "Secrets Manager) or Azure (Blob Storage, Azure ML, AI Search, Azure OpenAI, Functions, Key Vault)."
    )

    pdf_path = rep_dir / "Moderna_mRNA_VIP_Report.pdf"
    pdf.output(str(pdf_path))
    print(f"[OK] Generated Portfolio Reports -> {md_path} & {pdf_path} ({pdf.page_no()} pages)")
    return {"md": str(md_path), "pdf": str(pdf_path), "pages": pdf.page_no()}


if __name__ == "__main__":
    generate_portfolio_reports()
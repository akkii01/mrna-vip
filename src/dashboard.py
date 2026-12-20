"""Module 5: Three-Panel Clinical Intelligence Dashboard (FR-5.1, FR-5.2, FR-5.3)."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def build_dashboard(
    outputs_dir: str = "outputs",
    save_path: str = "outputs/figures/dashboard.png",
) -> Path:
    """FR-5.1 to FR-5.3: Render 3-panel 150+ DPI dashboard directly from saved module outputs."""
    out_dir = Path(outputs_dir)
    roc_data = json.loads((out_dir / "roc_data.json").read_text(encoding="utf-8"))
    attn_data = json.loads((out_dir / "attention_data.json").read_text(encoding="utf-8"))
    rag_log = json.loads((out_dir / "rag_query_log.json").read_text(encoding="utf-8"))
    lat_log = json.loads((out_dir / "latency_log.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.4))
    fig.patch.set_facecolor("#0f172a")

    for ax in axes:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1", labelsize=8.5)
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#f8fafc")
        for spine in ax.spines.values():
            spine.set_color("#475569")

    # Panel A: Module 1 ML Risk Classifier ROC Curve
    fpr = roc_data["fpr"]
    tpr = roc_data["tpr"]
    roc_auc = roc_data["roc_auc"]
    best_model = roc_data["best_model"].replace("_", " ").title()

    axes[0].plot(fpr, tpr, color="#38bdf8", linewidth=2.4, label=f"{best_model} (AUC = {roc_auc:.3f})")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", linewidth=1.2, label="Random Baseline")
    axes[0].fill_between(fpr, tpr, alpha=0.15, color="#38bdf8")
    axes[0].set_title("Panel A: Clinical Risk Classifier ROC Curve", fontweight="bold", pad=10)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", facecolor="#0f172a", edgecolor="#475569", labelcolor="#e2e8f0")
    axes[0].grid(color="#334155", linestyle=":", linewidth=0.7)

    # Panel B: Module 2 mRNA Sequence Self-Attention Heatmap
    weights = np.array(attn_data["attention_weights"])
    seq = attn_data["sequence"]
    im = axes[1].imshow(weights, cmap="viridis", aspect="auto")
    axes[1].set_xticks(range(len(seq)))
    axes[1].set_yticks(range(len(seq)))
    axes[1].set_xticklabels(list(seq), fontsize=7.5)
    axes[1].set_yticklabels(list(seq), fontsize=7.5)
    axes[1].set_title("Panel B: mRNA Self-Attention Weights", fontweight="bold", pad=10)
    axes[1].set_xlabel("Key Position (Attending TO)")
    axes[1].set_ylabel("Query Position (Attending FROM)")
    cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="#cbd5e1", labelsize=7.5)
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#cbd5e1")

    # Panel C: Module 3 RAG vs Module 4 Report Generation Latency
    stages = ["RAG Retrieval\n(5-Query Avg)", "Structured Report\nGeneration"]
    values = [float(rag_log["avg_latency_sec"]), float(lat_log["Report Generation Latency (s)"])]
    bars = axes[2].bar(stages, values, color=["#10b981", "#c084fc"], width=0.5, edgecolor="#f8fafc", linewidth=0.8)
    for bar, val in zip(bars, values):
        axes[2].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(values) * 0.03,
            f"{val:.4f}s",
            ha="center",
            va="bottom",
            color="#f8fafc",
            fontweight="bold",
            fontsize=9.5,
        )
    axes[2].set_ylim(0, max(values) * 1.28)
    axes[2].set_title("Panel C: Pipeline Stage Latency Comparison", fontweight="bold", pad=10)
    axes[2].set_ylabel("Latency (Seconds)")
    axes[2].grid(axis="y", color="#334155", linestyle=":", linewidth=0.7)

    fig.suptitle(
        "Moderna mRNA-VIP — End-to-End Clinical Safety & Dosage Intelligence Dashboard",
        color="#38bdf8",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.02, 1, 0.93])

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[OK] Saved 3-panel 150-DPI dashboard -> {out_path}")
    return out_path


if __name__ == "__main__":
    build_dashboard()
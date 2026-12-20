"""Generate Week 1 EDA figures + PRD Section 3.3 Jupyter Notebooks (01_data_eda & 02_attention_math)."""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat as nbf
import pandas as pd
import seaborn as sns


def generate_eda_figures(
    clean_csv: str = "data/patient_records_clean.csv",
    fig_dir: str = "outputs/figures",
) -> None:
    """Week 1 DoD: Generate 3 EDA visualisations (distributions, correlation heatmap, class balance)."""
    out = Path(fig_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(clean_csv, keep_default_na=False)
    sns.set_theme(style="darkgrid")

    # 1. Numeric Distributions
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col, color in zip(
        axes,
        ["Age", "Biomarker_Level", "Vaccine_Dose_mcg"],
        ["#0ea5e9", "#f59e0b", "#10b981"],
    ):
        sns.histplot(df[col], kde=True, color=color, ax=ax)
        ax.set_title(f"{col} Distribution")
    fig.tight_layout()
    fig.savefig(out / "eda_distributions.png", dpi=150)
    plt.close(fig)

    # 2. Correlation Heatmap
    num_df = df.copy()
    num_df["Prior_Reaction_Num"] = num_df["Prior_Reaction_History"].map({"None": 0, "Mild": 1, "Moderate": 2})
    corr_cols = ["Age", "Biomarker_Level", "Pre_Existing_Conditions", "Vaccine_Dose_mcg", "Prior_Reaction_Num", "Reaction_Score"]
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(num_df[corr_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Clinical Feature Correlation Matrix")
    fig.tight_layout()
    fig.savefig(out / "eda_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # 3. Class Balance
    fig, ax = plt.subplots(figsize=(6, 4.2))
    counts = df["Reaction_Score"].value_counts().sort_index()
    ax.bar(["Low Risk (0)", "High Risk (1)"], counts.values, color=["#10b981", "#ef4444"])
    for i, v in enumerate(counts.values):
        ax.text(i, v + 5, f"{v} ({v/len(df)*100:.1f}%)", ha="center", fontweight="bold")
    ax.set_title("Target Class Balance (Reaction_Score)")
    ax.set_ylabel("Patient Count")
    fig.tight_layout()
    fig.savefig(out / "eda_class_balance.png", dpi=150)
    plt.close(fig)


def build_notebooks() -> None:
    """Create notebooks/01_data_eda.ipynb and notebooks/02_attention_math.ipynb."""
    nb_dir = Path("notebooks")
    nb_dir.mkdir(parents=True, exist_ok=True)

    # Notebook 1: Data EDA
    nb1 = nbf.v4.new_notebook()
    nb1["cells"] = [
        nbf.v4.new_markdown_cell(
            "# 01 — Clinical Patient Dataset Exploratory Data Analysis\n\n"
            "Profiles `patient_records_clean.csv` (500 rows, 7 columns) and inspects distributions, correlations, and class balance."
        ),
        nbf.v4.new_code_cell(
            "import pandas as pd\nfrom IPython.display import Image, display\n\n"
            "df = pd.read_csv('../data/patient_records_clean.csv', keep_default_na=False)\n"
            "print('Shape:', df.shape)\nprint('Missing values:', df.isnull().sum().sum())\n"
            "display(df.head())\ndisplay(df.describe().round(2))"
        ),
        nbf.v4.new_code_cell(
            "for img in ['eda_distributions.png', 'eda_correlation_heatmap.png', 'eda_class_balance.png', 'confusion_matrix.png']:\n"
            "    display(Image(filename=f'../outputs/figures/{img}'))"
        ),
    ]
    nbf.write(nb1, nb_dir / "01_data_eda.ipynb")

    # Notebook 2: Self-Attention Math
    nb2 = nbf.v4.new_notebook()
    nb2["cells"] = [
        nbf.v4.new_markdown_cell(
            "# 02 — Transformer Self-Attention Mathematics on mRNA Sequences\n\n"
            "Implements scaled dot-product attention from first principles:\n"
            "$$\\text{Attention}(Q, K, V) = \\text{softmax}\\left(\\frac{Q K^T}{\\sqrt{d_k}}\\right) V$$"
        ),
        nbf.v4.new_code_cell(
            "import sys\nsys.path.append('..')\nimport numpy as np\n"
            "from IPython.display import Image, display\n"
            "from src.attention import encode_sequence, self_attention, multi_head_attention\n\n"
            "seq = 'AUGCGUACGUAGCUAG'\nX = encode_sequence(seq)\n"
            "weights, out = self_attention(X)\n"
            "print('Weights shape:', weights.shape, '| Row sums all 1.0:', np.allclose(weights.sum(axis=1), 1.0))\n"
            "display(Image(filename='../outputs/figures/attention_heatmap.png'))"
        ),
    ]
    nbf.write(nb2, nb_dir / "02_attention_math.ipynb")
    print("[OK] Generated 3 EDA PNGs + notebooks/01_data_eda.ipynb & notebooks/02_attention_math.ipynb")


if __name__ == "__main__":
    generate_eda_figures()
    build_notebooks()
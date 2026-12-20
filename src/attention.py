"""Module 2: From-Scratch Transformer Self-Attention Engine on mRNA Sequences (FR-2.1 to FR-2.5)."""

import json
from pathlib import Path
from typing import Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

VOCAB = ("A", "C", "G", "U")
VALID_BASES = set(VOCAB)
EMBED_DIM = 8

# Deterministic toy learnable embedding table: one vector per nucleotide
_rng_embed = np.random.default_rng(42)
EMBEDDING_TABLE = {base: _rng_embed.normal(0.0, 1.0, size=(EMBED_DIM,)) for base in VOCAB}


def validate_sequence(sequence: str, min_len: int = 5, max_len: int = 50) -> str:
    """FR-2.1 & FR-2.2: Validate mRNA sequence characters {A, C, G, U} and length [5, 50]."""
    if not isinstance(sequence, str):
        raise ValueError("mRNA sequence must be a string.")
    seq = sequence.strip().upper()
    if len(seq) < min_len or len(seq) > max_len:
        raise ValueError(
            f"Sequence length must be between {min_len} and {max_len} bases; got {len(seq)}."
        )
    invalid = sorted(set(seq) - VALID_BASES)
    if invalid:
        raise ValueError(
            f"Invalid nucleotide character(s) {invalid} found. Allowed characters: {sorted(VALID_BASES)}."
        )
    return seq


def encode_sequence(sequence: str, enforce_length: bool = False) -> np.ndarray:
    """FR-2.1 & FR-2.2: Convert a valid mRNA string into a (seq_len, embed_dim) matrix."""
    if not isinstance(sequence, str) or len(sequence.strip()) == 0:
        raise ValueError("mRNA sequence must be a non-empty string.")
    seq = sequence.strip().upper()
    invalid = sorted(set(seq) - VALID_BASES)
    if invalid:
        raise ValueError(
            f"Invalid nucleotide character(s) {invalid} found. Allowed characters: {sorted(VALID_BASES)}."
        )
    if enforce_length and not (5 <= len(seq) <= 50):
        raise ValueError(f"Sequence length must be between 5 and 50; got {len(seq)}.")
    return np.stack([EMBEDDING_TABLE[base] for base in seq], axis=0)


def softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    shifted = x - np.max(x, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def self_attention(
    X: np.ndarray, d_k: int = EMBED_DIM, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """FR-2.3 & FR-2.4: Scaled Dot-Product Self-Attention from first principles.

    Attention(Q, K, V) = softmax((Q @ K^T) / sqrt(d_k)) @ V
    """
    rng = np.random.default_rng(seed)
    seq_len, embed_dim = X.shape

    W_q = rng.normal(0.0, 0.5, size=(embed_dim, d_k))
    W_k = rng.normal(0.0, 0.5, size=(embed_dim, d_k))
    W_v = rng.normal(0.0, 0.5, size=(embed_dim, d_k))

    Q = X @ W_q  # (seq_len, d_k)
    K = X @ W_k  # (seq_len, d_k)
    V = X @ W_v  # (seq_len, d_k)

    scores = (Q @ K.T) / np.sqrt(d_k)  # (seq_len, seq_len)
    attention_weights = softmax(scores)
    output = attention_weights @ V  # (seq_len, d_k)

    # FR-2.4 sanity check
    assert attention_weights.shape == (seq_len, seq_len)
    assert np.allclose(attention_weights.sum(axis=1), 1.0, atol=1e-6)
    return attention_weights, output


def multi_head_attention(
    X: np.ndarray, num_heads: int = 2, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Week 2 Bonus: Multi-Head Self-Attention with concatenated head outputs."""
    seq_len, embed_dim = X.shape
    if embed_dim % num_heads != 0:
        raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads}).")
    d_k = embed_dim // num_heads

    head_weights = []
    head_outputs = []
    for h in range(num_heads):
        w_h, out_h = self_attention(X, d_k=d_k, seed=seed + h + 1)
        head_weights.append(w_h)
        head_outputs.append(out_h)

    concat_out = np.concatenate(head_outputs, axis=-1)  # (seq_len, embed_dim)
    rng = np.random.default_rng(seed + 99)
    W_o = rng.normal(0.0, 0.5, size=(embed_dim, embed_dim))
    final_output = concat_out @ W_o
    return np.stack(head_weights, axis=0), final_output


def plot_attention(
    attention_weights: np.ndarray,
    sequence: str,
    save_path: str = "outputs/figures/attention_heatmap.png",
) -> None:
    """FR-2.5: Render labeled self-attention heatmap at >= 150 DPI."""
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    pos_labels = [f"{i+1}:{b}" for i, b in enumerate(sequence)]

    fig, ax = plt.subplots(figsize=(8.5, 6.8))
    im = ax.imshow(attention_weights, cmap="viridis")
    ax.set_xticks(range(len(sequence)))
    ax.set_yticks(range(len(sequence)))
    ax.set_xticklabels(pos_labels, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticklabels(pos_labels, fontsize=8.5)
    ax.set_xlabel("Attending TO Sequence Position (Key)")
    ax.set_ylabel("Attending FROM Sequence Position (Query)")
    ax.set_title("mRNA Sequence Scaled Dot-Product Self-Attention Weights")
    fig.colorbar(im, ax=ax, label="Attention Weight (Row Sum = 1.0)")
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def run_attention_pipeline(
    sequence: str = "AUGCGUACGUAGCUAG",
    outputs_dir: str = "outputs",
) -> dict:
    """Run full Module 2 pipeline and persist artifacts for Module 5 Dashboard."""
    seq = validate_sequence(sequence)
    X = encode_sequence(seq, enforce_length=True)
    weights, output = self_attention(X, d_k=EMBED_DIM, seed=42)
    mh_weights, mh_output = multi_head_attention(X, num_heads=2, seed=42)

    out_dir = Path(outputs_dir)
    fig_path = out_dir / "figures" / "attention_heatmap.png"
    plot_attention(weights, seq, str(fig_path))

    payload = {
        "sequence": seq,
        "seq_len": len(seq),
        "embed_dim": EMBED_DIM,
        "row_sums_all_one": bool(np.allclose(weights.sum(axis=1), 1.0)),
        "attention_weights": np.round(weights, 6).tolist(),
        "multi_head_count": int(mh_weights.shape[0]),
        "multi_head_output_shape": list(mh_output.shape),
    }
    (out_dir / "attention_data.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n" + "=" * 68)
    print("  MODERNA mRNA-VIP — MODULE 2 SELF-ATTENTION ENGINE VERIFIED")
    print("=" * 68)
    print(f"  Sequence ({len(seq)} bases) : {seq}")
    print(f"  Encoded Shape     : {X.shape}")
    print(f"  Weights Shape     : {weights.shape} | Row-Sum == 1.0: {payload['row_sums_all_one']}")
    print(f"  Multi-Head Bonus  : {mh_weights.shape[0]} heads -> Output {mh_output.shape}")
    print(f"  Saved Heatmap     : {fig_path}")
    print("=" * 68 + "\n")
    return payload


if __name__ == "__main__":
    run_attention_pipeline()
"""
Attention Is All You Need, from scratch in NumPy (no PyTorch, no magic).

Implements the core pieces of Vaswani et al. (2017):
  1. Scaled dot-product attention   softmax(QK^T / sqrt(d_k)) V
  2. Multi-head attention
  3. Sinusoidal positional encoding
and runs a tiny demo: how does the word "it" decide what it refers to?

Run:  python attention.py
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)  # numerical stability
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def scaled_dot_product_attention(Q, K, V, mask=None):
    """Q, K: (..., seq, d_k)   V: (..., seq, d_v)  ->  output, weights"""
    d_k = Q.shape[-1]
    scores = Q @ K.swapaxes(-1, -2) / np.sqrt(d_k)  # (..., seq, seq)
    if mask is not None:
        scores = np.where(mask, scores, -1e9)
    weights = softmax(scores, axis=-1)  # each row sums to 1
    return weights @ V, weights


def positional_encoding(seq_len, d_model):
    pos = np.arange(seq_len)[:, None]
    i = np.arange(d_model)[None, :]
    angle = pos / np.power(10000, (2 * (i // 2)) / d_model)
    pe = np.zeros((seq_len, d_model))
    pe[:, 0::2] = np.sin(angle[:, 0::2])
    pe[:, 1::2] = np.cos(angle[:, 1::2])
    return pe


class MultiHeadAttention:
    def __init__(self, d_model, num_heads, seed=0):
        assert d_model % num_heads == 0
        rng = np.random.default_rng(seed)
        self.h, self.d_k = num_heads, d_model // num_heads
        s = 1 / np.sqrt(d_model)
        self.Wq, self.Wk, self.Wv, self.Wo = (
            rng.normal(0, s, (d_model, d_model)) for _ in range(4)
        )

    def _split(self, x):  # (seq, d_model) -> (heads, seq, d_k)
        return x.reshape(x.shape[0], self.h, self.d_k).transpose(1, 0, 2)

    def __call__(self, x, mask=None):
        Q, K, V = (self._split(x @ W) for W in (self.Wq, self.Wk, self.Wv))
        out, w = scaled_dot_product_attention(Q, K, V, mask)
        out = out.transpose(1, 0, 2).reshape(x.shape[0], -1)  # concat heads
        return out @ self.Wo, w


# --------------------------------------------------------------------------
# Demo: "The animal didn't cross the street because it was tired"
# Real models LEARN Wq/Wk. Here we hand-set them so the mechanism is visible:
# a pronoun's Query asks "who is animate?", and nouns' Keys advertise it.
# --------------------------------------------------------------------------
def demo():
    tokens = "The animal didn't cross the street because it was tired".split()
    #            animate inanimate pronoun verb function adj
    feats = {
        "The": [0, 0, 0, 0, 1, 0], "the": [0, 0, 0, 0, 1, 0],
        "animal": [1, 0, 0, 0, 0, 0], "street": [0, 1, 0, 0, 0, 0],
        "didn't": [0, 0, 0, 1, 1, 0], "cross": [0, 0, 0, 1, 0, 0],
        "because": [0, 0, 0, 0, 1, 0], "it": [0, 0, 1, 0, 0, 0],
        "was": [0, 0, 0, 1, 1, 0], "tired": [0, 0, 0, 0, 0, 1],
    }
    X = np.array([feats[t] for t in tokens], dtype=float)

    Wq = np.zeros((6, 6))
    Wq[2, 0] = 4.0          # pronoun query  -> "looking for animate"
    Wq += np.eye(6) * 0.5   # everything else: mild self-similarity
    Wk = np.eye(6)          # keys advertise their own features
    Wv = np.eye(6)

    out, w = scaled_dot_product_attention(X @ Wq, X @ Wk, X @ Wv)

    it = tokens.index("it")
    print("Attention paid by 'it' to every word:")
    for t, p in sorted(zip(tokens, w[it]), key=lambda z: -z[1]):
        print(f"  {t:<8} {p:6.1%}  {'#' * int(p * 60)}")

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(w, cmap="viridis")
    ax.set_xticks(range(len(tokens)), tokens, rotation=45, ha="right")
    ax.set_yticks(range(len(tokens)), tokens)
    ax.set_xlabel("Key (word being looked at)")
    ax.set_ylabel("Query (word doing the looking)")
    ax.set_title("Self-attention weights: who does 'it' look at?")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig("attention_heatmap.png", dpi=160)
    print("\nSaved attention_heatmap.png")

    # Shape sanity check for the full multi-head block
    d_model, seq = 16, len(tokens)
    x = np.random.default_rng(1).normal(size=(seq, d_model)) + positional_encoding(seq, d_model)
    y, weights = MultiHeadAttention(d_model, num_heads=4)(x)
    print(f"Multi-head check: in {x.shape} -> out {y.shape}, weights {weights.shape} (heads, seq, seq)")
    assert np.allclose(weights.sum(-1), 1.0)


if __name__ == "__main__":
    demo()
"""
Semantic search from scratch (NumPy only).

Idea: turn every document into a vector (an "embedding"), turn the query into
a vector too, and rank documents by cosine similarity (closest meaning first).

We compare two ways of searching the same 14 research abstracts:
  1. Keyword search   -> counts shared words (fails when wording differs)
  2. Embedding search -> compares meaning vectors (pretrained word vectors)

Production systems use sentence-level neural embeddings (Sentence-BERT,
OpenAI embeddings), but the search step (cosine similarity) is identical.

Run:  pip install -r requirements.txt
      python -m spacy download en_core_web_md
      python search.py
"""
import re
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DOCS = {
    "Pranayama and stress": "Yogic breathing practices such as pranayama reduce anxiety and lower stress hormones. Regular breathing exercises improve calm and mental health.",
    "Meditation and attention": "Mindfulness meditation improves focus and emotional regulation. Daily meditation practice reduces anxiety and improves mental well-being.",
    "Ayurveda and digestion": "Ayurvedic herbal formulations support digestion and gut health. Traditional herbs and diet guidelines are studied for metabolic balance.",
    "Yoga for back pain": "Yoga postures strengthen muscles and reduce chronic back pain. Regular yoga practice improves flexibility, posture and physical health.",
    "Vedic mathematics": "Vedic mathematics offers mental calculation shortcuts for multiplication and squares. These ancient sutras speed up arithmetic for students.",
    "Sanskrit grammar": "Panini's Sanskrit grammar defines precise rules for word formation. Its formal rule system influenced modern linguistics and computer science.",
    "Temple architecture": "Ancient Indian temple architecture follows geometric principles and Vastu rules. Stone carving and sacred geometry shaped the design of temples.",
    "Water harvesting": "Traditional stepwells and tanks harvested rainwater across ancient India. These water conservation systems are relevant to modern drought management.",
    "Classical astronomy": "Indian astronomers like Aryabhata calculated planetary motion and eclipses. Their mathematical models of the sky were remarkably accurate.",
    "Machine learning for papers": "Neural networks classify research papers and recommend related articles. Machine learning models learn patterns from large text collections.",
    "Peer review bias": "Double-blind peer review reduces bias against authors and institutions. Anonymous evaluation improves fairness in academic publishing.",
    "Ancient surgery": "Sushruta described surgical instruments and procedures in ancient texts. Early Indian medicine documented wound care and surgical technique.",
    "Folk music rhythm": "Classical Indian music uses rhythmic cycles called tala and melodic frameworks called raga. Performers improvise within these structures.",
    "Sustainable farming": "Traditional farming methods use crop rotation and natural fertilizers. Organic agriculture preserves soil health and reduces chemical use.",
}
TITLES = list(DOCS)
TEXTS = list(DOCS.values())
STOP = set("a an the and or of to in on for with are is by as at from these their its it such like this that be can".split())


def tokenize(text):
    return [w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP and len(w) > 2]


# ---- Embeddings: pretrained word vectors (300 numbers per word) ----------
# Each document = the average of its words' vectors. Words with similar
# meaning sit close together in this 300-dimensional space.
import spacy

nlp = spacy.load("en_core_web_md", disable=["parser", "ner"])


def embed(text):
    vecs = [t.vector for t in nlp(text) if t.is_alpha and not t.is_stop and t.has_vector]
    return np.mean(vecs, axis=0)


doc_vecs = np.array([embed(t) for t in TEXTS])
docs_tok = [set(tokenize(t)) for t in TEXTS]


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def keyword_search(query, top=3):
    q = set(tokenize(query))
    scores = [len(q & d) for d in docs_tok]
    order = sorted(range(len(TITLES)), key=lambda i: (-scores[i], i))[:top]
    return [(TITLES[i], scores[i]) for i in order]


def semantic_search(query, top=3):
    q = embed(query)
    scores = [cosine(q, v) for v in doc_vecs]
    order = np.argsort(scores)[::-1][:top]
    return [(TITLES[i], scores[i]) for i in order]


def plot_map():
    X = doc_vecs - doc_vecs.mean(axis=0)
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    P = X @ Vt[:2].T                  # squash 300 dims -> 2 for plotting (PCA)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(P[:, 0], P[:, 1], s=60)
    for (x, y), t in zip(P, TITLES):
        ax.annotate(t, (x, y), fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax.set_title("Research abstracts as points in meaning-space (300 dims -> 2)")
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig("embedding_map.png", dpi=160)


def make_card(queries, path="comparison_card.png"):
    """Shareable 1080x1350 image: keyword vs embedding results."""
    bg, fg, red, green, grey = "#0f172a", "#f8fafc", "#f87171", "#4ade80", "#94a3b8"
    fig = plt.figure(figsize=(10.8, 13.5), dpi=100, facecolor=bg)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0.06, 0.94, "Keyword search vs", fontsize=40, color=fg, weight="bold")
    ax.text(0.06, 0.895, "Embedding search", fontsize=40, color=green, weight="bold")
    ax.text(0.06, 0.855, "Same 14 research abstracts. Same queries.", fontsize=19, color=grey)
    y = 0.79
    for q in queries:
        kw = keyword_search(q, 1)[0]
        em = semantic_search(q, 1)[0]
        ax.text(0.06, y, f'Search: "{q}"', fontsize=21, color=fg, weight="bold")
        kw_txt = kw[0] if kw[1] > 0 else "no result (0 shared words)"
        ax.text(0.08, y - 0.045, f"Keyword   >  {kw_txt}", fontsize=19, color=red)
        ax.text(0.08, y - 0.085, f"Embedding >  {em[0]}", fontsize=19, color=green)
        y -= 0.19
    ax.text(0.06, 0.12, "Embeddings turn words into numbers", fontsize=22, color=fg, weight="bold")
    ax.text(0.06, 0.088, "so similar meanings sit close together.", fontsize=22, color=fg)
    ax.text(0.06, 0.04, "Built in Python  |  Day 3 of 30: AI deep dives", fontsize=16, color=grey)
    fig.savefig(path, facecolor=bg); plt.close(fig)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:                      # python search.py "your own query"
        q = " ".join(sys.argv[1:])
        print("Keyword  :", keyword_search(q))
        print("Embedding:", [(t, round(s, 2)) for t, s in semantic_search(q)])
        sys.exit()
    queries = [
        "reducing nervousness and worry",
        "how did ancient doctors treat wounds",
        "saving rainwater in old India",
        "exercises for a sore spine",
    ]
    for q in queries:
        print(f"\nQUERY: {q}")
        print("  Keyword  :", [f"{t} ({s} shared)" for t, s in keyword_search(q)])
        print("  Embedding:", [f"{t} ({s:.2f})" for t, s in semantic_search(q)])
    plot_map()
    make_card(["exercises for a sore spine", "how did ancient doctors treat wounds", "reducing nervousness and worry"])
    print("\nSaved embedding_map.png and comparison_card.png")
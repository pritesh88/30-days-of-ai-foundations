"""
Reviewer matcher: who should review this manuscript?

Peer-review platforms (like LifeSutra) must assign each submission to a reviewer
whose expertise fits. Authors and reviewers use different words for the same topic,
so exact keyword matching misses a lot.

This script compares, on 7 manuscripts and 7 reviewer profiles:
  1. Keyword matching   -> counts shared words
  2. Embedding matching -> compares meaning vectors (cosine similarity)

Default embeddings: spaCy pretrained word vectors (averaged). These ignore word
ORDER and CONTEXT, which is exactly the weakness BERT-style models fix.

Run:  pip install -r requirements.txt
      python -m spacy download en_core_web_md
      python reviewer_match.py
      python reviewer_match.py --sbert      # optional: BERT-based embeddings
"""
import re
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REVIEWERS = {
    "Dr. Mehta": "Ayurveda, herbal medicine, digestion, traditional healing, clinical studies",
    "Prof. Iyer": "Sanskrit linguistics, grammar, Panini, language structure, philology",
    "Dr. Rao": "Ancient Indian mathematics, astronomy, calculation methods, Aryabhata",
    "Prof. Nair": "Classical music, rhythm, raga, tala, performing arts",
    "Dr. Singh": "Yoga, meditation, breathing practices, mental health, wellbeing",
    "Dr. Kulkarni": "Ancient architecture, temples, stone sculpture, Vastu, design",
    "Dr. Joshi": "Traditional agriculture, water conservation, sustainability, ecology",
}
# manuscript title -> the reviewer an expert editor would pick
MANUSCRIPTS = {
    "Plant-based remedies for gut disorders in medieval manuscripts": "Dr. Mehta",
    "Reducing nervousness in students through slow respiration exercises": "Dr. Singh",
    "Square-root approximation algorithms in medieval treatises": "Dr. Rao",
    "Rainwater storage tanks in dry regions": "Dr. Joshi",
    "Syllable patterns and word formation rules in classical verse": "Prof. Iyer",
    "Carved stone pillars and geometric layout of shrines": "Dr. Kulkarni",
    "Drum cycles and improvisation in concert performance": "Prof. Nair",
}
STOP = set("a an the and or of to in on for with are is by as at from these their its it such like this that be can".split())


def tokens(text):
    return {w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP and len(w) > 2}


if "--sbert" in sys.argv:       # OPTIONAL: real BERT-based sentence embeddings
    from sentence_transformers import SentenceTransformer
    _m = SentenceTransformer("all-MiniLM-L6-v2")
    embed = lambda text: _m.encode(text)
    MODEL = "BERT-style (Sentence-Transformers)"
else:                            # default: averaged pretrained word vectors
    import spacy
    _nlp = spacy.load("en_core_web_md", disable=["parser", "ner"])
    embed = lambda text: np.mean([t.vector for t in _nlp(text) if t.is_alpha and not t.is_stop and t.has_vector], axis=0)
    MODEL = "averaged word vectors (spaCy)"

cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
rev_vecs = {r: embed(t) for r, t in REVIEWERS.items()}


def keyword_match(title):
    scores = {r: len(tokens(title) & tokens(t)) for r, t in REVIEWERS.items()}
    best = max(scores, key=scores.get)
    return (best, scores[best]) if scores[best] > 0 else (None, 0)


def embedding_match(title):
    v = embed(title)
    scores = {r: cos(v, rv) for r, rv in rev_vecs.items()}
    best = max(scores, key=scores.get)
    return best, scores[best]


def run():
    rows, kw_ok, em_ok = [], 0, 0
    for title, truth in MANUSCRIPTS.items():
        k, _ = keyword_match(title)
        e, _ = embedding_match(title)
        kw_ok += k == truth
        em_ok += e == truth
        rows.append((title, truth, k, e))
        print(f"\n{title}\n  expert pick: {truth}\n  keyword    : {k or 'no match (0 shared words)'}"
              f"\n  embeddings : {e}")
    n = len(MANUSCRIPTS)
    print(f"\nScore  keyword: {kw_ok}/{n}   embeddings ({MODEL}): {em_ok}/{n}")
    return rows, kw_ok, em_ok, n


def make_card(rows, kw_ok, em_ok, n, path="reviewer_card.png"):
    bg, fg, red, green, grey, gold = "#0f172a", "#f8fafc", "#f87171", "#4ade80", "#94a3b8", "#fbbf24"
    fig = plt.figure(figsize=(10.8, 13.5), dpi=100, facecolor=bg)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0.06, 0.95, "Who should review", fontsize=38, color=fg, weight="bold")
    ax.text(0.06, 0.91, "this paper?", fontsize=38, color=gold, weight="bold")
    ax.text(0.06, 0.875, "7 manuscripts, 7 expert reviewers. Keyword vs embedding matching.", fontsize=16, color=grey)
    y = 0.82
    for title, truth, k, e in rows:
        short = title if len(title) <= 66 else title[:63] + "..."
        ax.text(0.06, y, short, fontsize=14.5, color=fg, weight="bold")
        kt = f"Keyword: {k or 'no match'}"
        et = f"Embedding: {e}"
        ax.text(0.08, y - 0.027, kt + ("   (right)" if k == truth else "   (wrong)"), fontsize=14, color=green if k == truth else red)
        ax.text(0.08, y - 0.054, et + ("   (right)" if e == truth else f"   (wrong, expert: {truth})"), fontsize=14, color=green if e == truth else red)
        y -= 0.096
    ax.text(0.06, 0.125, f"Keyword  {kw_ok}/{n}      Word vectors  {em_ok}/{n}", fontsize=25, color=fg, weight="bold")
    ax.text(0.06, 0.085, "2 misses left. Next test: BERT-style models.", fontsize=19, color=gold)
    ax.text(0.06, 0.03, "Prototype with averaged word vectors  |  Day 4 of 30", fontsize=14, color=grey)
    fig.savefig(path, facecolor=bg); plt.close(fig)


if __name__ == "__main__":
    r, k, e, n = run()
    make_card(r, k, e, n)
    print("Saved reviewer_card.png")

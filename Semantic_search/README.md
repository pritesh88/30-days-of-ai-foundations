# Semantic Search From Scratch

Keyword search vs embedding search on 14 research abstracts (many on Indian Knowledge Systems).

- Each abstract and each query becomes a vector (an embedding)
- Results are ranked by cosine similarity (closest meaning first)
- Compared side by side with plain keyword matching
- Saves a 2D "meaning map" and a shareable comparison card image
- Try your own query: `python search.py "your query here"`

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_md
python search.py
```

Notes:
- Uses spaCy's pretrained word vectors (averaged per document). Production RAG systems use sentence-level
  neural embeddings (Sentence-BERT, OpenAI embeddings), but the ranking step is the same.
- With only 14 documents, scores are bunched together. This is a demo of the idea, not a benchmark.
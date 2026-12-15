# Reviewer Matcher

Peer-review platforms must assign each submission to a reviewer with the right expertise.
This prototype compares keyword matching with embedding matching on 7 manuscripts and 7 reviewer profiles.

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_md
python reviewer_match.py
```

Output: a per-manuscript comparison, an overall score, and a shareable `reviewer_card.png`.

Result on the included data: keyword 1/7, averaged word vectors 5/7.

Optional (not tested by the author of this repo's first version): BERT-based embeddings
```bash
pip install sentence-transformers
python reviewer_match.py --sbert
```

Notes:
- 7 hand-written examples is a demo, not a benchmark. The "expert pick" labels are my own judgment.
- Averaged word vectors ignore word order and context. That is the gap BERT-style models target.

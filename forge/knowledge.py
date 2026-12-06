import re
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

def _tok(t):
    return re.findall(r"\w+", t.lower())

def _norm(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-9)

class KnowledgeIndex:
    """Hybrid search: vector-style (TF-IDF cosine) + keyword (BM25), with metadata filters."""
    def __init__(self):
        self.docs = []

    def add(self, text, **meta):          # e.g. add(chunk, source="AR6 WG1", chapter=7, year=2021)
        self.docs.append({"text": text, "meta": meta})

    def build(self):
        texts = [d["text"] for d in self.docs]
        self.bm25 = BM25Okapi([_tok(t) for t in texts])
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.mat = self.model.encode(texts, normalize_embeddings=True)

    def search(self, query, k=2, alpha=0.5, **filters):   # filters: source="AR6 WG1" or chapter=[3, 4]
        idx = [i for i, d in enumerate(self.docs) if all(
            (d["meta"].get(f) in v) if isinstance(v, (list, set, tuple)) else d["meta"].get(f) == v
            for f, v in filters.items())]
        if not idx:
            return []
        kw = np.array(self.bm25.get_scores(_tok(query)))[idx]
        vs = self.mat[idx] @ self.model.encode([query], normalize_embeddings=True)[0]
        score = alpha * _norm(vs) + (1 - alpha) * _norm(kw)
        return [{**self.docs[idx[i]], "score": float(score[i])} for i in np.argsort(-score)[:k]]
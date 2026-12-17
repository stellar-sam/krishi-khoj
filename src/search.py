"""Retrieval: cosine similarity over precomputed Param 2 vectors. Only model call = param_client.embed (the query)."""
import os, re, math
from collections import Counter
import numpy as np, pandas as pd
import param_client as pc

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
_D = lambda f: os.path.join(ROOT, "data", f)


class Index:
    def __init__(self, df, emb_file):
        self.df = df.reset_index(drop=True)
        self.E = np.load(_D(emb_file)).astype(np.float32)
        assert len(self.df) == len(self.E)

    def search(self, query, k=5, mask=None, qvec=None):
        q = pc.embed([query], "query")[0] if qvec is None else qvec
        s = self.E @ q
        if mask is not None:
            s = np.where(mask, s, -1)
        top = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in top]


def load_kcc():
    return Index(pd.read_parquet(_D("kcc_subset.parquet")), "kcc_emb.npy")


def load_schemes():
    return Index(pd.read_parquet(_D("schemes_agri.parquet")), "schemes_emb.npy")


# ---- BM25 keyword baseline (classic, non-neural; used only in evaluation) ----
_tok = lambda t: re.findall(r"\w+", str(t).lower())

class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = [_tok(d) for d in docs]
        self.N = len(self.docs); self.avg = sum(map(len, self.docs)) / self.N
        df = Counter(w for d in self.docs for w in set(d))
        self.idf = {w: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for w, n in df.items()}
        self.tf = [Counter(d) for d in self.docs]; self.k1, self.b = k1, b

    def search(self, query, k=5):
        q = _tok(query); s = np.zeros(self.N)
        for i, (tf, d) in enumerate(zip(self.tf, self.docs)):
            L = len(d)
            for w in q:
                if w in tf:
                    f = tf[w]; s[i] += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * L / self.avg))
        top = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in top]

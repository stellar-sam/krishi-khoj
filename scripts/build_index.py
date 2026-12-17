"""Embed both corpora with Param 2 Embedding and save the matrices. Resumable (sqlite cache)."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
import param_client as pc
from corpus import kcc_text, scheme_text

def run(name, texts, workers=6, chunk=256):
    parts = [texts[i:i + chunk] for i in range(0, len(texts), chunk)]
    t0 = time.time(); out = [None] * len(parts)
    with ThreadPoolExecutor(workers) as ex:
        for i, m in enumerate(ex.map(lambda p: pc.embed(p, "doc"), parts)):
            out[i] = m
            print(f"{name} {min((i+1)*chunk, len(texts))}/{len(texts)} {time.time()-t0:.0f}s usage={pc.usage}", flush=True)
    m = np.vstack(out).astype(np.float16)
    np.save(f"data/{name}_emb.npy", m); print("saved", name, m.shape, flush=True)

s = pd.read_parquet("data/schemes_agri.parquet")
run("schemes", [scheme_text(r) for _, r in s.iterrows()])
k = pd.read_parquet("data/kcc_subset.parquet")
run("kcc", [kcc_text(r) for _, r in k.iterrows()])

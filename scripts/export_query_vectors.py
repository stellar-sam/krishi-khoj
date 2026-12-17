"""Embed the demo + evaluation queries once and ship their vectors (data/query_vectors.npz)."""
import os, sys, re, ast
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np, pandas as pd, param_client as pc
src = open("app.py", encoding="utf-8").read()
ex = sum((ast.literal_eval(m) for m in re.findall(r"EX_\w+ = (\[.*?\])", src, re.S)), [])
qs = list(dict.fromkeys(ex + pd.read_csv("evaluation/queries.tsv", sep="\t")["query"].tolist()))
pc.embed(qs, "query")
out = {pc._h(q, "query"): pc.embed([q], "query")[0].astype(np.float32) for q in qs}
np.savez_compressed("data/query_vectors.npz", **out); print(len(out), "query vectors shipped", pc.usage)

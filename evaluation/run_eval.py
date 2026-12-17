"""Evaluate Krishi Khoj retrieval: Param 2 Embedding vs BM25 keyword search.

Relevance is decided by transparent rules in queries.tsv (crop regex on the record's crop,
topic regex on the record's question / scheme name), so anyone can re-check every judgement.
"""
import os, re, sys, json
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np, pandas as pd
import search, param_client as pc
from corpus import kcc_text, scheme_text

OUT = os.path.join(ROOT, "evaluation")
K = 5
Q = pd.read_csv(os.path.join(OUT, "queries.tsv"), sep="\t")
kcc, sch = search.load_kcc(), search.load_schemes()
bm = {"kcc": search.BM25([kcc_text(r) for _, r in kcc.df.iterrows()]),
      "scheme": search.BM25([scheme_text(r) for _, r in sch.df.iterrows()])}
idx = {"kcc": kcc, "scheme": sch}

def relevant(row, kind, i):
    if kind == "kcc":
        r = kcc.df.iloc[i]
        return bool(re.search(row.crop_re, str(r.Crop).lower())) and bool(re.search(row.topic_re, str(r.q).lower()))
    r = sch.df.iloc[i]
    return bool(re.search(row.topic_re, str(r["Scheme Name"]).lower()))

qv = pc.embed(Q["query"].tolist(), "query")  # ONE batched model call for all test queries
rows, per = [], []
for n, row in Q.iterrows():
    kind = row["index"]
    n_rel = sum(relevant(row, kind, i) for i in range(len(idx[kind].df)))
    for system in ("param2", "bm25"):
        res = idx[kind].search(None, k=10, qvec=qv[n]) if system == "param2" else bm[kind].search(row["query"], k=10)
        rel = [relevant(row, kind, i) for i, _ in res]
        if system == "bm25" and res[0][1] == 0: rel = [False] * len(rel)  # no keyword overlap at all = no result
        first = next((j + 1 for j, x in enumerate(rel) if x), None)
        per.append(dict(id=row.id, lang=row.lang, index=kind, system=system, n_relevant_in_corpus=n_rel,
                        hit1=int(rel[0]), hit5=int(any(rel[:K])), p5=sum(rel[:K]) / K, mrr10=1 / first if first else 0.0))
        for j, ((i, s), r) in enumerate(zip(res[:K], rel[:K]), 1):
            d = idx[kind].df.iloc[i]
            rows.append(dict(id=row.id, lang=row.lang, query=row["query"], system=system, rank=j, score=round(s, 4),
                             result=(d.q if kind == "kcc" else d["Scheme Name"]), crop=(d.Crop if kind == "kcc" else ""),
                             relevant=int(r)))
P = pd.DataFrame(per)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "outputs.csv"), index=False, encoding="utf-8-sig")
P.to_csv(os.path.join(OUT, "per_query_metrics.csv"), index=False, encoding="utf-8-sig")

grp = lambda g: g.groupby("system")[["hit1", "hit5", "p5", "mrr10"]].mean().round(3)
P["langgrp"] = P.lang.str.replace("*", " (unchecked)", regex=False)
by_lang = P.groupby(["langgrp", "system"])[["hit1", "hit5", "p5", "mrr10"]].mean().round(3).unstack("system")
summary = {"overall": grp(P).to_dict("index"), "n_queries": int(len(Q)),
           "by_index": {k: grp(g).to_dict("index") for k, g in P.groupby("index")},
           "by_language": {l: grp(g).to_dict("index") for l, g in P.groupby("langgrp")}}

# ---- Automatic test: KCC template answers. A query is a held-out KCC question; a hit = a *different* record with the same answer.
norm = kcc.df.a.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
dup = norm[norm.duplicated(keep=False) & (norm.str.len() > 30)]
rng = np.random.default_rng(0)
sample = rng.choice(dup.index.to_numpy(), size=min(300, len(dup)), replace=False)
aq = pc.embed([kcc.df.q[i] for i in sample], "query")
auto = {"param2": [], "bm25": []}
for j, i in enumerate(sample):
    s = kcc.E @ aq[j]; s[i] = -9
    top = np.argsort(-s)[:K]
    auto["param2"].append(any(norm[t] == norm[i] for t in top))
    b = [t for t, _ in bm["kcc"].search(kcc_text(kcc.df.iloc[i]), k=K + 1) if t != i][:K]
    auto["bm25"].append(any(norm[t] == norm[i] for t in b))
summary["auto_template_test"] = {"n": int(len(sample)), "hit5": {k: round(float(np.mean(v)), 3) for k, v in auto.items()}}
summary["api_usage_during_eval"] = pc.usage
json.dump(summary, open(os.path.join(OUT, "metrics.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)

with open(os.path.join(OUT, "RESULTS.md"), "w", encoding="utf-8") as f:
    f.write(f"# Evaluation results\n\n{len(Q)} hand-written test queries, top-{K} results. `*` = drafted by us, not checked by a native speaker.\n\n")
    f.write("## Overall\n\n" + grp(P).to_markdown() + "\n\n## By index\n\n")
    for k, g in P.groupby("index"): f.write(f"### {k}\n\n" + grp(g).to_markdown() + "\n\n")
    f.write("## By query language (Hit@5 / MRR@10)\n\n" + by_lang[["hit5", "mrr10"]].to_markdown() + "\n\n")
    f.write(f"## Automatic template-answer test (English KCC questions, n={len(sample)})\n\nHit@5: {summary['auto_template_test']['hit5']}\n")
print(json.dumps(summary, ensure_ascii=False, indent=1))

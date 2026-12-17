"""The ONLY place this project calls an AI model: Param 2 Embedding via BharatGen's API.

Every model call in the product goes through `embed()`. Results are cached on disk
(sha1 of kind + dims + text), so repeated texts never hit the API twice.
"""
import hashlib, json, os, sqlite3, threading, time
import numpy as np, requests

API_URL = os.environ.get("PARAM_API_URL", "https://api-3cf4b59f.bharatgen.com/v1/embeddings")
MODEL = "param2-embedding"
DIMS = 1024
QUERY_INSTRUCTION = "Retrieve text based on user query."
_HERE = os.path.dirname(os.path.abspath(__file__))
_CACHE = os.path.join(_HERE, "..", "cache", "embeddings.sqlite")
_lock = threading.Lock()


def _key():
    k = os.environ.get("PARAM_API_KEY") or os.environ.get("BHARATGEN_API_KEY")
    if not k:
        env = os.path.join(_HERE, "..", ".env")
        if os.path.exists(env):
            for line in open(env, encoding="utf-8"):
                if "=" in line and line.split("=")[0].strip() in ("PARAM_API_KEY", "BHARATGEN_API_KEY"):
                    k = line.split("=", 1)[1].strip()
    return k


def _db():
    os.makedirs(os.path.dirname(_CACHE), exist_ok=True)
    c = sqlite3.connect(_CACHE, check_same_thread=False)
    c.execute("CREATE TABLE IF NOT EXISTS emb (h TEXT PRIMARY KEY, v BLOB)")
    return c

_conn = _db()
# Shipped, read-only vectors for demo/eval queries, so the demo still answers them if the API is offline.
_SHIP = os.path.join(_HERE, "..", "data", "query_vectors.npz")
_shipped = dict(np.load(_SHIP)) if os.path.exists(_SHIP) else {}
usage = {"calls": 0, "tokens": 0, "cost": 0.0}


def _h(text, kind):
    return hashlib.sha1(f"{kind}|{DIMS}|{text}".encode("utf-8")).hexdigest()


def _call(texts, kind):
    """One HTTP call to Param 2 Embedding. kind='query' adds the retrieval instruction."""
    body = {"model": MODEL, "input": texts, "dimensions": DIMS}
    if kind == "query":
        body["instruction"] = QUERY_INSTRUCTION
    for attempt in range(6):
        try:
            r = requests.post(API_URL, json=body, timeout=120,
                              headers={"Authorization": f"Bearer {_key()}"})
            if r.status_code == 200:
                d = r.json()
                u = d.get("usage") or {}
                with _lock:
                    usage["calls"] += 1
                    usage["tokens"] += u.get("total_tokens") or 0
                    usage["cost"] += u.get("cost") or 0
                return [x["embedding"] for x in sorted(d["data"], key=lambda x: x["index"])]
            if r.status_code in (400, 401, 403):
                raise RuntimeError(f"API {r.status_code}: {r.text[:300]}")
        except requests.RequestException:
            pass
        time.sleep(2 ** attempt)
    raise RuntimeError("Param 2 Embedding API unavailable after retries")


def embed(texts, kind="doc", batch=32):
    """Return an (n, DIMS) L2-normalised float32 array. Cache first, then API."""
    texts = [t if t.strip() else "." for t in texts]
    hs = [_h(t, kind) for t in texts]
    found = {}
    for i in range(0, len(hs), 500):
        chunk = hs[i:i + 500]
        q = f"SELECT h, v FROM emb WHERE h IN ({','.join('?' * len(chunk))})"
        found.update({h: np.frombuffer(v, dtype=np.float32) for h, v in _conn.execute(q, chunk)})
    for h in hs:
        if h not in found and h in _shipped:
            found[h] = _shipped[h]
    missing = sorted({(h, t) for h, t in zip(hs, texts) if h not in found})
    for i in range(0, len(missing), batch):
        part = missing[i:i + batch]
        vecs = _call([t for _, t in part], kind)
        with _lock:
            for (h, _), v in zip(part, vecs):
                a = np.asarray(v, dtype=np.float32)
                found[h] = a
                _conn.execute("INSERT OR REPLACE INTO emb VALUES (?, ?)", (h, a.tobytes()))
            _conn.commit()
    m = np.stack([found[h] for h in hs])
    return m / np.linalg.norm(m, axis=1, keepdims=True)

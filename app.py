import json, re, time, threading, uuid
from pathlib import Path
import numpy as np, faiss, requests
from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context
from sentence_transformers import SentenceTransformer
from transformers import pipeline

app = Flask(__name__, static_folder="static")
HIST = Path("history.json"); LOCK = threading.Lock()
WIKI = "https://en.wikipedia.org/w/api.php"
HDR = {"User-Agent": "TruthLensAI/1.0 (MSc research prototype)"}
K, T = 3, 0.5  # top-k evidence, NLI confidence threshold

print("Loading models (first run downloads them)...")
embedder = SentenceTransformer("all-MiniLM-L6-v2")
nli = pipeline("text-classification", model="roberta-large-mnli", top_k=None, truncation=True)
PAGES = {}  # title -> (url, passages) cache

# ---------- 1. claim extraction ----------
GREET = re.compile(r"^(hi|hello|hey|thanks|thank you|sure|certainly|of course|i hope|let me know|sorry|as an ai|great question)\b", re.I)
OPIN = re.compile(r"\b(i think|i believe|in my opinion|i feel|i'd recommend|you should|we should|beautiful|amazing|best|worst|wonderful)\b|\?\s*$", re.I)
SUBJ = re.compile(r"^((?:The |A |An )?[A-Z][\w.'’-]*(?:\s+(?:of|the|and|de|von|van|[A-Z][\w.'’-]*))*)")
PRON = re.compile(r"^(He|She|It|They|This|His|Her|Its|Their)\b")
VERBISH = re.compile(r"^(is|was|are|were|has|have|had|became|became|\w+ed|\w+s)\b")

def extract_claims(text):
    text = re.sub(r"\s+", " ", text.strip())
    sents = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'])", text)
    claims, last = [], None
    for s in sents:
        s = s.strip()
        if len(s.split()) < 3 or GREET.match(s) or OPIN.search(s):
            continue
        parts = re.split(r"\s*;\s*|,\s+(?:and|but)\s+(?=\w)|\s+and\s+(?=(?:was|were|is|are|has|had|became|founded|developed|wrote|won|invented)\b)", s.rstrip(".!"))
        subj = None
        for j, p in enumerate(parts):
            p = p.strip(" ,")
            if len(p.split()) < 2: continue
            norm = p
            m = SUBJ.match(p)
            if j == 0 and m and not PRON.match(p): subj = m.group(1)
            if PRON.match(p) and (subj or last):
                norm = (subj or last) + " " + p.split(" ", 1)[1]
            elif j > 0 and VERBISH.match(p) and not SUBJ.match(p) and (subj or last):
                norm = (subj or last) + " " + p
            norm = norm[0].upper() + norm[1:] + "."
            claims.append({"original": s, "claim": norm, "normalized": norm.rstrip(".") != p.rstrip(".")})
        if subj: last = subj
    return claims

# ---------- 2. evidence retrieval ----------
def wiki_pages(query, n=3):
    r = requests.get(WIKI, headers=HDR, timeout=15, params={"action": "query", "list": "search", "srsearch": query, "srlimit": n, "format": "json"})
    out = []
    for h in r.json().get("query", {}).get("search", []):
        t = h["title"]
        if t not in PAGES:
            d = requests.get(WIKI, headers=HDR, timeout=15, params={"action": "query", "prop": "extracts|info", "explaintext": 1, "inprop": "url", "titles": t, "format": "json", "redirects": 1}).json()
            pg = next(iter(d["query"]["pages"].values()))
            paras = [p.strip()[:700] for p in re.split(r"\n+", pg.get("extract", "")) if len(p.strip()) > 40 and not p.startswith("==")]
            PAGES[t] = (pg.get("fullurl"), paras)
        url, paras = PAGES[t]
        if url: out += [(t, url, p) for p in paras[:60]]
    return out

def retrieve(claim, k=K):
    cand = wiki_pages(claim)
    if not cand: return []
    vecs = embedder.encode([c[2] for c in cand], normalize_embeddings=True).astype("float32")
    idx = faiss.IndexFlatIP(vecs.shape[1]); idx.add(vecs)  # inner product == cosine (unit vectors)
    q = embedder.encode([claim], normalize_embeddings=True).astype("float32")
    sc, ids = idx.search(q, min(k, len(cand)))
    return [{"title": cand[i][0], "url": cand[i][1], "passage": cand[i][2], "score": round(float(s), 4)} for s, i in zip(sc[0], ids[0]) if i != -1]


def verify(claim, evidence):
    best_e = best_c = 0.0; ev_e = ev_c = None
    for e in evidence:
        s = {d["label"].upper(): d["score"] for d in nli([{"text": e["passage"], "text_pair": claim}])[0]}
        e["entail"], e["contradict"] = round(s.get("ENTAILMENT", 0), 4), round(s.get("CONTRADICTION", 0), 4)
        if e["entail"] > best_e: best_e, ev_e = e["entail"], e
        if e["contradict"] > best_c: best_c, ev_c = e["contradict"], e
    if best_e >= T and best_e >= best_c: return "Supported", ev_e
    if best_c >= T: return "Contradicted", ev_c
    return "Not Enough Information", None


def ev(kind, **kw): return json.dumps({"event": kind, **kw}) + "\n"

def pipeline_run(text):
    yield ev("stage", stage="extract")
    claims = extract_claims(text)
    if not claims:
        yield ev("error", message="No verifiable factual claims found (greetings, questions and opinions are skipped)."); return
    yield ev("claims", claims=claims)
    for i, c in enumerate(claims):
     yield ev("stage", stage="retrieve", i=i, n=len(claims))
     try:
        evid = retrieve(c["claim"])

        for e in evid:
            print("\nCLAIM:", c["claim"])
            print("SOURCE:", e["title"])
            print("SIMILARITY:", e["score"])
            print("EVIDENCE:", e["passage"][:500])
     except Exception as ex:
        yield ev("error", message=f"Wikipedia request failed: {ex}"); return
        yield ev("stage", stage="verify", i=i, n=len(claims))
        label, best = verify(c["claim"], evid)
        res.append({**c, "label": label, "evidence": evid, "best": best})
    yield ev("stage", stage="aggregate")
    counts = {l: sum(r["label"] == l for r in res) for l in ("Supported", "Contradicted", "Not Enough Information")}
    verdict = "Potential Hallucination" if counts["Contradicted"] else "Factually Supported"
    rec = {"id": uuid.uuid4().hex[:8], "time": time.strftime("%Y-%m-%d %H:%M"), "text": text[:300], "verdict": verdict, "counts": counts,
           "claims": [{"claim": r["claim"], "label": r["label"]} for r in res]}
    with LOCK:
        h = json.loads(HIST.read_text()) if HIST.exists() else []
        HIST.write_text(json.dumps((h + [rec])[-200:]))
    yield ev("done", result={"verdict": verdict, "counts": counts, "claims": res, "record": rec})

@app.post("/api/analyze")
def analyze():
    text = (request.get_json(silent=True) or {}).get("text", "").strip()
    if len(text) < 15 or len(text) > 4000:
        return jsonify(error="Enter between 15 and 4000 characters."), 400
    return Response(stream_with_context(pipeline_run(text)), mimetype="application/x-ndjson")

@app.get("/api/history")
def history():
    h = json.loads(HIST.read_text()) if HIST.exists() else []
    tot = {"Supported": 0, "Contradicted": 0, "Not Enough Information": 0}
    for r in h:
        for k in tot: tot[k] += r["counts"].get(k, 0)
    return jsonify(analyses=len(h), claims=sum(tot.values()), totals=tot, flagged=sum(r["verdict"] != "Factually Supported" for r in h), history=h[::-1][:50])

@app.get("/")
def index(): return send_from_directory("static", "index.html")

if __name__ == "__main__":
    app.run(port=5000, threaded=True)

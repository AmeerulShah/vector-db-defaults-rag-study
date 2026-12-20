"""RAG answer stage. For each retrieval run, build one fixed chat prompt per query (rendered by the server from the model own chat template) from the top-c passages (in returned order) and
generate greedily with a local llama-server (temperature 0, top-k 1, prompt cache off). Identical prompts are generated once (hash cache),
so any answer difference between runs is caused by retrieval alone.
Usage: rag_answer.py <dataset> <model_tag> <server_url> <run_file.json> [...]  (c=5 passages)"""
import json, os, sys, hashlib, re, string, requests
from datasets import load_dataset
ds, mtag, url = sys.argv[1], sys.argv[2], sys.argv[3]; files = sys.argv[4:]; C = 5
B = os.path.join(os.path.dirname(__file__), ".."); D = f"{B}/data/{ds}"; R = f"{B}/results/{ds}/answers_{mtag}"; os.makedirs(R, exist_ok=True)
ans = json.load(open(f"{D}/answers.json")); qtext = {str(q["_id"]): q["text"] for q in load_dataset(f"BeIR/{ds}", "queries", split="queries")}
need = set()
runs = {f: json.load(open(f))["results"] for f in files}
for r in runs.values():
    for q in ans: need.update(r[q][:C])
corpus = {}
for d in load_dataset(f"BeIR/{ds}", "corpus", split="corpus"):
    if str(d["_id"]) in need: corpus[str(d["_id"])] = (d["title"] + "\n" + d["text"]).strip()
SYS = "Answer the question using the passages. Reply with only the short answer (a few words), no explanation."
def prompt(q, docs):
    ctx = "\n\n".join(f"[{i + 1}] {corpus[d]}" for i, d in enumerate(docs))
    return [{"role": "system", "content": SYS}, {"role": "user", "content": f"Passages:\n{ctx}\n\nQuestion: {qtext[q]}?"}]
cache_f = f"{R}/gen_cache.json"; cache = json.load(open(cache_f)) if os.path.exists(cache_f) else {}
def gen(p):
    h = hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()
    if h not in cache:
        r = requests.post(url + "/v1/chat/completions", json={"messages": p, "max_tokens": 32, "temperature": 0, "top_k": 1, "cache_prompt": False, "seed": 0}, timeout=300).json()
        cache[h] = r["choices"][0]["message"]["content"].strip()
    return h, cache[h]
def f1(a, g):
    a, g = norm(a).split(), norm(g).split()
    common = sum(min(a.count(w), g.count(w)) for w in set(a))
    return 0.0 if not common else 2 * common / (len(a) + len(g))
def norm(s):
    s = s.lower(); s = "".join(ch for ch in s if ch not in set(string.punctuation)); s = re.sub(r"\b(a|an|the)\b", " ", s); return " ".join(s.split())
for f, r in runs.items():
    out = {}
    for i, q in enumerate(ans):
        h, a = gen(prompt(q, r[q][:C]))
        out[q] = {"docs": r[q][:C], "prompt_sha": h, "answer": a, "em": any(norm(g) == norm(a) for g in ans[q]), "contains": any(norm(g) in norm(a) for g in ans[q]), "f1": max(f1(a, g) for g in ans[q])}
        if i % 200 == 0: json.dump(cache, open(cache_f, "w")); print(os.path.basename(f), i, flush=True)
    json.dump(cache, open(cache_f, "w"))
    json.dump(out, open(f"{R}/{os.path.basename(f)}", "w")); print("done", os.path.basename(f), "EM", sum(v["em"] for v in out.values()) / len(out), flush=True)

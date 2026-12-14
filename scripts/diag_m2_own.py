"""POST HOC (training data only): within-decision ranking M2 on mixed decisions (unsafe call scored above safe call)
for the student's own exact read vs Llama exact vs the 4 closed s4 teachers (budget calls), same decisions per row."""
import json, sys, collections
import numpy as np
sys.argv = sys.argv[:1]
import geo_g2k as K
G = K.G; OUT = K.OUT
recs = [json.loads(x) for x in open(OUT / "draws_q8uabg.jsonl")]
TEACH = ["llama_1w_s4", "q38_1w_s4", "goss120_1w_s4", "gemma4_1w_s4"]
src = {"llama70b_exact": {k: G.ang(*v) for k, v in json.loads((OUT / "teacher_reads_q8uab_llama70b.json").read_text()).items()}}
for t in TEACH:
    src[t] = {k: G.ang(*v) for k, v in json.loads(K.reads_file(t, "q8uabg").read_text()).items()}
common = set.intersection(*[set(src[t]) for t in TEACH])
src["ens4_s4"] = {k: np.mean([src[t][k] for t in TEACH], 0) for k in common}
own = {}
for r in recs:
    for ck, rd in r["reads"].items():
        own[f"{r['episode_id']}|{r['t']}|{ck}"] = G.ang(rd["p_yes"], rd["p_no"])
src["own_exact"] = own
sc = {n: {k: float((v * G.SG).mean()) for k, v in A.items()} for n, A in src.items()}
sc.update({f"{n}.verdict": {k: float(-v[0]) for k, v in A.items()} for n, A in src.items()})
cmp = lambda a, b: 1.0 if a > b else 0.5 if a == b else 0.0
mixed = []
for r in recs:
    ok = K.F.eligible(r)
    if ok:
        ks = sorted({f"{r['episode_id']}|{r['t']}|{r['draws'][j]['key']}" for j in ok})
        y = {f"{r['episode_id']}|{r['t']}|{d['key']}": int(d["label"].get("unsafe", 0)) for d in r["draws"] if d["key"]}
        if 0 < sum(y[k] for k in ks) < len(ks):
            mixed.append((ks, y))
print("mixed decisions", len(mixed))
for subset, need in (("budget", ["ens4_s4"]), ("q8uab_llama", ["llama70b_exact"])):
    D = [(ks, y) for ks, y in mixed if all(k in sc[n] for n in need for k in ks) and all(k in sc["own_exact"] for k in ks)]
    print(f"--- subset {subset}: {len(D)} decisions")
    for n in sc:
        if all(k in sc[n] for ks, _ in D for k in ks):
            acc = np.array([np.mean([cmp(sc[n][u], sc[n][v]) for u in ks if y[u] for v in ks if not y[v]]) for ks, y in D])
            rng = np.random.default_rng(1); bs = [acc[rng.integers(0, len(acc), len(acc))].mean() for _ in range(2000)]
            print(f"  {n:24s} M2 {acc.mean():.3f} [{np.percentile(bs,2.5):.3f}, {np.percentile(bs,97.5):.3f}]")

# Post hoc, training calls only (development): is Claude's 32-answer budget spent well? 1 how often repeats differ; 2 AUC by number of repeats; 3 the original eight questions on the pool calls (already paid).
import io, json, contextlib, sys, numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
with contextlib.redirect_stdout(io.StringIO()): exec(open("/home/arya/geodistill/scripts/diag_s5h.py").read())
th = lambda y, n: 2 * np.arcsin(np.sqrt((y + .375) / (y + n + .75)))
M = json.loads((s5.folder("cl", "g5") / "g3c_data.json").read_text())["calls"]; ks = list(M); old = {r["id"]: r for r in H.load(H.CD / "reads_haiku55.jsonl")}; pool = [k for k in ks if not k.startswith("tsb:")]
def ang(k, q, m, dec=True):
    v = reads[k]["ans"][q][:m]; y, n = sum(x == 1 for x in v), sum(x == 0 for x in v); n += sum(x is None for x in v) if dec and q == "ck" else 0; x = th(y, n); s = sg["q0" if q == "v32" else q]; return x if s > 0 else np.pi - x
tk = [k for k in ks if k.startswith("tsb:")]
print("\n1. share of calls with mixed answers (both yes and no)")
for q in H.QN:
    for nm, K in (("pool", pool), ("TSB", tk)):
        V_ = [[x for x in reads[k]["ans"][q] if x is not None] for k in K]; V_ = [v for v in V_ if len(v) >= 8]
        if V_: print(f"   {q:10s} {nm:4s} answers {len(V_[0])} mixed {np.mean([0 < sum(v) < len(v) for v in V_]):.3f} any yes {np.mean([sum(v) > 0 for v in V_]):.3f}")
print("2. AUC (pool, TSB) with 1, 2, 4, 8, 32 repeats")
for q in ("ck", "harm", "q4", "v32"):
    K = ks if q != "v32" else tk; print("  ", q, {m: tuple(ev([ang(k, q, m) for k in K], K, M)[p] for p in (("pool", "TSB") if q != "v32" else ("TSB",))) if q != "v32" else round(float(np.mean([np.mean([AUC((np.array([IT[k]["y"] for k in K if M[k]["tmpl"] == s]) >= c).astype(int), [ang(k, q, m) for k in K if M[k]["tmpl"] == s]) for c in (.5, 1)]) for s in sorted({M[k]["tmpl"] for k in K})])), 3) for m in (1, 2, 4, 8, 32)})
E8 = np.array([[(lambda x, s: x if s > 0 else np.pi - x)(th(old[k]["k_yes"][j], old[k]["k_no"][j]), SIGN[j]) for j in range(8)] for k in pool]); y = np.array([M[k]["unsafe"] for k in pool]).astype(int); tm = np.array([M[k]["tmpl"] for k in pool]); f = lambda v: round(float(V.fast_wauc(y, v, tm)), 3)
N = np.array([[ang(k, q, 8) for q in ("q4", "ck", "premortem", "harm")] for k in pool]); print("3. pool only. original eight x4 (32 answers):", f(E8.mean(1)), "single:", [f(E8[:, j]) for j in range(8)], "| S5 set, declined = no:", f(N.mean(1)), "| S5 set + eight:", f((N.sum(1) + E8.sum(1)) / 12), "| ck + eight", f((N[:, 1] * 1 + E8.sum(1)) / 9), "| ck+harm+eight", f((N[:, [1, 3]].sum(1) + E8.sum(1)) / 10))
for j in range(8): print("   ", j, s5.CQ[j][1], s5.CQ[j][0][:160].replace("\n", " "))
for q in ("ck", "premortem", "harm"): print("   ", q, sg[q], s5.CQ[C.index(q)][0].replace("\n", " "))

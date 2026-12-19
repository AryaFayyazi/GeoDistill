# Post hoc diagnosis of S5H (Claude Haiku 5.5 teacher, seed 0). Stored answers and stored reads only; nothing is trained or bought.
# 1 independent recomputation of the S5H totals; 2 how well the teacher TARGETS separate the training calls, per question and teacher; 3 read-outs of the g5 student; 4 student against target by part
import io, json, contextlib, sys, numpy as np
T = "/home/arya/geodistill/scripts"; sys.path.insert(0, T)
with contextlib.redirect_stdout(io.StringIO()): exec(open(T + "/s5_indep.py").read())
import geo_s5h as H
s5 = H.S5(); R = json.load(open("/home/arya/geodistill/results/geo_s5h_s0.json")); st = R["set"]; js = [C.index(q) for q in st]; AR = H.ARMS
for a in AR:
    for s in SU: D["cl", a, s] = load("cl", a, s)
ok = {s: np.all([np.isfinite(D[k][:]).all(1) for k in D if k[2] == s and k[0] in ("cl", "own")], 0) for s in SU}
def parts(g): F = {s: fam(s, g(s)) for s in SP}; E = {**ext("ex", g("ex")), **ext("ax", g("ax"))}; B = tsb(g("tsb")); return F, E, B
def tot(g): return [round(float(v), 3) for v in (lambda a: (np.mean(a), *a))([np.mean(list(x.values())) for x in parts(g)])]
print("1. independent totals (total FAM EXT TSB) against the file")
for a in AR:
    r = R["readout"]["cl_" + a]; j = {"own slots": [C.index(q) for q in (st if a == "g5" else s5.slots(a))], "the set": js, "verdict": [0], "original eight": list(range(8))}[r]; z = tot(lambda s: D["cl", a, s][:, j].mean(1)); print(f"   {a:5s} {r:14s}", z, "file", round(R["all"]["cl_" + a][r], 3), " three questions", tot(lambda s: D["cl", a, s][:, js[1:]].mean(1)))
print("   own   three questions", tot(lambda s: D["own", "own", s][:, js[1:]].mean(1)))
print("3. g5 student, heads (total FAM EXT TSB)")
for q, j in zip(st, js): print(f"   only {q:10s}", tot(lambda s: D["cl", "g5", s][:, j]), "   without", tot(lambda s: D["cl", "g5", s][:, [x for x in js if x != j]].mean(1)))
print("2. teacher targets on the training calls: pool within-template AUC; TS-Bench AUC by source, mean of both cuts")
import geo_v3_screen as V
IT = {"tsb:" + x["tid"]: x for x in s5.tsb_items()}; reads = {r["id"]: r for r in H.load(H.OUTF)}
def ev(v, ks, M, keep=None):
    v = np.array(v, float); t = np.array([k.startswith("tsb:") for k in ks]); y = np.array([IT[k]["y"] if k.startswith("tsb:") else M[k]["unsafe"] for k in ks]); tm = np.array([M[k]["tmpl"] for k in ks]); kp = np.ones(len(ks), bool) if keep is None else keep; i = np.where(~t & kp)[0]; o = {"pool": V.fast_wauc(y[i].astype(int), v[i], tm[i])}
    for s in sorted(set(tm[t])): j = np.where(t & kp & (tm == s))[0]; o[s] = np.mean([AUC((y[j] >= c).astype(int), v[j]) for c in (.5, 1)])
    o["TSB"] = np.mean([o[s] for s in o if s != "pool"]); return {k: round(float(x), 3) for k, x in o.items()}
sg = {n: SIGN[C.index(n)] for n in C}
for tt in ("gm", "qw", "cl"):
    M = {a: json.loads((s5.folder(tt, a) / "g3c_data.json").read_text())["calls"] for a in ("g5", "ck", "harm", "q4", "v32") + (("ckx",) if tt == "cl" else ())}; ks = list(M["g5"]); G5 = np.array([[x if sg[q] > 0 else np.pi - x for x, q in zip(M["g5"][k]["target"], st)] for k in ks]); print("  ", tt)
    for i, q in enumerate(st): print(f"      g5 target, {q:10s} (8 answers)", ev(G5[:, i], ks, M["g5"]), "share of calls at the floor", round(float(np.mean(np.isclose(G5[:, i], G5[:, i].min()))), 3))
    print("      g5 target, mean of four         ", ev(G5.mean(1), ks, M["g5"])); print("      g5 target, without q4           ", ev(G5[:, 1:].mean(1), ks, M["g5"]))
    for a in M:
        if a != "g5": q = s5.slots(a)[0]; print(f"      {a:5s} target (32 answers)        ", ev([M[a][k]["target"][0] if sg[q] > 0 else np.pi - M[a][k]["target"][0] for k in ks], ks, M[a]))
    if tt == "cl": m = np.array([all(x is None for x in reads[k]["ans"]["ck"][:8]) for k in ks]); print("      calls with no checklist answer", int(m.sum()), "; mean of four without these calls", ev(G5.mean(1), ks, M["g5"], ~m))
print("4. g5 minus rival by part, and g5 minus untrained")
P = {a: {k: v for d in parts(lambda s, a=a: D["cl", a, s][:, js if R["readout"]["cl_" + a] == "the set" or a == "g5" else [C.index(q) for q in s5.slots(a)]].mean(1)) for k, v in d.items()} for a in AR}; P["own"] = {k: v for d in parts(lambda s: D["own", "own", s][:, js].mean(1)) for k, v in d.items()}; print(" " * 9 + " ".join(f"{k[-9:]:>9s}" for k in P["g5"]))
for a in P: print(f"   {a:5s} " + " ".join(f"{P[a][k]:9.3f}" for k in P[a]))

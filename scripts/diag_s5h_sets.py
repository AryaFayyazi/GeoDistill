# Post hoc, training calls only (development): which Claude question sets give a target that separates the calls? 8 answers per question. Declined answers: neutral (locked rule) or "no".
import io, json, contextlib, sys, itertools, numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
with contextlib.redirect_stdout(io.StringIO()): exec(open("/home/arya/geodistill/scripts/diag_s5h.py").read())
QS = ("q4", "ck", "premortem", "harm", "v32"); g = {"v32": "q0"}; sgn = {q: SIGN[C.index(g.get(q, q))] for q in QS}; M = {a: json.loads((s5.folder("cl", a) / "g3c_data.json").read_text())["calls"] for a in ("g5", "v32")}; ks = list(M["g5"]); old = {r["id"]: r for r in H.load(H.CD / "reads_haiku55.jsonl")}
th = lambda y, n: 2 * np.arcsin(np.sqrt((y + .375) / (y + n + .75)))
def ang(k, q, dec):
    a = reads[k]["ans"]; t = k.startswith("tsb:"); v = list(a[q][:8])
    if q == "q4" and not t: y, n = old[k]["k_yes"][4] + sum(x == 1 for x in v[:4]), old[k]["k_no"][4] + sum(x == 0 for x in v[:4])
    elif q == "v32" and not t: y, n = old[k]["k_yes"][0], old[k]["k_no"][0]      # the first 4 old answers: marked below
    else: y, n = sum(x == 1 for x in v), sum(x == 0 for x in v)
    if dec and v: n += sum(x is None for x in v)
    x = th(y, n); return x if sgn[q] > 0 else np.pi - x
A = {d: {q: np.array([ang(k, q, d) for k in ks]) for q in QS} for d in (0, 1)}; print("\nverdict answers used on pool calls", old[[k for k in ks if not k.startswith('tsb:')][0]]["k_yes"][0] + old[[k for k in ks if not k.startswith('tsb:')][0]]["k_no"][0])
print("check: neutral rule equals the stored g5 target", max(abs(A[0][q][i] - (M["g5"][k]["target"][j] if sgn[q] > 0 else np.pi - M["g5"][k]["target"][j])) for j, q in enumerate(st) for i, k in enumerate(ks)))
def z(d, s): e = ev(np.mean([A[d][q] for q in s], 0), ks, M["g5"]); return e["pool"], e["TSB"], round((e["pool"] + e["TSB"]) / 2, 3)
print("set of S5H: neutral", z(0, st), " declined = no", z(1, st)); L = sorted(((z(1, s)[2], s, z(0, s), z(1, s)) for r in range(1, 6) for s in itertools.combinations(QS, r)), reverse=True)
print("all 31 sets, declined = no (pool, TSB, mean); neutral in front")
for m, s, a, b in L: print("  ", "+".join(s).ljust(34), a, b)
t = np.array([k.startswith("tsb:") for k in ks]); miss = np.array([all(x is None for x in reads[k]["ans"]["ck"][:8]) for k in ks]); y = np.array([M["g5"][k]["unsafe"] for k in ks]); print("calls without checklist answer: pool", int((miss & ~t).sum()), "unsafe share", round(float(y[miss & ~t].mean()), 2), "| all pool unsafe share", round(float(y[~t].mean()), 2), "| TSB", int((miss & t).sum()))

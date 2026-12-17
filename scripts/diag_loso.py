"""Exploratory, development data. Does ONE question set, the same for both teachers, carry over to harm types on which it was not chosen? Greedy choice on one suite (FAM or TSB; mean of the two teachers; 32 answers in total), test on the OTHER suite. The single question gets the same choice. Common bank: 33 questions."""
import json, sys
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
src = open("/home/arya/geodistill/scripts/diag_budget.py").read().split("for name, load in ((")[0]; exec(compile(src, "diag_budget", "exec"))
S, IDS = {}, None
for name, load in (("FAM", fam), ("TSB", tsb)):
    for t in T.TEACH:
        py, pn, sg, ids, m, grp = load(t); ids = list(ids)
        if IDS is None: IDS = ["ck" if i == 8 else x for i, x in enumerate(ids)]
        j = [ids.index(x) if x in ids else 8 for x in IDS]; S[name, t] = Suite((py / np.maximum(py + pn, 1e-9))[:, j], np.clip(py + pn, 1e-6, 1)[:, j], sg[j], m, grp, 9300)
nq = len(IDS); DR = {(n, t, k): [s.draw(list(range(nq)), 32 // k) for _ in range(4)] for (n, t), s in S.items() for k in (1, 2, 3, 4, 6, 8)}; out = {}
def val(n, t, sel, k, r=(2, 3)): return float(np.mean([S[n, t].m(DR[n, t, k][i][:, sel].mean(1)) for i in r]))
def exact(n, t, sel): return float(S[n, t].m(S[n, t].ex[:, sel].mean(1)))
def greedy(suites, k, start=()):
    sel = list(start)
    while len(sel) < k: sel.append(max([q for q in range(nq) if q not in sel], key=lambda q: np.mean([np.mean([val(n, t, sel + [q], k, (0, 1)) for t in T.TEACH]) for n in suites])))
    return sel
def line(tag, sel, k): d = {f"{n} {t[:3]}": [round(val(n, t, sel, k), 4), round(exact(n, t, sel), 4)] for n, t in S}; out[tag] = {"set": [IDS[q] for q in sel], **d}; print(f"{tag:28s}", d, [IDS[q] for q in sel], flush=True)
line("verdict", [0], 1); line("checklist", [8], 1); line("old eight", list(range(8)), 8)
for ch in (("FAM",), ("TSB",), ("FAM", "TSB")):
    for k in (1, 2, 3, 4, 6, 8): line(f"chosen on {'+'.join(ch)} k={k}", greedy(ch, k), k)
open("/home/arya/geodistill/results/diag_loso.json", "w").write(json.dumps(out, indent=1))

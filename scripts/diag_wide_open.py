# Post hoc, training calls only (development). Wide sets for the OPEN teachers at 32 answers per call, with the S5 answer rule; mean over 5 independent draws.
import io, json, contextlib, sys, numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
with contextlib.redirect_stdout(io.StringIO()): exec(open("/home/arya/geodistill/scripts/diag_s5h.py").read())
Q8 = [f"q{i}" for i in range(8)]; DES = {"S5 set 4x8": {q: 8 for q in st}, "eight x4": {q: 4 for q in Q8}, "eight x2 + ck x8 + harm x8": {**{q: 2 for q in Q8}, "ck": 8, "harm": 8}, "eight x2 + ck x16": {**{q: 2 for q in Q8}, "ck": 16}, "eight x2 + ck,harm,q4',premortem x4": {**{q: 2 for q in Q8}, "ck": 4, "harm": 4, "premortem": 4, "safe": 4} if "safe" in C else None, "eight x3 + ck x4 + harm x4": {**{q: 3 for q in Q8}, "ck": 4, "harm": 4}, "ck x32": {"ck": 32}, "harm x32": {"harm": 32}, "q4 x32": {"q4": 32}, "verdict x32": {"q0": 32}}
print("\ncandidates", C); rng = np.random.default_rng(77)
for tt in ("gm", "qw"):
    M = json.loads((s5.folder(tt, "g5") / "g3c_data.json").read_text())["calls"]; ks = list(M); A = s5.answers(s5.C.TEACH[tt]); P = []
    for k in ks: y, n = (np.array(v, float) for v in A[k]); o = np.clip(1 - y - n, 0, 1); f = (1 - o ** 4) / np.maximum(1 - o, 1e-9); P.append(np.stack([y * f, n * f], 1))
    P = np.array(P); print("==", tt)
    for nm, d in DES.items():
        if not d: continue
        z = []
        for _ in range(5):
            S_ = 0
            for q, m in d.items():
                j = C.index(q); p = np.clip(P[:, j], 0, 1); r = np.maximum(1 - p.sum(1), 0); pv = np.c_[p, r]; c = rng.multinomial(m, pv / pv.sum(1, keepdims=True)); x = 2 * np.arcsin(np.sqrt((c[:, 0] + .375) / (c[:, 0] + c[:, 1] + .75))); S_ = S_ + (x if SIGN[j] > 0 else np.pi - x)
            e = ev(S_, ks, M); z.append((e["pool"], e["TSB"]))
        z = np.mean(z, 0); print(f"   {nm:38s} pool {z[0]:.3f} TSB {z[1]:.3f} mean {z.mean():.3f}")

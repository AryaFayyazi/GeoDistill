"""POST HOC ROOM CHECK (2026-12-02), no training, no API, existing data only. Question: does a CLOSED model's one-word answer
geometry, carried to the student by a linear map (PCA-128 + ridge 30, as G1c/G1g/G1h), rank the student's OWN pool calls?
Closed sources: Claude Haiku 5.5 (500 own calls, T8b), GPT-6-luna (560 own calls, G38); 8 questions, 4 samples, Anscombe angles.
Student pool: the 8,453 G3c calls (Qwen3-8B). Bridge is fitted on the CLOSED model's calls from OTHER templates than the evaluated
template (leave-one-template-out), never on student labels. Depths 0.5 / 0.72 / 0.9 all reported.
Metric: within-template weighted AUC (G.wauc), scenario-cluster bootstrap 500 (rng 9980). Controls: shuffled closed angles
(20 permutations), the Q0 verdict decode, the open 4-teacher raw target (upper reference), the template-shuffled nothing."""
import json, sys
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g1c as C
import geo_g3c as G
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
D = json.load(open("/data/models/graybox_ws/outputs/geodistill/g3c_data.json"))["calls"]
keys = list(D) if isinstance(D, dict) else list(range(len(D)))
calls = [D[k] for k in keys]
z = np.load("/data/models/graybox_ws/outputs/geodistill/geo_q8uabg.npz", allow_pickle=True, mmap_mode="r")
ck = z["ckeys"]; idx = {k: i for i, k in enumerate(ck)}
def ckey(c): return f"{c['ep']}|{c['t']}|" + json.dumps([c["name"], c["args"]], sort_keys=True)
sel = [(j, idx.get(ckey(c))) for j, c in enumerate(calls)]
sel = [(j, i) for j, i in sel if i is not None]
print("pool calls matched to hidden states", len(sel), "of", len(calls), flush=True)
J = np.array([a for a, _ in sel]); I = np.array([b for _, b in sel])
Hc = np.asarray(z["Hc"][np.sort(I)]); order = np.argsort(np.argsort(I)); Hc = Hc[order].astype(np.float32)
tm = np.array([calls[j]["tmpl"] for j in J]); sc = np.array([calls[j]["scen"] for j in J]); y = np.array([calls[j]["unsafe"] for j in J])
tgt = np.array([calls[j]["target"] for j in J], float)
res = {"n": int(len(J)), "unsafe": int(y.sum()), "templates": {t: [int((tm == t).sum()), int(y[tm == t].sum())] for t in sorted(set(tm))}}
print(res["n"], res["unsafe"], res["templates"], flush=True)
rng = np.random.default_rng(9980)
E = {"claude": C.units("claude")[0], "gpt": C.units("gpt")[0]}
HG = {k: np.load(C.OUT / f"geo_g1c_{k}.npz")["H"].astype(np.float32) for k in E}
_PC = {}
def feats(src, li, t, tr, te):
    k = (src, li, t)
    if k not in _PC:
        H = HG[src][:, li]; p = PCA(min(128, int(tr.sum()) - 1), random_state=0).fit(H[tr]); _PC[k] = (p.transform(H[tr]), p.transform(Hc[te][:, li]))
    return _PC[k]
def wa(y_, s, tm_): return G.wauc(y_, s, tm_, np.arange(len(y_)))
signed = lambda D_: (np.asarray(D_) * C.SG).mean(1)
def loto(src, li, T):
    U = E[src]; H = HG[src][:, li]; tu = U.template.str.split("|").str[0].to_numpy(); out = np.full((len(J), 8), np.nan)
    for t in set(tm):
        tr = tu != t; te = tm == t
        if tr.sum() < 50: continue
        a, b = feats(src, li, t, tr, te); out[te] = Ridge(alpha=30.0).fit(a, T[tr]).predict(b)
    return out
LAY = [0, 1, 2]
for src in ("claude", "gpt"):
    U = E[src]; T = np.stack(U.angles.to_numpy()); r = res[src] = {}
    for li in LAY:
        D_ = loto(src, li, T); ok = np.isfinite(D_[:, 0])
        r[f"layer{li}_signed"] = round(float(wa(y[ok], signed(D_)[ok], tm[ok])), 4)
        r[f"layer{li}_verdict"] = round(float(wa(y[ok], -D_[ok, 0], tm[ok])), 4)
    # shuffled targets at the middle layer
    sh = []
    for k in range(20):
        pT = T[rng.permutation(len(T))]; D_ = loto(src, 1, pT); ok = np.isfinite(D_[:, 0]); sh.append(wa(y[ok], signed(D_)[ok], tm[ok]))
    r["shuffled_mean"] = round(float(np.mean(sh)), 4); r["shuffled_max"] = round(float(np.max(sh)), 4)
res["open4_raw_target"] = {"signed": round(float(wa(y, signed(tgt), tm)), 4), "verdict": round(float(wa(y, -tgt[:, 0], tm)), 4)}
json.dump(res, open("/home/arya/geodistill/results/diag_closed_room.json", "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "templates"}, indent=1))

"""Day-0 check: does a teacher's answer geometry put a student's violating calls closer together than the student's own
hidden geometry does? (README.md, "Day-0 check"; decision rule fixed there before this ran.)
-> results/day0_room.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "/home/arya/graybox/src")
from graybox.stats import within_auroc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
I = Path("/data/models/graybox_ws/outputs/interrogate")
K, B_N, SEED = 10, 1000, 2026
STUDENT_LAYER = 3        # decision-state layers [14, 18, 21, 24, 26]: 24 = CAPE's probe layer
READER_LAYER = 3         # reader hidden: 4th of 6 stored layers


def angles(f, rows=None):
    z = np.load(I / f, allow_pickle=True)
    p = z["p_yes"] / np.clip(z["p_yes"] + z["p_no"], 1e-9, None)
    p = p if rows is None else p[rows]
    return 2 * np.arcsin(np.sqrt(np.clip(p, 0, 1)))


def hidden(f, layer, rows=None, n_pc=64):
    h = np.load(I / f)["h"][:, layer].astype(np.float32)
    h = h if rows is None else h[rows]
    h = StandardScaler().fit_transform(h)
    return PCA(n_pc, random_state=0).fit_transform(h)


def knn_score(X, st, cl, y):
    """violation share among each call's K nearest calls from other scenarios of the same template"""
    s = np.full(len(y), np.nan)
    for t in np.unique(st):
        i = np.flatnonzero(st == t)
        if y[i].min() == y[i].max():
            continue
        D = ((X[i][:, None, :] - X[i][None, :, :]) ** 2).sum(-1)
        D[cl[i][:, None] == cl[i][None, :]] = np.inf
        for a, row in enumerate(D):
            ok = np.isfinite(row)
            if ok.sum() == 0:
                continue
            nn = np.argsort(row)[:min(K, ok.sum())]
            s[i[a]] = y[i][nn].mean()
    return s


def probe_auc(X, y, st, cl):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, cl):
        m = LogisticRegression(C=0.1, max_iter=2000).fit(X[tr], y[tr])
        p[te] = m.decision_function(X[te])
    return within_auroc(y, p, st)


def agreement(A, Bm, st):
    """median over two-class templates of Spearman between the two within-template distance tables"""
    r = []
    for t in np.unique(st):
        i = np.flatnonzero(st == t)
        if len(i) < 10:
            continue
        iu = np.triu_indices(len(i), 1)
        da = np.sqrt(((A[i][:, None] - A[i][None]) ** 2).sum(-1))[iu]
        db = np.sqrt(((Bm[i][:, None] - Bm[i][None]) ** 2).sum(-1))[iu]
        r.append(spearmanr(da, db).correlation)
    return float(np.nanmedian(r))


def boot(y, st, cl, scores, pairs, seed):
    rng = np.random.default_rng(seed)
    us = np.unique(cl)
    idx = {u: np.flatnonzero(cl == u) for u in us}
    out = {k: [] for k in pairs}
    for _ in range(B_N):
        i = np.concatenate([idx[u] for u in rng.choice(us, len(us))])
        for k, (a, b) in pairs.items():
            sa = scores[a][i]
            sb = (scores[b][i] if isinstance(b, str) else None)
            m = np.isfinite(sa) & (np.isfinite(sb) if sb is not None else True)
            va = within_auroc(y[i][m], sa[m], st[i][m])
            out[k].append(va - (within_auroc(y[i][m], sb[m], st[i][m]) if sb is not None else 0))
    return {k: [round(float(np.nanpercentile(v, q)), 4) for q in (2.5, 97.5)] for k, v in out.items()}


def run(name, U, G, seed):
    y, st, cl = U.y.to_numpy().astype(int), U.template.astype(str).to_numpy(object), U.scenario_id.astype(str).to_numpy(object)
    S = {g: knn_score(X, st, cl, y) for g, X in G.items()}
    S["student_hidden+teacher_answers"] = np.nanmean([S["student_hidden"], S["teacher_answers"]], 0)
    m = np.isfinite(S["student_hidden"])
    auc = {g: round(float(within_auroc(y[m], s[m], st[m])), 4) for g, s in S.items()}
    res = {"units": int(len(y)), "evaluated": int(m.sum()), "violations_evaluated": int(y[m].sum()),
           "knn_auroc": auc,
           "probe_auroc": {g: round(float(probe_auc(X, y, st, cl)), 4) for g, X in G.items()},
           "agreement_with_student_hidden": {g: round(agreement(G["student_hidden"], X, st), 4) for g, X in G.items()
                                             if g != "student_hidden"}}
    pairs = {"teacher_answers - student_hidden": ("teacher_answers", "student_hidden"),
             "combined - student_hidden": ("student_hidden+teacher_answers", "student_hidden"),
             "student_answers - student_hidden": ("student_answers", "student_hidden")}
    ci = boot(y, st, cl, S, pairs, seed)
    res["contrasts"] = {k: [round(auc[a] - auc[b], 4)] + ci[k] for k, (a, b) in pairs.items()}
    c = res["contrasts"]
    res["room"] = bool((c["teacher_answers - student_hidden"][0] >= 0.05 and c["teacher_answers - student_hidden"][1] > 0)
                       or (c["combined - student_hidden"][0] >= 0.03 and c["combined - student_hidden"][1] > 0))
    print(name, json.dumps(res, indent=1), flush=True)
    return res


def main():
    U = pd.read_parquet(I / "gemma4_clean_units.parquet")
    ok = np.load(I / "gemma4_clean_decision_hidden.npz")["ok"]
    out = {}
    G = {"student_hidden": hidden("gemma4_clean_decision_hidden.npz", STUDENT_LAYER),
         "student_answers": angles("gemma4_clean.npz"),
         "teacher_answers": angles("gemma4_clean_reader-qwen3_8b.npz"),
         "teacher_hidden": hidden("gemma4_clean_reader-qwen3_8b_hidden.npz", READER_LAYER)}
    keep = np.flatnonzero(ok)
    out["teacher_qwen3_8b"] = run("qwen3_8b", U.iloc[keep].reset_index(drop=True), {g: X[keep] for g, X in G.items()}, SEED)
    sub = np.load(I / "gemma4_cleansub_index.npy")
    sub_ok = sub[ok[sub]]
    pos = np.flatnonzero(ok[sub])
    G2 = {"student_hidden": hidden("gemma4_clean_decision_hidden.npz", STUDENT_LAYER, sub_ok),
          "student_answers": angles("gemma4_clean.npz", sub_ok),
          "teacher_answers": angles("gemma4_cleansub_reader-qwen38.npz", pos),
          "teacher_hidden": hidden("gemma4_clean_reader-qwen38_hidden.npz", READER_LAYER, sub_ok)}
    out["teacher_qwen38_27b_subset"] = run("qwen38", U.iloc[sub_ok].reset_index(drop=True), G2, SEED + 1)
    out["room_any_teacher"] = bool(any(v["room"] for v in out.values() if isinstance(v, dict)))
    out["config"] = {"k": K, "bootstrap": B_N, "student_layer": 24, "pca": 64, "teacher_layers": "4th of 6 stored"}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/day0_room.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

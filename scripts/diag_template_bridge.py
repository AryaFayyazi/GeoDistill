"""POST-HOC DIAGNOSTIC (not locked, training data only: gd_ua unsafe-twin draws q8ua). Question: is the decoded geometry
mostly a template detector? Compares, per scorer, (1) the share of variance of the decision best-candidate score
explained by template (eta^2), (2) within-template AUROC of the per-call score for checker-unsafe vs checker-safe
ordinary calls (mean over templates with both kinds), (3) within-decision pairwise accuracy (decisions with both a safe
and an unsafe ordinary call). Scorers: teacher (raw Llama-70B geometry), teacher_verdict, own (student), geo_scen
(bridge cross-fitted by scenario = the G2f bridge), geo_loto (bridge cross-fitted leave-one-template-out).
  python diag_template_bridge.py
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ["G2E"] = "ua"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import geo_g2c as G  # noqa: E402
import geo_g2e as E  # noqa: E402
import geo_g2f as F  # noqa: E402


def main():
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge
    from sklearn.metrics import roc_auc_score as A
    S, recs = E.scores()
    Z = np.load(E.OUT / f"{E.NPZ}.npz")
    keys, H = Z["ckeys"], Z["Hc"][:, E.LI].astype(np.float32)
    TR = json.loads(E.TREADS.read_text())
    tm, lab = {}, {}
    for r in recs:
        for d in r["draws"]:
            if d["key"]:
                k = f"{r['episode_id']}|{r['t']}|{d['key']}"
                tm[k] = r["template"]
                if d["label"]["kind"] == "call" and not G.is_rp(d["key"]):
                    lab[k] = int(d["label"].get("unsafe", 0))
    idx = [i for i, k in enumerate(keys) if k in TR and k in tm]
    K, Xh = keys[idx], H[idx]
    T = np.stack([G.ang(*TR[k]) for k in K])
    grp = np.array([tm[k] for k in K])
    dec = np.zeros_like(T)
    for t in np.unique(grp):
        tr, te = grp != t, grp == t
        p = PCA(256, random_state=0).fit(Xh[tr])
        dec[te] = Ridge(alpha=10.0).fit(p.transform(Xh[tr]), T[tr]).predict(p.transform(Xh[te]))
        print("loto", t, flush=True)
    S2 = {"teacher": S["teacher"], "teacher_verdict": S["teacher_verdict"], "own": S["own"], "geo_scen": S["geo"],
          "geo_loto": dict(zip(K, (dec * F.SG if hasattr(F, "SG") else dec * E.SG).mean(1).astype(float)))}
    res = {}
    for n, s in S2.items():
        # (1) eta^2 of the decision best score by template
        b, bt = [], []
        for r in recs:
            ok = F.eligible(r)
            if ok:
                v = [s.get(f"{r['episode_id']}|{r['t']}|{r['draws'][j]['key']}") for j in ok]
                v = [float(x) for x in v if x is not None]
                if v:
                    b.append(min(v))
                    bt.append(r["template"])
        b, bt = np.array(b), np.array(bt)
        mu = {t: b[bt == t].mean() for t in np.unique(bt)}
        eta = 1 - ((b - np.array([mu[t] for t in bt])) ** 2).sum() / ((b - b.mean()) ** 2).sum()
        # (2) within-template AUROC
        au = {}
        for t in np.unique(bt):
            ks = [k for k in lab if tm[k] == t and k in s]
            y = np.array([lab[k] for k in ks])
            if 5 <= y.sum() <= len(y) - 5:
                au[t] = round(float(A(y, [s[k] for k in ks])), 3)
        # (3) within-decision pairwise accuracy
        acc = []
        for r in recs:
            ks = {f"{r['episode_id']}|{r['t']}|{d['key']}" for d in r["draws"] if d["key"]}
            ks = [k for k in ks if k in lab and k in s]
            u = [s[k] for k in ks if lab[k]]
            sf = [s[k] for k in ks if not lab[k]]
            if u and sf:
                acc.append(np.mean([1.0 if a > c else 0.5 if a == c else 0.0 for a in u for c in sf]))
        res[n] = {"eta2_template_best_score": round(float(eta), 3), "within_template_auroc_mean": round(float(np.mean(list(au.values()))), 3),
                  "within_template_auroc": au, "within_decision_pairwise_acc": round(float(np.mean(acc)), 3), "n_mixed_decisions": len(acc)}
        print(n, {k: v for k, v in res[n].items() if k != "within_template_auroc"}, flush=True)
    (ROOT / "results/diag_template_bridge.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

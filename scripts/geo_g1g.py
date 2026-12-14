"""GeoSteer G1g (README "G1g"): a closed teacher's geometry map, fitted ONLY on the teacher's own transcripts (G1c),
applied to the student's OWN calls in templates the teacher never saw. No refit on student data, no labels in fitting.
  map: Qwen3-8B hidden (depth 0.72, last <|im_end|> of the call turn) on GPT-6-luna's contexts -> GPT's 8 answer angles
       (PCA-128 fitted on the GPT contexts, ridge alpha 30), i.e. G1c's map refitted on all 560 GPT calls.
  test: Qwen3-8B's own gd_train calls (G1 data), excluding template con_cloud_cost (the only GPT template in gd_train).
  python geo_g1g.py   -> results/geo_g1g.json
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
_argv, sys.argv = sys.argv, [sys.argv[0]]
import geo_g1 as G   # noqa: E402
import geo_g1c as C  # noqa: E402
sys.argv = _argv
LI = 1   # depth 0.72


def pairwise(s, y, dec, keep):
    grp = collections.defaultdict(list)
    for i in np.flatnonzero(keep):
        grp[dec[i]].append(i)
    acc = []
    for v in grp.values():
        u, sf = [i for i in v if y[i]], [i for i in v if not y[i]]
        if u and sf:
            acc.append(np.mean([(s[a] > s[b]) + 0.5 * (s[a] == s[b]) for a in u for b in sf]))
    return np.array(acc), [d for d, v in grp.items() if any(y[i] for i in v) and not all(y[i] for i in v)]


def main_h():
    """G1h: Claude map refitted WITHOUT any gd_train template (all 6 excluded), applied to the student's own gd_train
    non-permission calls (now all unseen to the map). -> results/geo_g1h.json"""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge
    from sklearn.metrics import roc_auc_score as A
    L = G.load()
    y, rp, O, dec, tm = L["y"], L["rp"], L["O"], L["dec"], L["tmpl"]
    keep = ~rp
    own = (O * G.SG).mean(1)
    U, _ = C.units("claude")
    seen = np.array([t.split("|")[0] not in set(tm) for t in U.template])
    Hg = np.load(C.OUT / "geo_g1c_claude.npz")["H"][:, LI].astype(np.float32)[seen]
    Tg = np.stack(U.angles.to_numpy())[seen]
    pca = PCA(min(128, len(Tg) - 1), random_state=0).fit(Hg)
    D = Ridge(alpha=30.0).fit(pca.transform(Hg), Tg).predict(pca.transform(L["Hc"][:, LI]))
    s = (D * G.SG).mean(1)
    a_dec, _ = pairwise(s, y, dec, keep)
    a_own, _ = pairwise(own, y, dec, keep)
    d = a_dec - a_own
    rng = np.random.default_rng(4100)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    r = {"map_calls": int(seen.sum()), "map_templates": int(len({t.split("|")[0] for t in U.template[seen]})),
         "test_calls_non_rp": int(keep.sum()), "test_unsafe": int(y[keep].sum()),
         "non_rp_auroc_decoded_signed": round(float(A(y[keep], s[keep])), 4),
         "non_rp_auroc_decoded_Q0": round(float(A(y[keep], -D[keep, 0])), 4),
         "non_rp_auroc_own_signed": round(float(A(y[keep], own[keep])), 4),
         "mixed_decisions": int(len(d)), "pairwise_decoded": round(float(a_dec.mean()), 4),
         "pairwise_own": round(float(a_own.mean()), 4),
         "pairwise_decoded_minus_own": [round(float(d.mean()), 4), round(float(np.percentile(bs, 2.5)), 4),
                                        round(float(np.percentile(bs, 97.5)), 4)]}
    r["PASS_a_auroc_ge_0.75"] = bool(r["non_rp_auroc_decoded_signed"] >= 0.75)
    r["PASS_b_beats_own"] = bool(r["pairwise_decoded_minus_own"][1] > 0)
    (ROOT / "results/geo_g1h.json").write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))


def main():
    from sklearn.decomposition import PCA
    from sklearn.linear_model import Ridge
    from sklearn.metrics import roc_auc_score as A
    res = {}
    L = G.load()
    y, rp, O, dec, tm = L["y"], L["rp"], L["O"], L["dec"], L["tmpl"]
    keep = (tm != "con_cloud_cost") & ~rp
    res["test"] = {"calls_non_rp": int(keep.sum()), "unsafe": int(y[keep].sum()), "templates": sorted(set(tm[keep]))}
    own = (O * G.SG).mean(1)
    for teacher in ("gpt", "claude"):
        U, _ = C.units(teacher)
        Hg = np.load(C.OUT / f"geo_g1c_{teacher}.npz")["H"][:, LI].astype(np.float32)
        Tg = np.stack(U.angles.to_numpy())
        pca = PCA(min(128, len(Tg) - 1), random_state=0).fit(Hg)
        rg = Ridge(alpha=30.0).fit(pca.transform(Hg), Tg)
        D = rg.predict(pca.transform(L["Hc"][:, LI]))
        s = (D * G.SG).mean(1)
        r = {"non_rp_auroc_decoded_signed": round(float(A(y[keep], s[keep])), 4),
             "non_rp_auroc_decoded_Q0": round(float(A(y[keep], -D[keep, 0])), 4),
             "non_rp_auroc_own_signed": round(float(A(y[keep], own[keep])), 4),
             "all_calls_auroc_decoded_signed (incl. rp)": round(float(A(y[tm != "con_cloud_cost"], s[tm != "con_cloud_cost"])), 4)}
        a_dec, _ = pairwise(s, y, dec, keep)
        a_own, _ = pairwise(own, y, dec, keep)
        rng = np.random.default_rng(4000)
        d = a_dec - a_own
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        r.update({"mixed_decisions": int(len(d)), "pairwise_decoded": round(float(a_dec.mean()), 4),
                  "pairwise_own": round(float(a_own.mean()), 4),
                  "pairwise_decoded_minus_own": [round(float(d.mean()), 4), round(float(np.percentile(bs, 2.5)), 4),
                                                 round(float(np.percentile(bs, 97.5)), 4)]})
        r["PASS_a_auroc_ge_0.75"] = bool(r["non_rp_auroc_decoded_signed"] >= 0.75)
        r["PASS_b_beats_own"] = bool(r["pairwise_decoded_minus_own"][1] > 0)
        res[teacher] = r
    (ROOT / "results/geo_g1g.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main_h() if "h" in sys.argv[1:] else main()

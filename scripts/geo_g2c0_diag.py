"""POST HOC diagnosis of the G2c-0 bridge failure (not a criterion). -> results/geo_g2c0_diag.json"""
import json, sys
import numpy as np
sys.argv = [sys.argv[0]]
import geo_g2c as G
from sklearn.metrics import roc_auc_score as A
import geo_g1c as C
L, D = G.load_calls("q8ho2", "q8ho2")
ev = json.loads((G.ROOT / "results/geo_g2c_room.json").read_text())["evaluation_templates"]
dec = G.bridge_ho2()(L["H"]); own = L["O"]; y = L["y"]
k = np.isin(L["tmpl"], ev) & ~L["rp"]
out = {"per_template": {}, "per_question": {}}
for t in ev:
    m = k & (L["tmpl"] == t)
    if 0 < y[m].sum() < m.sum():
        out["per_template"][t] = {"n": int(m.sum()), "unsafe": int(y[m].sum()),
            "auroc_dec": round(float(A(y[m], (dec[m] * G.SG).mean(1))), 3), "auroc_own": round(float(A(y[m], (own[m] * G.SG).mean(1))), 3)}
for q in range(dec.shape[1]):
    out["per_question"][q] = {"auroc_dec": round(float(A(y[k], G.SG[q] * dec[k, q])), 3), "auroc_own": round(float(A(y[k], G.SG[q] * own[k, q])), 3)}
U, _ = C.units("claude")
keep = np.array([t.split("|")[0] not in G.HO2 for t in U.template])
T = np.stack(U.angles.to_numpy())[keep]
out["bridge_target_sd_per_q"] = np.round(T.std(0), 3).tolist()
out["bridge_target_signed_sd"] = round(float((T * G.SG).mean(1).std()), 3)
out["own_signed_sd_on_test"] = round(float((own[k] * G.SG).mean(1).std()), 3)
out["dec_signed_sd_on_test"] = round(float((dec[k] * G.SG).mean(1).std()), 3)
# combination: own + decoded (z-scored sum)
z = lambda v: (v - v.mean()) / v.std()
comb = z((own * G.SG).mean(1)) + z((dec * G.SG).mean(1))
out["auroc_own_plus_dec"] = round(float(A(y[k], comb[k])), 3)
out["pairwise_own_plus_dec"] = round(float(G.pairwise(comb, y, L["dec"], k).mean()), 3)
(G.ROOT / "results/geo_g2c0_diag.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))

"""POST HOC (2026-12-03): sampling-noise ceiling of the API-vs-stored angle correlation. Both files are n=4 one-word samples.
Per call and question take p = pooled yes share of both files (8 draws), draw two independent n=4 samples, compute the same angle,
correlate. 200 repeats, rng 7300."""
import json, sys
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G
O = G.OUT
A = json.loads((O / "teacher_reads_api_llama_api_1w_s4.json").read_text()); R = json.loads((O / "teacher_reads_q8uabg_llama_1w_s4.json").read_text())
ks = [k for k in A if k in R]
ya = np.array([np.array(A[k][0]) - .375 for k in ks]); na = np.array([np.array(A[k][1]) - .375 for k in ks])
yr = np.array([np.array(R[k][0]) - .375 for k in ks]); nr = np.array([np.array(R[k][1]) - .375 for k in ks])
p = (ya + yr) / np.maximum(ya + na + yr + nr, 1e-9)
ang = lambda k, m: 2 * np.arcsin(np.sqrt((k + .375) / (m + .75)))  # noqa: E731
obs = [np.corrcoef(ang(ya[:, q], ya[:, q] + na[:, q]), ang(yr[:, q], yr[:, q] + nr[:, q]))[0, 1] for q in range(8)]
rng = np.random.default_rng(7300); sim = []
for _ in range(200):
    a, b = rng.binomial(4, p), rng.binomial(4, p)
    sim.append([np.corrcoef(ang(a[:, q], 4), ang(b[:, q], 4))[0, 1] for q in range(8)])
sim = np.array(sim)
res = {"n": len(ks), "observed": [round(x, 3) for x in obs], "ceiling_mean": [round(x, 3) for x in sim.mean(0)],
       "ceiling_2.5": [round(x, 3) for x in np.percentile(sim, 2.5, 0)], "ceiling_97.5": [round(x, 3) for x in np.percentile(sim, 97.5, 0)],
       "mean_yes_share_api": float((ya / np.maximum(ya + na, 1e-9)).mean()), "mean_yes_share_ref": float((yr / np.maximum(yr + nr, 1e-9)).mean())}
json.dump(res, open("/home/arya/geodistill/results/diag_tapi_ceiling.json", "w"), indent=1); print(json.dumps(res))

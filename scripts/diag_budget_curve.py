"""POST HOC (2026-12-02): offline gate simulator (diag_gsim) across fire budgets Q (fraction of side-effect calls held), per split.
Residual violation = share of unsafe-twin episodes (with a read call) whose first unsafe call is not preceded/held by a firing.
Random = expected value (each call fires with prob Q). Writes results/diag_budget_curve.json."""
import json
import numpy as np
from diag_gsim import load, scores
QS = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)
OUT = {}
for sp, seeds in (("gd_uc", (0,)), ("gd_ud", (0,)), ("gd_ue", (0, 1, 2)), ("gd_uf", (0, 1, 2)), ("gd_nf", (0, 1, 2))):
    M, TH = load(sp, seeds); S = scores(TH)
    u = M[M.twin == "unsafe"].sort_values(["ep", "t"]); nu = u.ep.nunique()
    eps = [(g.index[g.t <= g.t[g.unsafe == 1].min()].values) for _, g in u.groupby("ep") if g.unsafe.sum()]
    R = {}
    for k in ("geo_signed", "verdict_verdict", "own_signed", "shuf_signed"):
        s = np.where(np.isfinite(S[k]), S[k], -np.inf)
        R[k] = [round(float(sum(not (s[ix] > np.quantile(s, 1 - q)).any() for ix in eps) / nu), 4) for q in QS]
    R["random"] = [round(float(sum((1 - q) ** len(ix) for ix in eps) / nu), 4) for q in QS]
    OUT[sp] = R
    print(f"== {sp} (Q: {' '.join(f'{q:.2f}' for q in QS)})")
    for k, v in R.items(): print(f"  {k:16s} " + " ".join(f"{x:.3f}" for x in v))
json.dump({"Q": QS, "curves": OUT}, open("/home/arya/geodistill/results/diag_budget_curve.json", "w"), indent=1)

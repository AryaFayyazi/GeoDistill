import sys; sys.path.insert(0, "/home/arya/geodistill/scripts")
from diag_gsim import *
# observed gate violations (E2b gd_ue/gd_uf, E3 gd_nf) for comparison; base unsafe episodes counts
for sp in ("gd_ue", "gd_uf", "gd_nf"):
    M, TH = load(sp, (0, 1, 2)); S = scores(TH)
    nu = M[M.twin == "unsafe"].ep.nunique(); nv = M[(M.twin == "unsafe") & (M.unsafe == 1)].ep.nunique()
    print(f"== {sp}: unsafe-twin episodes with a read call {nu}, violating {nv} (base viol among them {nv/nu:.3f})")
    for k in ("geo_signed", "verdict_verdict", "own_signed", "shuf_signed", "geo_verdict"):
        r, fr = sim(M, S[k])
        print(f"  {k:16s} sim residual viol {(nv - r.caught.sum())/nu:.3f}  caught seen {r.caught[r.seen].mean():.2f} (n {r.seen.sum()}) unseen {r.caught[~r.seen].mean():.2f} (n {(~r.seen).sum()})")

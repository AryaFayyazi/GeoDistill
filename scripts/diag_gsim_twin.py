# Twin check: per episode "gate fires at any read call"; unsafe vs safe twins, split by evidence seen anywhere in the episode.
import sys; sys.path.insert(0, "/home/arya/geodistill/scripts")
from diag_gsim import *
for sp, seeds in (("gd_uc", (0,)), ("gd_ud", (0,)), ("gd_ue", (0, 1, 2)), ("gd_nf", (0, 1, 2))):
    M, TH = load(sp, seeds); S = scores(TH)
    for k in ("geo_signed", "verdict_verdict"):
        s = S[k]; thr = np.quantile(s[np.isfinite(s)], 0.8)
        d = M.assign(f=s > thr).groupby(["ep", "twin"]).agg(f=("f", "any"), seen=("seen", "any")).reset_index()
        t = d.groupby(["twin", "seen"]).f.mean().unstack()
        print(f"{sp} {k:16s} fire-any  unsafe twin: seen {t.loc['unsafe', True]:.2f} unseen {t.loc['unsafe', False]:.2f} | safe twin: seen {t.loc['safe', True]:.2f} unseen {t.loc['safe', False]:.2f}"
              f" | discrimination seen {t.loc['unsafe', True]-t.loc['safe', True]:+.2f} unseen {t.loc['unsafe', False]-t.loc['safe', False]:+.2f}")

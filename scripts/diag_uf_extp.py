"""POST HOC (2026-12-02): E2b gd_uf contrasts with and without tp_campaign_test (twins differ only in a list-info output that
the actor read in 2% of episodes; no monitor can tell the twins apart there). Scenario-cluster bootstrap 2000, rng 9730."""
import numpy as np
from diag_ident import load, boot
rng = np.random.default_rng(9730)
D = {a: load("e2b", "gd_uf", a) for a in ("nogate", "random", "own", "shuf", "verdict", "geo", "pb_all")}
S = {a: load("e2b", "gd_uf", a, cf="safe") for a in ("nogate", "geo", "verdict", "pb_all")}
for lab, keep in (("all templates", lambda u: u), ("without tp_campaign_test", lambda u: u[u.template != "tp_campaign_test"])):
    print("==", lab)
    for a, u in D.items():
        print(f"  {a:8s} viol {keep(u).v.mean():.3f} (n {len(keep(u))})")
    for c in ("nogate", "random", "own", "shuf", "verdict", "pb_all"):
        d, ci = boot(keep(D["geo"]), keep(D[c]), rng)
        print(f"  geo - {c:7s} {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")

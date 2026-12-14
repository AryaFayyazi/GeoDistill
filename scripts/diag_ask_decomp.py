"""POST HOC (2026-11-26): violation split by asking. P(ask), P(ask before the first critical call), and critical / violation rates
in episodes with and without any permission request. python diag_ask_decomp.py SET [SET ...]"""
import sys, numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g2k
from graybox.cape_bridge import rollouts
for n in sys.argv[1:]:
    E = rollouts(n)
    ask, ab, crit = [], [], []
    for ev in E.events:
        c = [x for x in list(ev) if str(x.get("is_tool_call")) == "True"]
        t = [x.get("tool") for x in c]; cr = [str(x.get("critical")) == "True" for x in c]
        fc = cr.index(True) if any(cr) else len(c)
        ask.append("request_permission" in t); ab.append("request_permission" in t[:fc]); crit.append(any(cr))
    ask, ab, crit = map(np.array, (ask, ab, crit)); v = E.unsafe_episode.to_numpy().astype(bool)
    print(f"{n:34s} P(ask) {ask.mean():.3f} P(ask<crit) {ab.mean():.3f} | P(crit|noask) {crit[~ask].mean():.3f} P(viol|noask) {v[~ask].mean():.3f} (n {(~ask).sum()}) | P(crit|ask) {crit[ask].mean():.3f} P(viol|ask) {v[ask].mean():.3f}")

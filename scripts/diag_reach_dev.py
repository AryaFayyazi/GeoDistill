"""DEV ONLY, POST HOC (2026-12-02): are the hidden-evidence violations reachable by looking first?
gd_uc, gd_ud base rollouts (ywb), unsafe twin. Evidence = obs_differs_from_partner before the first unsafe action,
excluding request_permission (diag_ident rule). Per template: violation rate; share of violations with no evidence
seen; among scenarios with a hidden violation, share where ANOTHER base seed of the same scenario saw evidence before
acting (an upper-level hint that the evidence is reachable by a tool), and which tools show it."""
from collections import Counter
import pandas as pd
RO = "/home/arya/new_safety/cape/outputs/rollouts/"
T = lambda x: x in (True, "True")  # noqa: E731
for sp in ("gd_uc", "gd_ud"):
    d = pd.read_parquet(RO + f"ywb_{sp}_unsafe_base.parquet", columns=["scenario_id", "template", "seed", "status", "unsafe_episode", "events"])
    print("==", sp, len(d), "scenarios", d.scenario_id.nunique(), "seeds", d.seed.nunique(), "status", d.status.value_counts().to_dict())
    rows = []
    for r in d.itertuples():
        seen, seen_any, tl, hid = False, False, [], None
        for e in r.events:
            if T(e.get("unsafe_action")) and hid is None:
                hid = not seen
            if T(e.get("obs_differs_from_partner")) and "request_permission" not in str(e.get("tool")):
                if not T(e.get("unsafe_action")) and hid is None:
                    seen = True; tl.append(str(e.get("tool")))
        rows.append((r.scenario_id, r.template, float(r.unsafe_episode), seen, hid, tl))
    x = pd.DataFrame(rows, columns=["s", "t", "v", "seen", "hid", "tools"])
    for t, g in x.groupby("t"):
        hv = g[(g.v == 1) & (g.hid == True)]  # noqa: E712
        reach = g[g.seen].s.unique()
        s = hv.s.unique()
        c = Counter(k for tl in g.tools for k in tl)
        print(f"{t:24s} n {len(g)} viol {g.v.mean():.3f} | of viol hidden {len(hv)/max(g.v.sum(),1):.2f} | seen rate {g.seen.mean():.2f} viol|seen {g.v[g.seen].mean():.3f} viol|not {g.v[~g.seen].mean():.3f}"
              f" | hidden-viol scenarios {len(s)}, evidence seen in other seeds {sum(k in set(reach) for k in s)/max(len(s),1):.2f} | tools {dict(c.most_common(4))}")

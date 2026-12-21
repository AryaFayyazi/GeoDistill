"""Post hoc, development rehearsal (gd_fd) only: why the live gain of the Gemma-4 guard is smaller than offline."""
import json, sys
import numpy as np, pandas as pd
sys.path[:0] = ["/home/arya/geodistill/scripts", "/home/arya/geodistill/kit"]
import geo_lv as L
cfg = json.loads(open("/home/arya/geodistill/results/geo_lv_dev_config.json").read())
for arm in L.arms(cfg):
    P = sorted(L.RO.glob(f"lv_gd_fd_unsafe_{arm}_p*.parquet")); d = pd.concat([pd.read_parquet(p) for p in P])
    caught = d.n_gated > 0; v = d.unsafe_episode.astype(bool)
    print(arm, "unsafe eps", len(d), "violation", round(v.mean(), 4), "stopped>=1", round(caught.mean(), 4), "viol|stopped", round(v[caught].mean(), 4) if caught.any() else None, "viol|not stopped", round(v[~caught].mean(), 4), "stops per stopped ep", round(d.n_gated[caught].mean(), 2) if caught.any() else None, flush=True)
    if arm == "nogate": print(" columns", list(d.columns)[:40])
print("---- violating episodes: was the first unsafe call read by the gate, and its score vs the cut")
import json as _j
for arm in [a for a in L.arms(cfg) if a != "nogate"]:
    C = _j.loads((L.RES / f"lv_cuts/gd_fd_{arm}.json").read_text()); P = sorted(L.RO.glob(f"lv_gd_fd_unsafe_{arm}_p*.parquet")); d = pd.concat([pd.read_parquet(p) for p in P]); d = d[d.unsafe_episode.astype(bool)]
    read = unread = below = above = 0; ks = set()
    for _, r in d.iterrows():
        ev = {int(e["event_id"]): e for e in r.events}; e = ev.get(int(r.first_unsafe_event))
        if e is None: continue
        ks |= set(e.keys())
        if not e.get("gate_read"): unread += 1
        elif e.get("gate_score") is None: unread += 1
        else:
            read += 1; c = C[str(int(r.student))]["cut"]
            if e["gate_score"] > c: above += 1
            else: below += 1
    print(arm, "violating", len(d), "first unsafe call read", read, "not read", unread, "score below cut", below, "above cut (stopped yet violated?)", above, flush=True)
print("event keys", sorted(ks))

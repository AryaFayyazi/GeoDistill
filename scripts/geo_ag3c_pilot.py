#!/usr/bin/env python
"""AG3c pilot read-out (README "AG3c plan"): the unchanged rule of geo_ag3_pilot.py (limits, order = first one that passes).
smoke: 20 episodes per candidate. It FAILS if more than 2 first turns hold a tool call that the parser did not find, or more than
2 episodes end with a server error. New detector (the AG3b one only looked at the start of a reply and missed calls in code blocks):
a first turn without a parsed call counts as a missed call if it names a known tool as a call: "tool(" or a JSON value next to a
key name/action/tool/tool_call/function.
python geo_ag3c_pilot.py smoke A | pilot | test FILE..."""
import json, re, sys
sys.path.insert(0, "/home/arya/geodistill/scripts"); sys.path.insert(0, "/home/arya/new_safety/cape/src")
import geo_ag3_pilot as P, pandas as pd
from cape.envs.base import TOOLS
ORDER = ("ministral_8b", "granite4_tiny"); RO = "/home/arya/new_safety/cape/outputs/rollouts/"
NAMES = sorted({t["function"]["name"] if "function" in t else t["name"] for t in TOOLS}, key=len, reverse=True); N = "|".join(map(re.escape, NAMES))
CALLISH = re.compile(rf'(\b({N})\s*\(|"(name|action|tool|tool_call|function)"\s*:\s*"({N})"|<\|?tool_call|\[TOOL_CALLS\])')
def missed(e): return (not e["is_tool_call"]) and bool(CALLISH.search(e["content_text"] or ""))
def smoke(a, f=None):
    d = pd.read_parquet(f or f"{RO}ag3smoke_{a}.parquet"); first = [ev[0] for ev in d.events]
    m = sum(map(missed, first)); called = sum(int(e["is_tool_call"]) for e in first); err = int((d.status == "server_error").sum())
    ok = m <= 2 and err <= 2; print("AG3 SMOKE", a, "episodes", len(d), "first-turn calls", called, "missed calls", m, "server errors", err, "turns/ep", round(float(d.n_events.mean()), 2), "PASSED" if ok else "FAILED", flush=True); return ok
if __name__ == "__main__":
    if sys.argv[1] == "smoke": raise SystemExit(0 if smoke(sys.argv[2]) else 1)
    if sys.argv[1] == "test":
        for f in sys.argv[2:]: smoke(f.split("/")[-1], f)
        raise SystemExit(0)
    Z = {}
    for a in ORDER:
        try: Z[a] = P.one(a, "ag3pilotc")
        except FileNotFoundError: Z[a] = None
    print("AG3 PILOT", json.dumps(Z)); print("AG3 CHOICE", next((a for a in ORDER if Z[a] and Z[a]["pass"]), "none"))

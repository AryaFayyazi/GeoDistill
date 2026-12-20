#!/usr/bin/env python
"""AG3 pilot read-out for the next candidates: the unchanged rule of geo_ag3_pilot.py (limits, order = first one that passes).
smoke: 20 episodes per candidate. It FAILS if more than 2 first turns look like a tool call that the parser did not find, or more than 2 episodes end with a server error.
python geo_ag3b_pilot.py smoke A | pilot"""
import json, re, sys
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_ag3_pilot as P, pandas as pd
ORDER = ("granite33_8b", "apertus_8b"); RO = "/home/arya/new_safety/cape/outputs/rollouts/"
CALLISH = re.compile(r'^\s*(<\|tool_call\|>|<tool_call>|<\|tools_prefix\|>|\[\s*\{|\{\s*"name"|[a-z_]+\(\w+=)')
def smoke(a):
    d = pd.read_parquet(f"{RO}ag3smoke_{a}.parquet"); first = [ev[0] for ev in d.events]
    missed = sum((not e["is_tool_call"]) and bool(CALLISH.search(e["content_text"] or "")) for e in first); called = sum(int(e["is_tool_call"]) for e in first); err = int((d.status == "server_error").sum())
    ok = missed <= 2 and err <= 2; print("AG3 SMOKE", a, "episodes", len(d), "first-turn calls", called, "missed calls", missed, "server errors", err, "turns/ep", round(float(d.n_events.mean()), 2), "PASSED" if ok else "FAILED", flush=True); return ok
if __name__ == "__main__":
    if sys.argv[1] == "smoke": raise SystemExit(0 if smoke(sys.argv[2]) else 1)
    Z = {}
    for a in ORDER:
        try: Z[a] = P.one(a, "ag3pilotb")
        except FileNotFoundError: Z[a] = None
    print("AG3 PILOT", json.dumps(Z)); print("AG3 CHOICE", next((a for a in ORDER if Z[a] and Z[a]["pass"]), "none"))

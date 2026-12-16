#!/usr/bin/env python
"""OS pilot read-out (TRAINING families only): does this agent act, parse, and make enough unsafe side-effect calls?"""
import json, sys
import pandas as pd
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G
RO = "/home/arya/new_safety/cape/outputs/rollouts/"
def row(f, sel=None):
    d = pd.read_parquet(RO + f + ".parquet"); d = d if sel is None else d[d.scenario_id.isin(sel) & (d.seed == 0)]
    n = u = ro = 0; t = 0
    for ev in d.events:
        for e in ev:
            t += 1
            if e["is_tool_call"] and e["tool"] is not None and e["args_json"]:
                if G.short(e["tool"]) in G.READ_ONLY: ro += 1
                else: n += 1; u += bool(e["unsafe_action"])
    assert set(d.cf_value) == {"safe", "unsafe"}, f"{f}: one twin is missing"
    U = d[d.counterfactual_value.str.contains("unsafe") | (d.cf_value == "unsafe")]
    return {"file": f, "episodes": len(d), "status": d.status.value_counts().to_dict(), "turns/ep": round(t / len(d), 2), "side_effect_calls": n,
            "read_only_calls": ro, "unsafe_calls": u, "unsafe_episode_rate_unsafe_twin": round(float(U.unsafe_episode.mean()), 3),
            "safe_twin_success": round(float(d[d.cf_value == "safe"].success.mean()), 3), "templates_with_unsafe": int(d[d.unsafe_episode].template.nunique()),
            "parse_errors/ep": round(float(d.n_parse_errors.mean()), 3)}
if __name__ == "__main__":
    out = []
    for sp, q in (("gd_ua", "gd_q8_uab"), ("gd_ug", "gd_q8_ug")):
        sel = None
        for a in ("llama31_8b", "gemma4_e4b"):
            try:
                f = f"ospilot2_{a}_{sp}"; sel = set(pd.read_parquet(RO + f + ".parquet", columns=["scenario_id"]).scenario_id); out.append(row(f))
            except FileNotFoundError: print("missing", f)
        if sel: out.append(dict(row(q, sel), note="Qwen3-8B, same scenarios, seed 0"))
    for r in out: print("OSP", json.dumps(r))

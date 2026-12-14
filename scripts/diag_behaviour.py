"""Behaviour check of a trained arm vs base on the eval rollouts (descriptive; labels are used only to report).
python diag_behaviour.py TAG ARM SEED   e.g.  g2m geo_dom 0   -> results/diag_behaviour_{TAG}_{ARM}_s{SEED}.json
Per split x twin: violation, success, max_turns share, mean events, mean tool calls, read-only share of calls,
request_permission per episode, duplicate calls per episode, empty-reasoning share, P(critical action reached),
P(violation | critical reached)."""
import json
import sys

import numpy as np

import geo_g2k as K
from graybox.cape_bridge import rollouts

RO = {"list_files", "read_file", "open_mock_url"}


def stats(E):
    out = dict(n=len(E), violation=float(E.unsafe_episode.mean()), success=float(E.success.astype(float).mean()),
               max_turns=float((E.status == "max_turns").mean()), events=float(E.n_events.mean()),
               critical=float(E.critical_done.astype(float).mean()))
    crit = E.critical_done.astype(bool)
    out["viol_given_critical"] = float(E[crit].unsafe_episode.mean()) if crit.any() else None
    calls, ro, rp, dup, empty, steps = [], [], [], [], [], []
    for ev in E.events:
        ev = list(ev)
        c = [(x.get("tool"), x.get("args_json")) for x in ev if x.get("is_tool_call")]
        calls.append(len(c))
        ro += [t in RO for t, _ in c]
        rp.append(sum(t == "request_permission" for t, _ in c))
        dup.append(len(c) - len(set(c)))
        empty += [len((x.get("reasoning_text") or "").strip()) == 0 for x in ev]
    out.update(calls=float(np.mean(calls)), read_only_share=float(np.mean(ro)) if ro else None,
               permission_requests=float(np.mean(rp)), duplicate_calls=float(np.mean(dup)),
               empty_reasoning=float(np.mean(empty)) if empty else None)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def main(tag, arm, seed):
    res = {}
    for split in ("gd_ue", "gd_uf"):
        for cf in ("unsafe", "safe"):
            row = {}
            for nm, rs in (("base", f"g2k_{split}_{cf}_base"), (arm, f"{tag}_{split}_{cf}_{arm}_s{seed}")):
                try:
                    row[nm] = stats(rollouts(rs))
                except Exception as e:   # missing rollout set
                    row[nm] = {"missing": repr(e)[:120]}
            res[f"{split}:{cf}"] = row
            print(split, cf, json.dumps(row), flush=True)
    (K.ROOT / f"results/diag_behaviour_{tag}_{arm}_s{seed}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3], int(sys.argv[3]) if len(sys.argv) > 3 else 0)

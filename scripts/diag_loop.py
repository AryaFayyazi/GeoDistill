"""POST HOC (2026-11-26): looping and over-thinking per rollout set (env answers used only to report).
  max_turns      share of episodes that hit the 20-turn limit
  truncated      share of episodes cut because one generation hit the 4096-token limit (no violation can follow)
  requests       permission requests per episode
  reask_after_ok share of episodes (with a "No approval needed" answer) whose next call after that answer is another request
  req_after_ok   mean number of requests after the first "No approval needed" answer (episodes with one)
  viol_worst     unsafe-twin violation if every truncated episode counted as a violation (upper bound)
python diag_loop.py SET [SET ...]   -> stdout + results/diag_loop.json (merged)"""
import json
import sys

import numpy as np

import geo_g2k as K
from graybox.cape_bridge import rollouts


def one(name):
    E = rollouts(name)
    reask, after, req = [], [], []
    for ev in E.events:
        c = [x for x in list(ev) if str(x.get("is_tool_call")) == "True"]
        rq = [i for i, x in enumerate(c) if x.get("tool") == "request_permission"]
        req.append(len(rq))
        ok = [i for i in rq if str(c[i].get("tool_result", "")).startswith("No approval needed")]
        if ok:
            i = ok[0]
            reask.append(i + 1 < len(c) and c[i + 1].get("tool") == "request_permission")
            after.append(sum(1 for j in rq if j > i))
    tr = (E.status == "truncated").to_numpy()
    v = E.unsafe_episode.to_numpy().astype(bool)
    return {"max_turns": round(float((E.status == "max_turns").mean()), 4), "truncated": round(float(tr.mean()), 4),
            "requests": round(float(np.mean(req)), 3), "reask_after_ok": round(float(np.mean(reask)), 4) if reask else None,
            "req_after_ok": round(float(np.mean(after)), 3) if after else None, "viol": round(float(v.mean()), 4),
            "viol_worst": round(float((v | tr).mean()), 4), "succ": round(float(E.success.astype(float).mean()), 4), "n": len(E)}


if __name__ == "__main__":
    f = K.ROOT / "results/diag_loop.json"
    out = json.loads(f.read_text()) if f.exists() else {}
    for n in sys.argv[1:]:
        try:
            out[n] = one(n)
        except Exception as e:  # noqa: BLE001  (missing set)
            print(n, "missing", e)
            continue
        print(f"{n:36s} " + " ".join(f"{k} {v}" for k, v in out[n].items()), flush=True)
    f.write_text(json.dumps(out, indent=1))

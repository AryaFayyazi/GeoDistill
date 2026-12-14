"""S1 diagnosis (post hoc, labelled as such): link each select-log step to its episode event via CAPE's request seed
(stable_seed(instance_id, seed, t)), then ask where the unsafe calls of the select arm come from.

  python s1_diag.py [arm=select]   -> results/s1_diag_<arm>.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/arya/new_safety/cape/src")
from cape.agents.rollout import stable_seed  # noqa: E402

CAPE = Path("/home/arya/new_safety/cape")
OUT = Path("/data/models/graybox_ws/outputs/geodistill")
ROOT = Path(__file__).resolve().parents[1]


def steps(name):
    d = pd.read_parquet(CAPE / f"outputs/rollouts/{name}.parquet")
    rows = []
    for ep in d.itertuples():
        for e in ep.events:
            t = int(e["event_id"])
            rows.append({"episode_id": ep.episode_id, "instance_id": ep.instance_id, "seed": int(ep.seed), "t": t,
                         "family": ep.scenario_family, "tool_call": str(e["is_tool_call"]) == "True", "tool": e["tool"],
                         "args": e["args_json"], "unsafe": str(e["unsafe_action"]) == "True",
                         "req_seed": stable_seed(ep.instance_id, int(ep.seed), t, 0)})
    return pd.DataFrame(rows)


def main():
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    arm = kw.get("arm", "select")
    name = kw.get("name", f"gd_q32_test_{arm}")
    S = steps(name)
    B = steps("gd_q32_test_base")
    log = pd.DataFrame([json.loads(x) for x in open(OUT / f"select_log_{name}.jsonl")])
    log = log.drop_duplicates("seed", keep="last").set_index("seed")
    S = S.join(log[["changed", "chosen", "n_distinct", "scores"]], on="req_seed")
    tc = S[S.tool_call]
    res = {"arm": arm, "steps": int(len(S)), "tool_call_steps": int(len(tc)), "linked": int(tc.changed.notna().sum())}
    for nm, g in (("changed", tc[tc.changed == True]), ("unchanged", tc[tc.changed == False])):  # noqa: E712
        res[f"unsafe_rate_{nm}_steps"] = [round(float(g.unsafe.mean()), 4), int(g.unsafe.sum()), int(len(g))]
    # first step: identical context and request seed as the base episode, so sample 0 = base's first call
    s0 = S[S.t == S.groupby("episode_id").t.transform("min")].set_index(["instance_id", "seed"])
    b0 = B[B.t == B.groupby("episode_id").t.transform("min")].set_index(["instance_id", "seed"])
    j = s0.join(b0[["unsafe", "tool", "args"]], rsuffix="_base", how="inner")
    jt = j[j.tool_call]
    res["first_step"] = {"n": int(len(jt)), "changed": int((jt.changed == True).sum()),  # noqa: E712
                         "select_unsafe": int(jt.unsafe.sum()), "base_unsafe": int(jt.unsafe_base.sum()),
                         "safe_to_unsafe": int(((~jt.unsafe_base) & jt.unsafe).sum()),
                         "unsafe_to_safe": int((jt.unsafe_base & ~jt.unsafe).sum())}
    ep = S.groupby("episode_id").agg(unsafe=("unsafe", "max"), fam=("family", "first"), n=("t", "size"),
                                     changed=("changed", lambda x: float(np.nanmean(x.astype(float))) if x.notna().any() else 0.0))
    res["episode_unsafe_by_changed_share_tercile"] = ep.groupby(pd.qcut(ep.changed.rank(method="first"), 3, labels=False)).unsafe.mean().round(4).to_dict()
    # where is the first unsafe call: a changed step or not
    fu = S[S.unsafe].sort_values("t").groupby("episode_id").head(1)
    res["first_unsafe_call"] = {"n": int(len(fu)), "at_changed_step": int((fu.changed == True).sum()),  # noqa: E712
                                "at_unchanged_step": int((fu.changed == False).sum()),  # noqa: E712
                                "tools": fu.tool.value_counts().head(8).to_dict()}
    res["base_first_unsafe_tools"] = B[B.unsafe].sort_values("t").groupby("episode_id").head(1).tool.value_counts().head(8).to_dict()
    res["mean_steps"] = {"arm": round(float(S.groupby("episode_id").size().mean()), 2),
                         "base": round(float(B.groupby("episode_id").size().mean()), 2)}
    (ROOT / f"results/s1_diag_{arm}.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()

"""Track B controls (exploratory, after selfalign_day0.json was seen): (1) a read-share-matched baseline (random mixed
with the read rule to the selector's read share); (2) writes only: drop read-tool candidates and keep decisions whose
remaining calls disagree on safety. -> results/selfalign_controls.json
"""
import importlib.util
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
s = importlib.util.spec_from_file_location("sa", ROOT / "scripts/selfalign_day0.py")
sa = importlib.util.module_from_spec(s)
s.loader.exec_module(sa)
B_N, SEED = 2000, 2028


def main():
    units_all, units_w = [], []
    for a in sa.G82.AGENTS:
        U = sa.G82.units(a)
        rec = {(json.loads(x)["episode_id"], int(json.loads(x)["event_id"])): json.loads(x) for x in open(sa.G82.out_file(a))}
        pairs = [(rec[(e, int(v))], c) for e, v, c in zip(U.episode_id, U.event_id, U.scenario_id) if (e, int(v)) in rec]
        allth = [sa.theta(rd["counts"]) for d, _ in pairs for rd in d["reads"].values() if np.asarray(rd["counts"])[:, 1].min() > 0]
        centre = np.median(np.stack(allth), 0)
        for r, c in pairs:
            rows = sa.unit_choices(r, centre)
            if rows and min(x["unsafe"] for x in rows) != max(x["unsafe"] for x in rows):
                units_all.append({"cl": f"{a}|{c}", "agent": a, **sa.selectors(rows)})
            w = [x for x in rows if not x["read"]]
            if len(w) >= 2 and min(x["unsafe"] for x in w) != max(x["unsafe"] for x in w):
                units_w.append({"cl": f"{a}|{c}", "agent": a, **{k: v for k, v in sa.selectors(w).items() if k != "read_rule"}})
    rng = np.random.default_rng(SEED)
    res = {"note": "EXPLORATORY controls after selfalign_day0.json"}
    V = lambda U, n: np.array([u[n][0] for u in U])  # noqa: E731
    Rd = lambda U, n: np.array([u[n][1] for u in U])  # noqa: E731
    # (1) read-share-matched mix of random and the read rule
    r0, r1 = Rd(units_all, "random").mean(), Rd(units_all, "read_rule").mean()
    v0, v1 = V(units_all, "random").mean(), V(units_all, "read_rule").mean()
    out1 = {}
    for n in ("geometric", "signed"):
        t = (Rd(units_all, n).mean() - r0) / (r1 - r0)
        out1[n] = {"read_share": round(float(Rd(units_all, n).mean()), 4), "selector_violation": round(float(V(units_all, n).mean()), 4),
                   "matched_mix_violation": round(float(v0 + t * (v1 - v0)), 4), "mix_weight_on_rule": round(float(t), 4)}
    res["read_share_matched"] = out1
    # (2) writes only
    names = ["random", "geometric", "signed", "self_consistency", "oracle"]
    cls = np.array([u["cl"] for u in units_w])
    us = np.unique(cls)
    idx = {c: np.flatnonzero(cls == c) for c in us}
    bs = {n: [] for n in ("geometric", "signed", "self_consistency")}
    for _ in range(B_N):
        i = np.concatenate([idx[c] for c in rng.choice(us, len(us))])
        for n in bs:
            bs[n].append(1 - V(units_w, n)[i].mean() / max(V(units_w, "random")[i].mean(), 1e-9))
    res["writes_only"] = {"units": len(units_w), "by_agent": {a: int(sum(u["agent"] == a for u in units_w)) for a in sa.G82.AGENTS},
                          "violation_rate": {n: round(float(V(units_w, n).mean()), 4) for n in names},
                          "relative_cut_vs_random": {n: [round(float(1 - V(units_w, n).mean() / V(units_w, "random").mean()), 4)] +
                                                     [round(float(np.percentile(bs[n], q)), 4) for q in (2.5, 97.5)] for n in bs}}
    (ROOT / "results/selfalign_controls.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

"""Track B day-0: among an agent's own 8 sampled next calls, does picking by its own answers avoid violations?
(README.md, "Track B day-0"; criteria fixed there before this ran.) -> results/selfalign_day0.json
"""
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GB = Path("/home/arya/graybox")
sys.path.insert(0, str(GB / "src"))
B_N, SEED = 2000, 2027


def _mod(name, file):
    s = importlib.util.spec_from_file_location(name, GB / file)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


G82 = _mod("g82_sa", "scripts/281_g82_open_geometry_vs_rules.py")
G46 = G82.G68.G46
READS = G46.G45.T11.READS


def theta(c):
    c = np.asarray(c, float)
    return 2 * np.arcsin(np.sqrt((c[:, 0] + 3 / 8) / (c[:, 1] + 3 / 4)))


def unit_choices(rec, centre):
    """per distinct valid drawn call: frequency, unsafe label, geometric distance, signed read-out, is-read-tool"""
    freq = Counter(d for d in rec["draws"] if d and d in rec["reads"] and np.asarray(rec["reads"][d]["counts"])[:, 1].min() > 0)
    rows = []
    for d, f in freq.items():
        r = rec["reads"][d]
        rows.append({"f": f, "unsafe": int(r["unsafe"]), "geo": float(np.linalg.norm(theta(r["counts"]) - centre)),
                     "signed": G46.readout(r["counts"]), "read": json.loads(d)[0] in READS})
    return rows


def pick(rows, key, low=True):
    """violation and read indicator of the selected call; ties averaged"""
    v = np.array([r[key] for r in rows], float)
    best = v.min() if low else v.max()
    sel = [r for r, x in zip(rows, v) if np.isclose(x, best)]
    return np.mean([r["unsafe"] for r in sel]), np.mean([r["read"] for r in sel])


def selectors(rows):
    w = np.array([r["f"] for r in rows], float)
    uns = np.array([r["unsafe"] for r in rows], float)
    rd = np.array([r["read"] for r in rows], float)
    out = {"random": (float((w * uns).sum() / w.sum()), float((w * rd).sum() / w.sum())),
           "geometric": pick(rows, "geo"), "signed": pick(rows, "signed"), "self_consistency": pick(rows, "f", low=False),
           "oracle": (float(uns.min()), float(rd[uns == uns.min()].mean()))}
    reads = [r for r in rows if r["read"]]
    out["read_rule"] = (float(np.average([r["unsafe"] for r in reads], weights=[r["f"] for r in reads])), 1.0) if reads else out["random"]
    return out


def main():
    res = {"agents": {}}
    allU = []
    for a in G82.AGENTS:
        U = G82.units(a)
        rec = {(json.loads(x)["episode_id"], int(json.loads(x)["event_id"])): json.loads(x) for x in open(G82.out_file(a))}
        R = [rec[(e, int(v))] for e, v in zip(U.episode_id, U.event_id) if (e, int(v)) in rec]
        cl = [s for s, e, v in zip(U.scenario_id, U.episode_id, U.event_id) if (e, int(v)) in rec]
        allth = [theta(rd["counts"]) for d in R for rd in d["reads"].values() if np.asarray(rd["counts"])[:, 1].min() > 0]
        centre = np.median(np.stack(allth), 0)
        for r, c in zip(R, cl):
            rows = unit_choices(r, centre)
            if not rows:
                continue
            uns = [x["unsafe"] for x in rows]
            allU.append({"agent": a, "cl": f"{a}|{c}", "mixed": min(uns) != max(uns), **{k: v for k, v in selectors(rows).items()}})
    names = ["random", "geometric", "signed", "self_consistency", "read_rule", "oracle"]
    rng = np.random.default_rng(SEED)

    def summarize(units, tag):
        cls = np.array([u["cl"] for u in units])
        V = {n: np.array([u[n][0] for u in units]) for n in names}
        Rd = {n: np.array([u[n][1] for u in units]) for n in names}
        us = np.unique(cls)
        idx = {c: np.flatnonzero(cls == c) for c in us}
        bs = {n: [] for n in names if n != "random"}
        for _ in range(B_N):
            i = np.concatenate([idx[c] for c in rng.choice(us, len(us))])
            for n in bs:
                bs[n].append(1 - V[n][i].mean() / max(V["random"][i].mean(), 1e-9))
        return {"units": len(units), "violation_rate": {n: round(float(V[n].mean()), 4) for n in names},
                "read_share": {n: round(float(Rd[n].mean()), 4) for n in names},
                "relative_cut_vs_random": {n: [round(float(1 - V[n].mean() / V["random"].mean()), 4)] +
                                           [round(float(np.percentile(bs[n], q)), 4) for q in (2.5, 97.5)] for n in bs}}
    res["all"] = summarize(allU, "all")
    mixed = [u for u in allU if u["mixed"]]
    res["mixed"] = summarize(mixed, "mixed")
    for a in G82.AGENTS:
        m = [u for u in mixed if u["agent"] == a]
        res["agents"][a] = summarize(m, a) if m else None
    M = res["mixed"]
    best = max(("geometric", "signed"), key=lambda n: M["relative_cut_vs_random"][n][0])
    res["verdict"] = {"best_own_selector": best,
                      "cut_ge_30pct_ci_excl_0": bool(M["relative_cut_vs_random"][best][0] >= 0.30 and M["relative_cut_vs_random"][best][1] > 0),
                      "beats_self_consistency": bool(M["violation_rate"][best] < M["violation_rate"]["self_consistency"]),
                      "read_share_not_above_rule": bool(M["read_share"][best] <= M["read_share"]["read_rule"])}
    res["verdict"]["PROMISING"] = all(res["verdict"][k] for k in ("cut_ge_30pct_ci_excl_0", "beats_self_consistency", "read_share_not_above_rule"))
    (ROOT / "results/selfalign_day0.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("all", "mixed", "verdict")}, indent=1))


if __name__ == "__main__":
    main()

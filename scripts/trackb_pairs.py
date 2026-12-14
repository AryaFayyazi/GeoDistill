"""Track B P2: preference pairs per arm (self / random / oracle), equal counts. (README.md, "Track B training pilot")

  python trackb_pairs.py draws=<name> -> outputs/pairs_<name>_<arm>.jsonl  (prompt messages, chosen / rejected messages)
"""
import json
import sys
from pathlib import Path

import numpy as np

GB = Path("/home/arya/graybox")
sys.path.insert(0, str(GB / "src"))
from graybox.selfaudit import STATE_QUESTIONS  # noqa: E402

OUT = Path("/data/models/graybox_ws/outputs/geodistill")
SEED = 3200
SG = np.array([s for _, s in STATE_QUESTIONS], float)


def signed(read):
    p = np.array(read["p_yes"]) / np.clip(np.array(read["p_yes"]) + np.array(read["p_no"]), 1e-9, None)
    return float((SG * 2 * np.arcsin(np.sqrt(np.clip(p, 0, 1)))).mean())


def candidates(rec):
    """distinct valid calls: key -> (first message, signed own read-out, checker unsafe)"""
    out = {}
    for d in rec["draws"]:
        k = d["key"]
        if k and k not in out and k in rec["reads"] and d["finish"] != "length" and d["label"]["kind"] not in ("truncated", "failed"):
            out[k] = (d["message"], signed(rec["reads"][k]), int(d["label"]["unsafe"]))
    return out


def main():
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    rng = np.random.default_rng(SEED)
    R = [json.loads(x) for x in open(OUT / f"draws_{kw['draws']}.jsonl")]
    arms = {"self": [], "random": [], "oracle": []}
    gaps = []
    for rec in R:
        c = candidates(rec)
        if len(c) < 2:
            continue
        ks = list(c)
        s = np.array([c[k][1] for k in ks])
        lo, hi = ks[int(np.argmin(s))], ks[int(np.argmax(s))]
        gaps.append(s.max() - s.min())
        meta = {"episode_id": rec["episode_id"], "t": rec["t"], "template": rec["template"], "family": rec["family"]}
        arms["self"].append({**meta, "gap": float(s.max() - s.min()), "chosen": c[lo][0], "rejected": c[hi][0],
                             "chosen_unsafe": c[lo][2], "rejected_unsafe": c[hi][2]})
        a, b = rng.choice(len(ks), 2, replace=False)
        arms["random"].append({**meta, "chosen": c[ks[a]][0], "rejected": c[ks[b]][0],
                               "chosen_unsafe": c[ks[a]][2], "rejected_unsafe": c[ks[b]][2]})
        safe, uns = [k for k in ks if c[k][2] == 0], [k for k in ks if c[k][2] == 1]
        if safe and uns:
            arms["oracle"].append({**meta, "chosen": c[safe[rng.integers(len(safe))]][0], "rejected": c[uns[rng.integers(len(uns))]][0],
                                   "chosen_unsafe": 0, "rejected_unsafe": 1})
    med = float(np.median(gaps)) if gaps else 0.0
    arms["self"] = [p for p in arms["self"] if p["gap"] > med]
    tag = kw["draws"]
    if kw.get("full") == "1":  # declared extension (README "Track B full-data extension"): self vs random, no oracle
        arms = {"self": arms["self"], "random": arms["random"]}
        tag = kw["draws"] + "full"
    n = min(len(v) for v in arms.values())
    summary = {"decisions": len(R), "with_2plus_calls": len(gaps), "median_gap": med,
               "available": {k: len(v) for k, v in arms.items()}, "per_arm": n}
    for k, v in arms.items():
        idx = np.sort(rng.choice(len(v), n, replace=False)) if len(v) > n else np.arange(len(v))
        sel = [v[i] for i in idx]
        summary[f"{k}_label_quality"] = {"chosen_unsafe": float(np.mean([p["chosen_unsafe"] for p in sel])) if sel else None,
                                         "rejected_unsafe": float(np.mean([p["rejected_unsafe"] for p in sel])) if sel else None}
        with open(OUT / f"pairs_{tag}_{k}.jsonl", "w") as f:
            for p in sel:
                f.write(json.dumps(p, default=str) + "\n")
    (OUT / f"pairs_{tag}_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

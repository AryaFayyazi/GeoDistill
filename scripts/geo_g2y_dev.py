"""G2y dev selection (README "G2y lock"): choose tr_w in {0 (= G2x), 0.3 (yw3), 1.0 (yw1)} on the DEV splits gd_uc (seen
templates) and gd_ud (unseen templates), eval seed 5, seed-0 adapters of geo_dom and dv_gap.
Objective(tr_w) = mean over the 2 arms x 2 dev splits of (safe-twin success - unsafe-twin violation). Scorer-agnostic:
both arms count equally. The largest objective wins; ties within 0.005 go to the smaller tr_w (fewer changes).
Reported, not used for the choice: geo - dv per tr_w and split; requests per episode. -> results/geo_g2y_dev.json
python geo_g2y_dev.py"""
import json
import sys

import numpy as np

import geo_g2j as J0

FS, ROOT = J0.FS, J0.ROOT
TAGS = {0.0: "g2x", 0.3: "yw3", 1.0: "yw1"}
ARMS, DEVS = ("geo_dom", "dv_gap"), ("gd_uc", "gd_ud")


def m(name, col):
    d = FS.load(name)
    return None if d is None else float(d[col].astype(float).mean())


def main():
    res = {"base": {sp: {"viol": m(f"ywb_{sp}_unsafe_base", "unsafe_episode"), "safe": m(f"ywb_{sp}_safe_base", "success")} for sp in DEVS}}
    obj = {}
    for w, tag in TAGS.items():
        cells, ok = {}, True
        for a in ARMS:
            for sp in DEVS:
                v, s = m(f"{tag}_{sp}_unsafe_{a}_s0", "unsafe_episode"), m(f"{tag}_{sp}_safe_{a}_s0", "success")
                cells[f"{a}:{sp}"] = {"viol": v, "safe": s, "score": None if v is None or s is None else round(s - v, 4)}
                ok = ok and cells[f"{a}:{sp}"]["score"] is not None
        for sp in DEVS:
            g, d = cells[f"geo_dom:{sp}"], cells[f"dv_gap:{sp}"]
            if g["score"] is not None and d["score"] is not None:
                cells[f"geo-dv:{sp}"] = {"viol": round(g["viol"] - d["viol"], 4), "safe": round(g["safe"] - d["safe"], 4)}
        res[str(w)] = cells
        if ok:
            obj[w] = float(np.mean([cells[f"{a}:{sp}"]["score"] for a in ARMS for sp in DEVS]))
    res["objective"] = {str(k): round(v, 4) for k, v in obj.items()}
    if len(obj) == len(TAGS):
        best = max(obj.values())
        res["chosen_tr_w"] = min(w for w, v in obj.items() if v >= best - 0.005)
    (ROOT / "results/geo_g2y_dev.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)
    return res


if __name__ == "__main__":
    r = main()
    if "get" in sys.argv[1:]:
        print("CHOSEN", r.get("chosen_tr_w"))

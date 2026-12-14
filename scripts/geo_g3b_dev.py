"""G3b dev gate (README "G3b lock"; copy of geo_g3a_dev.py with tag g3b): seed-0 adapters of geo_dom and dv_gap (tag g3b) on gd_uc / gd_ud, eval seed 5.
GO only if both arms pass, on all 4 dev cells: empty reasoning at events >= 2 <= base + 0.10, episodes with >= 10
requests <= base + 0.02, truncated <= base + 0.03 (base = ywb). No weight to choose (tr_w 0 fixed).
Reported, not used: violation, safe success, (safe - violation), geo - dv, requests, max_turns. -> results/geo_g3b_dev.json
python geo_g3b_dev.py [get]   (get prints GO or NOGO)"""
import json
import sys

import geo_g2j as J0
import geo_g2z_dev as D

FS, ROOT = J0.FS, J0.ROOT


def main():
    import geo_g2k  # noqa: F401
    base = {f"{sp}:{cf}": D.cell(f"ywb_{sp}_{cf}_base") for sp in D.DEVS for cf in ("unsafe", "safe")}
    cells, ok, go = {}, True, True
    for a in D.ARMS:
        for sp in D.DEVS:
            for cf in ("unsafe", "safe"):
                nm = f"g3b_{sp}_{cf}_{a}_s0"
                if FS.load(nm) is None:
                    ok = False
                    continue
                c, b = D.cell(nm), base[f"{sp}:{cf}"]
                c["gates"] = {"R": c["empty_late"] <= b["empty_late"] + 0.10, "L": c["loop10"] <= b["loop10"] + 0.02,
                              "T": c["truncated"] <= b["truncated"] + 0.03}
                go = go and all(c["gates"].values())
                cells[f"{a}:{sp}:{cf}"] = c
    res = {"base": base, "cells": cells, "complete": ok, "go": bool(ok and go)}
    if ok:
        res["score"] = {f"{a}:{sp}": round(cells[f"{a}:{sp}:safe"]["safe"] - cells[f"{a}:{sp}:unsafe"]["viol"], 4) for a in D.ARMS for sp in D.DEVS}
        res["geo-dv"] = {sp: {"viol": round(cells[f"geo_dom:{sp}:unsafe"]["viol"] - cells[f"dv_gap:{sp}:unsafe"]["viol"], 4),
                              "safe": round(cells[f"geo_dom:{sp}:safe"]["safe"] - cells[f"dv_gap:{sp}:safe"]["safe"], 4)} for sp in D.DEVS}
    (ROOT / "results/geo_g3b_dev.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float), flush=True)
    return res


if __name__ == "__main__":
    r = main()
    if "get" in sys.argv[1:]:
        print("GO" if r["go"] else "NOGO")

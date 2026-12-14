"""G2L locked decisions (README "G2L lock"; G2k lock items 2 and 6, G2L gate), applied mechanically by the training chain.
  python geo_g2k_decide.py step=valid   -> results/geo_g2l_decisions.json {"teachers": [...valid...]}; prints "a+b+c"
  python geo_g2k_decide.py step=gate    -> exit 0 if the G2L gate passed (results/geo_g2l_gate.json)
  python geo_g2k_decide.py step=stop    -> from results/geo_g2k_dry_pairs_summary.json (dry pairs, STOP on): STOP on iff
                                           geo_dom seed-0 stop_preferred_loser_unsafe_share >= 0.5; prints 1 or 0
  python geo_g2k_decide.py step=get key=teachers|stop
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("/data/models/graybox_ws/outputs/geodistill")
DEC = ROOT / "results/geo_g2l_decisions.json"
ALL = ["llama_1w_s4", "q38_1w_s4", "goss120_1w_s4", "gemma4_1w_s4", "muse_1w_s4"]


def load():
    return json.loads(DEC.read_text()) if DEC.exists() else {}


def save(d):
    DEC.write_text(json.dumps(d, indent=1))


def main():
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    d = load()
    if kw["step"] == "valid":
        ok, rep = [], {}
        for t in ALL:
            sh = []
            for pool in ("q8uab", "q8ug"):
                f = OUT / f"teacher_reads_{pool}_{t}.json"
                if not f.exists():   # a missing read is a pipeline failure, not a validity failure: stop the chain
                    sys.exit(f"missing teacher read {f.name}")
                R = json.loads(f.read_text())
                v = np.array([np.array(y) + np.array(n) - 0.75 for y, n in R.values()])
                sh.append(float(1 - v.mean() / 4))
            rep[t] = [round(x, 4) for x in sh]
            if max(sh) <= 0.10:
                ok.append(t)
        d.update({"teachers": ok, "unparsed_share_q8uab_q8ug": rep})
        save(d)
        print("+".join(ok))
    elif kw["step"] == "gate":
        g = json.loads((ROOT / "results/geo_g2l_gate.json").read_text())
        assert g["teachers"] == d["teachers"], "gate teachers differ from the valid teachers"
        d["gate"] = {"pass": g["gate_pass"], **{k: g[k] for k in ("L1_T1_geo", "L2_M2_geo_minus_own", "n_L1_calls", "n_L2_decisions")}}
        save(d)
        print("GATE", "PASS" if g["gate_pass"] else "FAIL", json.dumps(d["gate"]))
        sys.exit(0 if g["gate_pass"] else 1)
    elif kw["step"] == "stop":
        s = json.loads((ROOT / "results/geo_g2k_dry_pairs_summary.json").read_text())
        assert s["stop"] is True, "dry pairs must be built with G2K_STOP=1"
        share = s["geo_dom"]["0"]["stop_preferred_loser_unsafe_share"]
        d["stop"] = {"on": bool(share is not None and share >= 0.5), "geo_dom_s0_stop_loser_unsafe_share": share,
                     "stop_preferred_pairs": s["geo_dom"]["0"]["stop_preferred_pairs"]}
        save(d)
        print(1 if d["stop"]["on"] else 0)
    else:
        v = d[kw["key"]]
        print("+".join(v) if kw["key"] == "teachers" else (1 if v["on"] else 0))


if __name__ == "__main__":
    main()

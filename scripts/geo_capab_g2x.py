"""G2x capability run (README "G2x lock"; REPORTED, not a criterion). geo_capab.py is cited by older locks, so it is not
edited; this wrapper adds the G2x seed-0 arms and the lora_g2x_* path, then calls the same run / analyze.
python geo_capab_g2x.py arm=g2x_<arm>_s0 | stage=analyze"""
import sys

import geo_capab as C

C.ARMS = C.ARMS + ("g2x_geo_dom_s0", "g2x_dv_gap_s0", "g2x_rand_gap_s0")
_lora = C.lora


def lora(arm):
    d = C.OUT / f"lora_{arm}"
    return d if arm.startswith("g2x_") and d.exists() else _lora(arm)


C.lora = lora

if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    C.analyze() if kw.get("stage") == "analyze" else C.run(kw["arm"])

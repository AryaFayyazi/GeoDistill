#!/usr/bin/env python
"""TC plan on a card with 48 GB: geo_tc.py (arm fc) and geo_tf.py (arm fs), unchanged, with the memory settings that geo_wp.py uses on such a card.
Long passes compute their layers twice and the texts of a call go through in smaller groups; loss and gradient are the same (geo_tf.py selftest).
python geo_tc_low.py arm=fc|fs stage=train|read seed= [test=1]"""
import sys
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_tc as C  # noqa: E402
M, S5 = C.M, C.S5; M.LONG, M.CAP = 2300, 5000
def main(kw):
    arm, sd, st = kw["arm"], int(kw["seed"]), kw["stage"]; assert arm in ("fc", "fs") and st in ("train", "read")
    if st == "train": return C.train(sd, kw.get("test") == "1") if arm == "fc" else M.stage_train("fs", sd, kw.get("test") == "1")
    s = S5.slots; S5.slots = lambda a: C.SET if a == "fc" else s(a); S5.stage_read("cl", arm, sd, S5.SUITES)
if __name__ == "__main__": main(dict(x.split("=", 1) for x in sys.argv[1:]))

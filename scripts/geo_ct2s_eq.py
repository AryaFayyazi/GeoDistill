# CT2 gates and test under the equal read-out rule (README "Equal read-out rule"). Wrapper: geo_ct2s.py is not edited.
# Only cfg() changes: the GeoOPD arm (gs) is no longer fixed to "own slots"; it takes its best development read-out, like every rival.
import sys, geo_ct2s as C, geo_eqro as E
def cfg(seeds):
    F = C.fin(); out = C.RES / f"geo_ct2_cfg_s{''.join(map(str, seeds))}.json"; F.stage_config([C.TT], [list(C.ARMS)], seeds, "four", out); return F, E.apply(F, out)
C.cfg = cfg
if __name__ == "__main__":
    a = sys.argv[1]
    if a == "gate1": C.gate([0], .01)
    elif a == "gate2": C.gate([0, 1, 2], 0.0)
    elif a == "test": C.stage_test()
    else: raise SystemExit("use geo_ct2s.py for " + a)

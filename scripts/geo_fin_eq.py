# Final-test config under the equal read-out rule (README "Equal read-out rule"). Wrapper: geo_fin.py is not edited.
# usage: geo_fin_eq.py teachers=gm,qw,cl arms=<arms of gm>/<arms of qw>/<arms of cl> seeds=0,1,2 out=<cfg.json>
import sys, geo_fin as F, geo_eqro as E
kw = dict(x.split("=", 1) for x in sys.argv[1:]); T = kw["teachers"].split(","); AR = [a.split(",") for a in kw["arms"].split("/")]; S = [int(s) for s in kw["seeds"].split(",")]
F.stage_config(T, AR, S, "three", kw["out"]); c = E.apply(F, kw["out"])
for t in T:
    if "g5" in AR[T.index(t)]: assert c["readout"][f"{t}_g5"] == "three", (t, c["readout"][f"{t}_g5"])  # the rule must give the open teachers their locked read-out (GO_R)
print("FIN EQ CONFIG", c["readout"], flush=True)

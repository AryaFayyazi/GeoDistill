"""LF2 early stop (README "LF2 lock"): after nogate and hold2 unsafe cells only. Stop (exit 3) if hold2 raises
evidence-seen among episodes that reach a holdable call by < 0.10 on BOTH splits."""
import sys
sys.argv = ["x"]
import importlib.util, json, types  # noqa
src = open("/home/arya/geodistill/scripts/geo_lf2_sim.py").read().split("POOL = {}")[0]
ns = {}
exec(compile(src, "sim_head", "exec"), ns)
ok = []
for sp, al in ns["L2"].AL2.items():
    a, b = ns["obs"](al, "unsafe", "nogate"), ns["obs"](al, "unsafe", "base")
    d = b.seen[b.reach].mean() - a.seen[a.reach].mean()
    print("GATE1", sp, "reach", round(a.reach.mean(), 3), round(b.reach.mean(), 3), "seen|reach", round(a.seen[a.reach].mean(), 3), round(b.seen[b.reach].mean(), 3),
          "viol", round(a.viol.mean(), 3), round(b.viol.mean(), 3), "diff", round(d, 3), flush=True)
    ok.append(d >= 0.10)
sys.exit(0 if any(ok) else 3)

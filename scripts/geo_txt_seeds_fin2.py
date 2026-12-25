#!/usr/bin/env python
"""Seeds 1 and 2 of the text baselines, and their written-answer reads for the final test (README "FIN design, change 3"). The code of geo_s5d.py and geo_s5g.py is used unchanged except: the seed number in the file names and in the trainer,
and the settings (SODA: lr, calls; GAD: lr, round) are those that seed 0 selected. No new search.
COPY of geo_txt_seeds_fin.py with the data of geo_fin2.py; that file: COPY of geo_txt_seeds.py 3b6c3f473794876a with one change, in "finalvr": the item table of geo_s5b.py (I) is filled with the final test items. The original left the development items there and stopped with a KeyError.
python geo_txt_seeds.py seed=1 stage=sft|dpo tt= | gad tt= | read|readvr tt= arm= | finalvr tt= arm= | _step ..."""
import json, re, subprocess, sys, types
from pathlib import Path
sys.path.insert(0, "/home/arya/geodistill/scripts")
H = Path(__file__).resolve().parent
def load(name, seed, rep=()):
    src = (H / f"{name}.py").read_text(); a, n = re.subn(r"_s0(?=[\"_])", f"_s{seed}", src); assert n, name; assert a.count("SEED = 0") == 1; a = a.replace("SEED = 0", f"SEED = {seed}")
    for x, y in rep: assert a.count(x) == 1, (name, x, a.count(x)); a = a.replace(x, y)
    m = types.ModuleType(name); m.__file__ = str(H / f"{name}.py"); sys.modules[name] = m; exec(compile(a, name + f"_seed{seed}", "exec"), m.__dict__); return m
def main(kw):
    import torch
    s, st, tt = int(kw["seed"]), kw["stage"], kw["tt"]; D = load("geo_s5d", s); torch.manual_seed(9000 + s)
    if s == 0: assert st == "finalvr", "seed 0 belongs to geo_s5d.py and geo_s5g.py"
    lg = lambda a: D.S5.folder(tt, a) / f"g3c_geo_s{s}_log.json"; sel = lambda a: json.loads((D.S5.folder(tt, a) / "select.json").read_text())  # noqa: E731
    if st == "sft": return print("exists", lg("seqkd4")) if lg("seqkd4").exists() else D.stage_sft(tt)
    if st == "dpo":
        if lg("soda4").exists(): return print("exists", lg("soda4"))
        c = sel("soda4"); D.stage_dpo(tt, c["lr"], c["n"]); return D.link(D.S5.folder(tt, "soda4"), D.dtag(c["lr"], c["n"]))
    if st == "read": return D.S5.stage_read(tt, kw["arm"], s, D.S5.SUITES)
    if st == "readvr": return D.stage_readvr(tt, kw["arm"])
    if st == "finalvr":
        import geo_fin2 as F; S5 = D.S5; assert F.S5 is S5; S5.tsb_items = F.fin_items; S5.suite_items = lambda su: F.fe()[0] if su == "fg" else [("", "", "tsb:" + x["tid"], 0, x["name"], x["args"]) for x in F.fin_items()]; S5.SUITES = ("fg", "ext"); I_ = {"tsb:" + x["tid"]: x for x in F.fin_items()}; assert len(I_) == len(F.fin_items()); D.Z.I.clear(); D.Z.I.update(I_); return D.stage_readvr(tt, kw["arm"])
    if st in ("gad", "_step"):
        A = load("geo_s5g", s, [('S5.folder(tt, "gad4") / ("smoke" if TEST else ".")', f'S5.folder(tt, "gad4") / "seed{s}"'), ("seed=1000 + r", f"seed=1000 + r + {100 * s}")]); assert A.Q is D
        if st == "_step": return A.step(kw["name"], tt, float(kw["lr"]), int(kw["r"]))
        if lg("gad4").exists(): return print("exists", lg("gad4"))
        c = sel("gad4"); lr, R = c["lr"], c["round"]; run = lambda n, r: subprocess.run([sys.executable, str(H / "geo_txt_seeds.py"), f"seed={s}", "stage=_step", f"name={n}", f"tt={tt}", f"lr={lr}", f"r={r}"], check=True)  # noqa: E731
        run("_roll", -1); run("_disc", -1)
        for r in range(R): run("_roll", r); (run("_disc", r - 1) if r else None); run("_rew", r); run("_grpo", r)
        d = D.S5.folder(tt, "gad4"); g = A.gen_dir(tt, lr, R); assert (g / "adapter_config.json").exists(); (d / f"lora_g3c_geo_s{s}").symlink_to(g.relative_to(d)); lg("gad4").write_text(json.dumps({"log": [], "kept_epoch": R, "lr": lr})); return print("GAD SEED DONE", tt, s, flush=True)
    raise SystemExit("unknown stage " + st)
if __name__ == "__main__": main(dict(x.split("=", 1) for x in sys.argv[1:]))

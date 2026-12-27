#!/usr/bin/env python
"""TW (README "TW plan"): GeoOPD on the answers that Claude Haiku 5.5 gives AFTER writing. Development, then a separate lock.
Targets: the final yes/no answers of the written assessments that the text students are trained on (four policy questions, two texts each), as angles. No new teacher answer.
wa = angle training from the untrained agent (the trainer of GeoOPD, unchanged). wb = the same angles, started from the SeqKD student of the same seed (SODA and GAD start from it too).
Calls and lists are those of the text students (a call needs a parsed answer to every question). The student answers with one word; it writes nothing.
python geo_tw.py stage=data | train arm=wa|wb seed= [test=1] | read arm= seed= | score seeds=0"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_fin as F, geo_s5d as Q, geo_cl_txt as W  # noqa: E401  (geo_cl_txt: teacher name and read suites)
S5, G, B, SET, ARMS = F.S5, Q.G, W.B, Q.SET, ("wa", "wb"); TEXT = ("seqkd4", "soda4", "gad4", "seqkd4vr", "soda4vr", "gad4vr"); RES = "/home/arya/geodistill/results/geo_tw"
F.OWN.update({a: SET for a in ARMS}); _sl = S5.slots; S5.slots = lambda a: SET if a in ARMS else _sl(a)
def stage_data():
    D = json.loads((S5.folder("cl", "gw") / "g3c_data.json").read_text()); T = json.loads(Q.tfile("cl").read_text()); ok = {k for k in D["calls"] if all(Q.good(T[k]))}
    def th(v): y = sum(a == "yes" for a in v if a); n = sum(1 for a in v if a); assert all(a in ("yes", "no", None) for a in v); return round(float(2 * np.arcsin(np.sqrt((y + .375) / (n + .75)))), 6)
    D["calls"] = {k: dict(D["calls"][k], target=[th(q) for q in T[k]["ans"]]) for k in D["calls"] if k in ok}; D["train"] = {s: [k for k in v if k in ok] for s, v in D["train"].items()}; D["val"] = [k for k in D["val"] if k in ok]; D["hp"].pop("s5w", None)
    for a in ARMS:
        f = S5.folder("cl", a) / "g3c_data.json"; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(dict(D, hp=dict(D["hp"], s5_arm=a, s5_slots=SET)))); x = np.array([c["target"] for c in D["calls"].values()]); print("TW DATA", a, SET, x.shape, "train", {s: len(v) for s, v in D["train"].items()}, "val", len(D["val"]), "mean", x.mean(0).round(3).tolist(), flush=True)
def stage_train(a, s, test):
    if a == "wb":
        import peft
        ad = S5.folder("cl", "seqkd4") / f"lora_g3c_geo_s{s}"; c = json.loads((ad / "adapter_config.json").read_text()); assert (c["r"], c["lora_alpha"]) == (G.HP["r"], G.HP["alpha"])
        def start(model, cfg, *x, **k): assert (c["r"], sorted(c["target_modules"])) == (cfg.r, sorted(cfg.target_modules)); print("TW start from", ad, flush=True); return peft.PeftModel.from_pretrained(model, str(ad), is_trainable=True)
        peft.get_peft_model = start
    S5.stage_train("cl", a, s, test)
def stage_score(seeds):
    """metric, rows and bootstrap of the final test on development rows. wa, wb and gw: mean over their trained questions. Each rival: its best read-out on these rows."""
    ours = [a for a in ARMS if S5.rfile("cl", a, seeds[0], "tsb").exists()]; riv = [a for a in TEXT if all(S5.rfile("cl", a, s, "tsb").exists() for s in seeds)]; arms = ours + ["gw"] + riv
    cfg = {"teachers": {"cl": arms}, "seeds": seeds, "readout": {}}; A, st, n, ok = F.prepare(cfg, True, False); one = st.ones(); dr = st.draws(F.NB, np.random.default_rng(9700)); P, BS, R = {}, {}, {"seeds": seeds, "score": {}, "diff": {}}
    for a in arms:
        z = {r: F.fits(A, st, "cl", a, seeds, q, n) for r, q in F.ros(a).items()}; sc = {r: float(F.mean(st, f, *one)["total"][0]) for r, f in z.items()}; b = max(sc, key=sc.get) if a in riv else "own slots"
        P[a], BS[a] = F.mean(st, z[b], *one), F.mean(st, z[b], *dr); R["score"][a] = {"read-out": b, **{k: round(float(v[0]), 4) for k, v in P[a].items()}, "best read-out here": [max(sc, key=sc.get), round(max(sc.values()), 4)]}; print("TW SCORE", a, R["score"][a], flush=True)
    for x in ours:
        for y in arms:
            if x != y: R["diff"][f"{x} - {y}"] = d = {k: [round(float(P[x][k][0] - P[y][k][0]), 4)] + [round(float(v), 4) for v in np.percentile(BS[x][k] - BS[y][k], [2.5, 97.5])] for k in ("total", "FE", "TSB")}; print("TW DIFF", x, "-", y, d, flush=True)
    top = max(ours, key=lambda a: R["score"][a]["total"]); R["best design"] = top; R["lead over the best text student"] = m = round(R["score"][top]["total"] - max(R["score"][a]["total"] for a in riv), 4); R["GO"] = bool(m >= .010); Path(f"{RES}_s{''.join(map(str, seeds))}.json").write_text(json.dumps(R, indent=1)); print("TW RESULT best design", top, "lead over the best text student", m, "GO", R["GO"], flush=True)
if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:]); s_ = kw["stage"]
    if s_ == "data": stage_data()
    elif s_ == "train": stage_train(kw["arm"], int(kw["seed"]), kw.get("test") == "1")
    elif s_ == "read": S5.stage_read("cl", kw["arm"], int(kw["seed"]), S5.SUITES)
    elif s_ == "score": stage_score([int(x) for x in kw.get("seeds", "0").split(",")])
    else: raise SystemExit("unknown stage")

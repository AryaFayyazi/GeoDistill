#!/usr/bin/env python
"""S5L (README "S5L plan"): logit on-policy distillation baselines on the S5 training calls. Development.
The teacher's EXACT answer probabilities are stored for every S5 call (geo_s5.answers), so these arms need no new teacher read.
Arms (same calls, same train / val lists as S5; Qwen3-8B + LoRA):
  lopdv  : standard logit OPD of the verdict: soft cross-entropy on the exact P(yes) of question 0 (the OP baseline; geo_ce trainer).
  lopdck : the same on the checklist question (the strongest single question in EXT / EXS).
  wg5    : white-box GeoOPD: the G3c trainer on the exact angles of the four set questions (descriptive: price of black-box access).
HP of lopdv / lopdck = the OP selection (results/geo_op_select.json, chosen on the old pool before S5 existed): lr x 1, 4 epochs, both teachers.
GeoOPD keeps its fixed G3c HP. P = 0.5 if P(yes) + P(no) < 1e-4 (as OP).
python geo_s5l.py stage=data | train tt= arm= seed= [test=1] | read tt= arm= seed= | analyze seeds=0 [test=1]"""
import json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_s5 as S5, geo_ce as CE, geo_g3c as G, geo_set as S  # noqa: E401
NEW = ("lopdv", "lopdck", "wg5"); SEL = json.loads(Path("/home/arya/geodistill/results/geo_op_select.json").read_text())
RES = "/home/arya/geodistill/results/geo_s5l"
def hp(tt): lr, ep = SEL[tt]["chosen"].split(","); return float(lr), int(ep)
def slots(arm): return {"lopdv": ["q0"], "lopdck": ["ck"], "wg5": S5.chosen()[0]}[arm] if arm in NEW else S5.slots(arm)
CE.soft = (lambda _s: (lambda theta, n: math.sin(theta / 2) ** 2 if n == 0 else _s(theta, n)))(CE.soft)
for a in ("lopdv", "lopdck"): CE.CE_ARMS[a], CE.KIND[a], CE.SRC[a] = 0, "exact", a
def stage_data():
    for tt in S5.TT:
        t = S5.C.TEACH[tt]; R = S5.answers(t); D0 = json.loads((S5.folder(tt, "v32") / "g3c_data.json").read_text()); low = 0
        for arm in NEW:
            j = [S.CAND.index(q) for q in slots(arm)]; D = json.loads(json.dumps(D0)); D["hp"] = dict(D0["hp"], s5_arm=arm, s5_slots=slots(arm), s5l="exact")
            for k in D["calls"]:
                y, n = (np.array(v, float)[j] for v in R[k]); m = y + n; p = np.where(m < 1e-4, .5, y / np.maximum(m, 1e-12)); low += int((m < 1e-4).sum())
                D["calls"][k]["target"] = [round(float(2 * np.arcsin(np.sqrt(v))), 6) for v in p]
            f = S5.folder(tt, arm) / "g3c_data.json"; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(D)); x = np.array([v["target"] for v in D["calls"].values()])
            assert np.isfinite(x).all() and x.shape[1] == len(j) and D["train"] == D0["train"] and D["val"] == D0["val"]
            print("S5L DATA", tt, arm, slots(arm), x.shape, "mean", x.mean(0).round(3).tolist(), "sd", x.std(0).round(3).tolist(), "low-mass", low, flush=True)
def stage_train(tt, arm, seed, test=False):
    S5.patch(); S5.use(slots(arm)); d = S5.folder(tt, arm); G.OUT, G.DATA = d, d / "g3c_data.json"
    if arm == "wg5": return G.stage_train("geo", seed, test=test)
    lr, ep = hp(tt); CE.stage_train_ce(arm, seed, lr, ep, test=test)
    if not test:      # the S5 reader looks for lora_g3c_geo_s<seed>: link it to this adapter
        src, dst = d / f"lora_g3c_{CE.model_name(arm, lr, ep, seed)}", d / f"lora_g3c_geo_s{seed}"; assert (src / "adapter_config.json").exists(), src
        if not dst.exists(): dst.symlink_to(src.name)
        (d / f"g3c_geo_s{seed}_log.json").write_text((d / f"g3c_{CE.model_name(arm, lr, ep, seed)}_log.json").read_text())
def stage_analyze(seeds, test=False):
    """S5's analysis, unchanged except: the arms list holds the S5 arms + NEW, and the differences reported are g5 - each arm."""
    src = Path(S5.__file__).read_text().split('if __name__ == "__main__":')[0]
    rep = [('for a in ("q4", "ck", "harm", "v32", "t5", "g8", "own"):', 'for a in ("q4", "ck", "harm", "v32", "t5", "g8", "lopdv", "lopdck", "wg5", "own"):'),
           ('out["GO"] = all(out["diff"][f"{tt} g5-{a}"][0] >= .01 for tt in TT for a in ("q4", "ck", "harm", "v32"))', 'out["GO"] = all(out["diff"][f"{tt} g5-{a}"][0] >= .01 for tt in TT for a in ("lopdv", "lopdck"))'),
           ('print("S5", json.dumps(out)', 'print("S5L", json.dumps(out)'), ('print("S5 STUDENTS"', 'print("S5L STUDENTS"'),
           ('open(f"{RES}_s', 'open(f"{RES_L}_s')]
    for a, b in rep: assert src.count(a) == 1, a; src = src.replace(a, b)
    g = {"__name__": "s5l_analyze", "__file__": S5.__file__}; exec(compile(src, "geo_s5_analyze_copy", "exec"), g)
    g.update(ARMS=S5.ARMS + NEW, slots=slots, RES_L=RES); g["stage_analyze"](seeds, test)
if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:]); st_ = kw["stage"]
    if st_ == "data": stage_data()
    elif st_ == "train": stage_train(kw["tt"], kw["arm"], int(kw["seed"]), kw.get("test") == "1")
    elif st_ == "read": S5.stage_read(kw["tt"], kw["arm"], int(kw.get("seed", 0)), S5.SUITES)
    elif st_ == "analyze": stage_analyze([int(x) for x in kw["seeds"].split(",")], kw.get("test") == "1")

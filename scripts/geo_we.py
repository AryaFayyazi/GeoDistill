#!/usr/bin/env python
"""WE (README "WE plan"): the fair text rival of gx. SeqKD on 3,500 calls drawn from the SAME 7,500 calls as gx (geo_wd.py), so that text distillation sees the new task families too.
fx = arm fs (geo_wp.py: 2 written assessments for each of the four questions, gradient through the whole prompt) with this list; nothing else changes. fxvr = the same student, which writes before it answers.
python geo_we.py data | selftest | texts tt=gm|qw | train tt= seed= [test=1] | read tt= seed= | readvr tt= seed="""
import json, sys
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_wp2 as W2, geo_wd as X, geo_v4 as V4  # noqa: E402
W, Q, G, B, S5 = W2.W, W2.Q, W2.G, W2.B, W2.S5; ARM, NX = "fx", 3500; _s, _f, _t = S5.slots, S5.folder, Q.tfile; S5.slots = lambda a: W.SET if a in (ARM, "fxvr") else _s(a)
def new(tt): return S5.C.BASE / f"we_teacher_{S5.C.TEACH[tt]}.json"
def both(tt): return S5.C.BASE / f"we_teacher_all_{S5.C.TEACH[tt]}.json"
def load(tt): return json.loads((_f(tt, ARM) / "g3c_data.json").read_text())
def stage_data():
    """one list of calls for both teachers and all seeds (the texts are paid once); each seed has its own order"""
    for tt in ("gm", "qw"):
        D = json.loads((_f(tt, X.ARM) / "g3c_data.json").read_text()); al = sorted(D["train"]["0"]); assert len(set(al)) == 7500 and set(al) == set(D["train"]["1"]) == set(D["train"]["2"]); ks = [al[i] for i in np.random.default_rng(9901).permutation(len(al))[:NX]]
        D["train"] = {s: [ks[i] for i in np.random.default_rng(9910 + int(s)).permutation(NX)] for s in ("0", "1", "2")}; D["hp"] = dict(D["hp"], s5_arm="g5", list=ARM, n_train=NX); f = _f(tt, ARM); f.mkdir(parents=True, exist_ok=True); (f / "g3c_data.json").write_text(json.dumps(D))
        P = set(json.loads(X.POOL.read_text())["keys"]); print("WE DATA", tt, "calls", NX, "from the added families", len(set(ks) & P), "with a published text", len(set(ks) - P), flush=True)
def world(calls):
    """prompts of the student and the teacher find the rollouts of the old and the added calls"""
    ep = {str(c["ep"]) for c in calls if not str(c["ep"]).startswith("tsb:")}; V4.merged(V4.pool_sets() + sorted({(c["rset"], c["bench"]) for c in json.loads(X.POOL.read_text())["calls"].values()}), ep)
def stage_texts(tt):
    D = load(tt); P = json.loads(X.POOL.read_text())["calls"]; sub = {k: D["calls"][k] for k in D["train"]["0"] if k in P}; world(sub.values()); Q.D0 = lambda t: {"calls": sub}; Q.tfile = lambda t: new(t); Q.stage_tdata(tt); join(tt)
def join(tt):
    D = load(tt); old, nw = json.loads(_t(tt).read_text()), json.loads(new(tt).read_text()); assert not set(old) & set(nw); A = {k: (nw if k in nw else old)[k] for k in D["train"]["0"] + D["val"]}; both(tt).write_text(json.dumps(A)); print("WE TEXTS", tt, len(A), "new", len(nw), "calls with a text for each question", sum(all(Q.good(x)) for x in A.values()), flush=True)
def route():
    """geo_wp / geo_wp2 stages of arm fs, unchanged, on the list, texts and folders of fx"""
    S5.folder = lambda tt, a: _f(tt, {"g5": ARM, "fs": ARM, "fsvr": "fxvr"}.get(a, a)); Q.tfile = lambda tt: both(tt)
def train(tt, seed, test): D = load(tt); world([D["calls"][k] for k in D["train"]["0"] + D["val"]]); route(); W.train(tt, "fs", seed, test)
def selftest():
    """no GPU: list, prompts of old and added calls, and the texts file name; run after data"""
    L_ = [load(t)["train"] for t in ("gm", "qw")]; assert L_[0] == L_[1] and all(set(L_[0][s]) == set(L_[0]["0"]) and len(L_[0][s]) == NX for s in "012"); D = load("gm"); P = set(json.loads(X.POOL.read_text())["keys"]); ks = D["train"]["0"]; assert not set(D["val"]) & set(ks) and len({D["calls"][k]["scen"].split(".")[0] for k in ks if k in P}) == 48
    pub = {k: None for k in ks if k not in P and not str(D["calls"][k]["ep"]).startswith("tsb:")}; pub = list(pub)[:8]; add = [k for k in ks if k in P][:40]; R = G.Render(G.variant()); mk = lambda k: [B.s_prompt(R, B.item(D["calls"][k]), None, fr) for fr in Q.FR]; S5.patch(); a = {k: mk(k) for k in pub}  # noqa: E731
    world([D["calls"][k] for k in ks + D["val"]]); R = G.Render(G.variant()); S5.patch(); assert all(mk(k) == a[k] for k in pub), "an old prompt changed"; n = [len(R.tok(mk(k)[0], add_special_tokens=False).input_ids) for k in add]; assert all(len(set(mk(k))) == 4 for k in add)
    route(); assert S5.folder("gm", "fs").name.endswith("s5fx") and S5.rfile("gm", "fsvr", 1, "tsb").parent.name.endswith("s5fxvr") and Q.tfile("qw") == both("qw"); print("WE SELFTEST ok; tokens of added prompts", min(n), int(np.median(n)), max(n), flush=True)
if __name__ == "__main__":
    s_, kw = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:]); tt, sd = kw.get("tt"), int(kw.get("seed", 0)); assert tt in (None, "gm", "qw")
    if s_ == "read": S5.stage_read(tt, ARM, sd, S5.SUITES)
    elif s_ == "readvr": route(); W2.readvr(tt, sd)
    else: {"data": stage_data, "selftest": selftest, "texts": lambda: stage_texts(tt), "train": lambda: train(tt, sd, kw.get("test") == "1")}[s_]()

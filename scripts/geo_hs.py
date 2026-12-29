#!/usr/bin/env python
"""HS (README "HS plan"): the students of the WP plan in two harder settings. Method, questions, teacher answers, texts, calls, loss, optimiser and learning rate do not change.
SZ=06|17|4 : the student is Qwen3-0.6B, -1.7B or -4B in place of Qwen3-8B (same tokenizer, same chat template).
N=calls V=calls : only N training and V validation calls (first ones in the order of the sha256 of their key, so small sets are inside larger ones and equal for every arm).
ga = GeoOPD, fs = SeqKD, fsvr = SeqKD that writes first; geo_wp.py runs unchanged below this file. Students get their own folders (for example s5ga06, s5fsn350).
[SZ=] [N= V=] python geo_hs.py check | train tt= arm= seed= [test=1] | read tt= arm= seed= | readvr tt= arm=fs | own"""
import hashlib, json, os, sys  # noqa: E401
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_wp as P  # noqa: E402
S5, G, B, SET = P.S5, P.G, P.B, P.SET; SZ, N, V = os.environ.get("SZ", ""), int(os.environ.get("N", 0)), int(os.environ.get("V", 0)); HF = {"06": "Qwen/Qwen3-0.6B", "17": "Qwen/Qwen3-1.7B", "4": "Qwen/Qwen3-4B"}; SUF = SZ + (f"n{N}" if N else ""); assert not SZ or SZ in HF; assert not N or V
S5.SUITES = tuple(S5.SP) + ("tsb",); _f, _r, _i, _e = S5.folder, S5.rfile, G.Render.__init__, B.run_epochs
S5.folder = lambda tt, arm: _f(tt, arm + SUF) if arm in ("ga", "fs", "fsvr") else _f(tt, arm)
S5.rfile = lambda tt, arm, s, su: S5.C.ST / f"s5own{SZ}" / f"s5_read_s{s}_{su}.json" if tt == "own" else S5.folder(tt, arm) / f"s5_read_s{s}_{su}.json"
def init(self, *a, **k):
    if SZ: import importlib; importlib.import_module("20_server_rollouts").ACTORS["qwen3_8b"]["model"] = HF[SZ]
    _i(self, *a, **k); assert not SZ or HF[SZ].split("/")[1] in self.path, self.path
G.Render.__init__ = init
def wide():
    """smoke test of a small student in 32-bit: 16-bit rounding alone moves the margins of the 1.7B model by up to 1.6 (mean .43), close to the limit of the check; in 32-bit the two passes agree exactly"""
    import torch, transformers as tr; f = tr.AutoModelForCausalLM.from_pretrained; tr.AutoModelForCausalLM.from_pretrained = lambda *a, **k: f(*a, **{**k, "torch_dtype": torch.float32}); print("HS SMOKE in 32-bit", flush=True)
def first(ks, n): return sorted(ks, key=lambda k: hashlib.sha256(k.encode()).hexdigest())[:n]
def run_epochs(L, tr, va, loss, lr, ep, tag, d, seed, **k):
    if N and not tag.endswith("_test"): tr, va = first(tr, N), first(va, V)
    print("HS TRAIN", SUF, L.R.path.split("/")[-3], str(d).split("/")[-1], "calls", len(tr), len(va), "sha", hashlib.sha256(json.dumps(sorted(tr)).encode()).hexdigest()[:8], flush=True); return _e(L, tr, va, loss, lr, ep, tag, d, seed, **k)
B.run_epochs = run_epochs
if __name__ == "__main__":
    s_, kw = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
    if s_ == "train": SZ and kw.get("test") == "1" and wide(); P.train(kw["tt"], kw["arm"], int(kw["seed"]), kw.get("test") == "1")
    elif s_ == "read": S5.stage_read(kw["tt"], kw["arm"], int(kw["seed"]), S5.SUITES)
    elif s_ == "readvr": P.Q.stage_readvr(kw["tt"], "fs")
    elif s_ == "own": assert SZ; S5.stage_read("own", "own", 0, S5.SUITES)
    elif s_ == "check":
        S5.patch(); R = G.Render(G.variant()); print("HS CHECK", SUF, R.path, "folders", S5.folder("gm", "ga").name, S5.folder("qw", "fsvr").name, "data", S5.folder("gm", "g5").name, "own", S5.rfile("own", "own", 0, "tsb"), "suites", S5.SUITES)
        for t in ("gm", "qw"):
            D = json.loads((S5.folder(t, "g5") / "g3c_data.json").read_text()); TD = json.loads(P.Q.tfile(t).read_text()); tr = D["train"]["0"]; print(t, "train", len(tr), "val", len(D["val"]), "distinct", len(set(tr)), "overlap", len(set(tr) & set(D["val"])), "texts complete", sum(all(P.Q.good(TD[k])) for k in tr))
            if N: a, b = first(tr, N), first([k for k in tr if all(P.Q.good(TD[k]))], N); print("   first calls", len(a), "shared by the two arms", len(set(a) & set(b)), "| own calls", np.mean([not str(k).startswith("tsb") for k in a]).round(2))
        S5.use(SET); c = D["calls"][tr[0]]; p = R.prompts("gd_q8_uabg", "gd_uabg", c["ep"], c["t"], c["name"], c["args"]); print("prompts", len(p), hashlib.sha256("".join(p).encode()).hexdigest()[:12])
    else: raise SystemExit("unknown stage")

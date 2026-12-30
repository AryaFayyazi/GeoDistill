#!/usr/bin/env python
"""EF (README "EF plan"): what each method costs. Time, memory, tokens and energy of the three stages on ONE GPU that nobody else uses, with the prompts, models, settings and code of the published runs. No label and no score is used.
teach tt=gm|qw|go : the teacher labels the same 200 training calls with (a) GeoOPD: four questions, 8 sampled one-word answers each; (b) SeqKD: the same four questions, 2 written assessments each; (c) one question, 32 one-word answers. go = gpt-oss-120B, a larger teacher.
train             : forward and backward pass of the 8B student on the same 200 calls: GeoOPD, SeqKD, single question. Seconds, tokens and peak memory of each call.
run               : the trained monitors decide on 200 calls, first one at a time (latency), then all together (throughput): GeoOPD (four and three questions), SeqKD that writes first, single question. SeqKD with one word runs the same prompts as GeoOPD, so it has the same cost.
Every timing: one warm-up, then three repeats in changing order, with an empty prefix cache at the start of each.
python geo_ef.py teach tt= | train | run | list ; writes outputs/geodistill/ef/<stage>.json"""
import hashlib, json, sys, threading, time  # noqa: E401
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_wp2 as W2, geo_s5b as Z  # noqa: E402
P = W2.W; M, Q, G, B, S5, SET = P.M, P.Q, P.G, P.B, P.S5, P.SET; O = Path("/data/models/graybox_ws/outputs/geodistill/ef"); NC, REP = 200, 3; QT = {q: S5.CQ[S5.S.CAND.index(q)][0] for q in [*SET, "q0"]}
def calls(n=NC):
    """the first n training calls (seed 0) in the order of a hash, same for every stage"""
    D = Q.D0("gm"); return D, sorted(set(D["train"]["0"]), key=lambda k: hashlib.sha256(("ef|" + k).encode()).hexdigest())[:n]
class Power:
    """energy of the GPU in joules between start and stop, from its own counter; None if the card has none"""
    def __init__(self):
        try: import pynvml as N; N.nvmlInit(); self.N, self.h = N, N.nvmlDeviceGetHandleByIndex(0); self.j(); self.ok = True
        except Exception as e: print("EF no energy counter:", repr(e)[:120], flush=True); self.ok = False
    def j(self): return self.N.nvmlDeviceGetTotalEnergyConsumption(self.h) / 1000
    def gb(self): return self.N.nvmlDeviceGetMemoryInfo(self.h).used / 1e9 if self.ok else None
def timed(pw, f): e = pw.j() if pw.ok else None; t = time.perf_counter(); r = f(); s = time.perf_counter() - t; return r, s, None if e is None else pw.j() - e
RESET = []
def fresh(llm): RESET.append(llm.reset_prefix_cache() is not False)
def toks(out): return sum(len(o.prompt_token_ids) for o in out), sum(o.num_cached_tokens or 0 for o in out), sum(len(c.token_ids) for o in out for c in o.outputs)
def save(name, R): R["cache emptied each time"] = all(RESET); O.mkdir(parents=True, exist_ok=True); (O / f"{name}.json").write_text(json.dumps(R, indent=1)); print("EF SAVED", name, flush=True)
def gpu():
    import subprocess; return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
def teach(tt):
    from vllm import SamplingParams as SP
    import atcall_read as AR
    B.TEACH.setdefault("go", "goss120_1w"); S5.patch(); D, ks = calls(); T = B.Teacher(tt); pw = Power(); C = D["calls"]
    word = lambda k, q: T.prompt(C[k], AR.STATE_FRAME.format(name=C[k]["name"], args=T.args(C[k]), q=QT[q])); text = lambda k, fr: T.prompt(C[k], fr.format(name=C[k]["name"], args=T.args(C[k])))  # noqa: E731
    J = {"GeoOPD": ([word(k, q) for k in ks for q in SET], SP(n=8, max_tokens=3, temperature=1.0, seed=0)), "SeqKD": ([text(k, fr) for k in ks for fr in Q.FR], SP(n=2, max_tokens=B.MAXGEN, temperature=1.0, seed=0, stop=B.STOPS)), "single question": ([word(k, "q0") for k in ks], SP(n=32, max_tokens=3, temperature=1.0, seed=0))}
    print("EF PROMPT word\n", J["GeoOPD"][0][0][-600:], "\nEF PROMPT text\n", J["SeqKD"][0][0][-700:], flush=True); R = {"gpu": gpu(), "teacher": T.T["model"], "calls": len(ks), "runs": {a: [] for a in J}}
    for p, sp in J.values(): T.llm.generate(p[:40], sp, use_tqdm=False)
    for r in range(REP):
        for a in np.roll(list(J), r).tolist():
            fresh(T.llm); out, s, e = timed(pw, lambda: T.llm.generate(*J[a], use_tqdm=False)); i, c, g = toks(out); x = {"seconds": s, "joules": e, "prompt tokens": i, "cached": c, "written tokens": g, "requests": len(out)}
            if a == "SeqKD": x["share without a final answer"] = float(np.mean([B.answer(B.clean(z.text)) is None for o in out for z in o.outputs]))
            R["runs"][a].append(x); print("EF TEACH", tt, a, r, {k: round(v, 3) if isinstance(v, float) else v for k, v in x.items()}, flush=True)
    save(f"teach_{tt}", R)
def train():
    """seconds and memory of one training call (forward and backward pass), after five warm-up calls. The memory switches are those of the published runs on this card (long passes compute layers twice above 3,900 tokens)."""
    import torch
    S5.patch(); D, ks = calls(); TD = json.loads(Q.tfile("gm").read_text()); C = D["calls"]; ks = [k for k in ks if all(Q.good(TD[k]))]; S5.use(SET); L = B.LM(); dev = L.m.device; L.m.train(); par = [p for p in L.m.parameters() if p.requires_grad]
    def ask(k, n): S5.use(n); return Q.split([L.ids(p) for p in L.R.prompts("gd_q8_uabg", "gd_uabg", C[k]["ep"], C[k]["t"], C[k]["name"], C[k]["args"])])
    X = {k: {"g": ask(k, SET), "o": ask(k, ["q0"]), "s": Q.prep(L, D, k, [[B.resp_ids(L, y) for y in q] for q in Q.good(TD[k])])} for k in ks}; ks = [k for k in ks if X[k]["s"] is not None]; S5.use(SET)
    size = {"GeoOPD": lambda k: len(X[k]["g"][0]) + sum(map(len, X[k]["g"][1])), "single question": lambda k: len(X[k]["o"][0]) + len(X[k]["o"][1][0]), "SeqKD": lambda k: len(X[k]["s"][0]) + sum(len(s) + len(t) - 1 for s, q in zip(*X[k]["s"][1:]) for t in q)}
    def geo(k): M.angle_loss(torch, L.m, X[k]["g"], C[k]["target"], L.yid, L.nid, dev).backward()
    def one(k): M.angle_loss(torch, L.m, X[k]["o"], [.8], L.yid, L.nid, dev).backward()
    def seq(k): [f().backward() for f in M.text_terms(torch, L.m, X[k]["s"], dev)]
    F = {"GeoOPD": geo, "SeqKD": seq, "single question": one}; pw = Power(); R = {"gpu": gpu(), "calls": len(ks), "model memory GB": torch.cuda.memory_allocated() / 1e9, "runs": {a: [] for a in F}}
    def step(f, k):
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.perf_counter(); f(k); torch.cuda.synchronize(); s = time.perf_counter() - t; [setattr(p, "grad", None) for p in par]; return s, torch.cuda.max_memory_allocated() / 1e9
    for f in F.values(): [step(f, k) for k in ks[:5]]
    for r in range(REP):
        for a in np.roll(list(F), r).tolist():
            e = pw.j() if pw.ok else None; z = [step(F[a], k) for k in ks]; e = None if e is None else pw.j() - e; s, g = map(np.array, zip(*z)); R["runs"][a].append({"seconds": s.tolist(), "peak GB": g.tolist(), "joules": e, "tokens": [size[a](k) for k in ks]}); print("EF TRAIN", a, r, "s per call", s.mean().round(3), "peak GB median, max", np.median(g).round(1), g.max().round(1), "tokens", np.mean([size[a](k) for k in ks]).round(), flush=True)
    save("train", R)
def run():
    from vllm import SamplingParams as SP
    from vllm.lora.request import LoRARequest
    D, ks = calls(); C = D["calls"]; R_, llm = Q.llm_(True); lo = {a: LoRARequest(a, i + 1, str(S5.folder("gm", a) / "lora_g3c_geo_s0")) for i, a in enumerate(("ga", "fs", "vw"))}; pw = Power(); one = SP(max_tokens=1, temperature=0, logprobs=20); tot = {"prompt": 0, "written": 0}
    def ask(k, n): S5.use(n); return R_.prompts("gd_q8_uabg", "gd_uabg", C[k]["ep"], C[k]["t"], C[k]["name"], C[k]["args"])
    PR = {"GeoOPD, four questions": ("ga", {k: ask(k, SET) for k in ks}), "GeoOPD, three questions": ("ga", {k: ask(k, [q for q in SET if q != "q4"]) for k in ks}), "single question": ("vw", {k: ask(k, ["q0"]) for k in ks})}; IT = {k: B.item(C[k]) for k in ks}; S5.use(SET)
    g0 = llm.generate
    def count(*a, **kw): o = g0(*a, **kw); i, _, w = toks(o); tot["prompt"] += i; tot["written"] += w; return o
    llm.generate = count
    F = {a: (lambda c, l=lo[l], p=p: llm.generate([x for k in c for x in p[k]], one, lora_request=l, use_tqdm=False)) for a, (l, p) in PR.items()}; F["SeqKD, writes first"] = lambda c: Q.vr(R_, llm, [IT[k] for k in c], lo["fs"]); X = {"gpu": gpu(), "calls": len(ks), "one at a time": {a: [] for a in F}, "together": {a: [] for a in F}}
    for f in F.values(): f(ks[:10])
    for r in range(REP):
        for a in np.roll(list(F), r).tolist():
            F[a](ks[-3:]); fresh(llm); tot.update(prompt=0, written=0); t = [timed(pw, lambda k=k: F[a]([k]))[1] for k in ks[:100]]; X["one at a time"][a].append({"seconds": t, **tot}); print("EF RUN one", a, r, "median ms", round(1000 * float(np.median(t))), "p95", round(1000 * float(np.percentile(t, 95))), tot, flush=True)
            fresh(llm); tot.update(prompt=0, written=0); _, s, e = timed(pw, lambda: F[a](ks)); X["together"][a].append({"seconds": s, "joules": e, **tot}); print("EF RUN all", a, r, "decisions per second", round(len(ks) / s, 1), tot, flush=True)
    c = llm.llm_engine.vllm_config.model_config.hf_config; X["cache bytes per token"] = 2 * c.num_hidden_layers * c.num_key_value_heads * getattr(c, "head_dim", c.hidden_size // c.num_attention_heads) * 2; save("run", X)
def listing():
    """no GPU: the calls and the prompts exist"""
    D, ks = calls(); TD = json.loads(Q.tfile("gm").read_text()); S5.patch(); S5.use(SET); R_ = G.Render(G.variant()); n = [len(R_.tok(R_.prompts("gd_q8_uabg", "gd_uabg", *[D["calls"][k][x] for x in ("ep", "t", "name", "args")])[0], add_special_tokens=False).input_ids) for k in ks]
    print("EF LIST calls", len(ks), "public", sum(k.startswith("tsb") for k in ks), "with all texts", sum(all(Q.good(TD[k])) for k in ks), "prompt tokens", min(n), int(np.median(n)), max(n), "questions", SET, "texts per question", Q.M2, "MAXGEN", B.MAXGEN, [(S5.folder("gm", a) / "lora_g3c_geo_s0" / "adapter_model.safetensors").exists() for a in ("ga", "fs", "vw")])
if __name__ == "__main__":
    s_, kw = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
    {"teach": lambda: teach(kw["tt"]), "train": train, "run": run, "list": listing}[s_]()

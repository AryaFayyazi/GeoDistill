#!/usr/bin/env python
"""S5D (README "S5D plan"): text distillation on GeoOPD's OWN four questions, and SODA with a selected stopping point. Development, seed 0.
Arms: seqkd4 = SFT on the teacher's written assessments of the four set questions (2 per question, 8 per call; 2 epochs, lr 1e-4);
soda4 = seqkd4 + DPO (beta .1; rejected = the untrained student's own assessment of the same question) on n calls with learning rate lr;
(lr, n) is selected on the validation calls without labels: smallest squared angle error to the g5 teacher targets.
Read-outs: one-word reads of S5 (seqkd4, soda4) and vr (seqkd4vr, soda4vr: for each question the student writes, then P(yes)).
python geo_s5d.py stage=tdata tt= | sdata | sft tt= [test=1] | dpo tt= lr= n= | select tt= | read tt= arm= | readvr tt= arm= | analyze [test=1]"""
import json, math, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_s5b as Z, geo_s5 as S5, geo_bx as B, geo_g3c as G, geo_set as S  # noqa: E401
SET = S5.chosen()[0]; JS = [S.CAND.index(q) for q in SET]; QT = [S5.CQ[j][0] for j in JS]; M2 = 2; SEED = 0; RES = "/home/arya/geodistill/results/geo_s5d"
NEW = ("seqkd4", "soda4", "seqkd4vr", "soda4vr"); DGRID = [(lr, n) for lr in (5e-6, 2e-5) for n in (100, 400)]
assert B.AF.count(B.Q0) == 1
FR = [B.AF.replace(B.Q0, q.replace("{", "{{").replace("}", "}}")) for q in QT]
def tfile(tt): return B.BASE / f"s5d_teacher_{B.TEACH[tt]}.json"
S0F = B.BASE / "s5d_student0.json"
def D0(tt): return json.loads((S5.folder(tt, "g5") / "g3c_data.json").read_text())
def dpo_keys(D): ks = D["train"][str(SEED)]; return [ks[i] for i in np.random.default_rng(9700).permutation(len(ks))[:max(n for _, n in DGRID)]]
def good(x): return [[a for a, y in zip(x["a"][q], x["ans"][q]) if y is not None] for q in range(len(SET))]
def stage_tdata(tt):
    D = D0(tt)["calls"]; f = tfile(tt); res = json.loads(f.read_text()) if f.exists() else {}; todo = [k for k in sorted(D) if k not in res]
    if not todo: return print("S5D TDATA exists", tt, flush=True)
    S5.patch(); T = B.Teacher(tt)
    for c in range(0, len(todo), 500):
        ks = todo[c:c + 500]; P = [T.prompt(D[k], fr.format(name=D[k]["name"], args=T.args(D[k]))) for k in ks for fr in FR]; out = T.gen(P, M2, 1.0, B.MAXGEN); tok = [sum(len(x.token_ids) for x in o) for o in out]
        for rt in (1, 2, 3):      # a text without a final answer is written again, at most 3 times (the BX rule)
            bad = [(i, j) for i, o in enumerate(out) for j, x in enumerate(o) if B.answer(B.clean(x.text)) is None]
            if not bad: break
            for (i, j), o in zip(bad, T.gen([P[i] for i, _ in bad], 1, 1.0, B.MAXGEN, seed0=100 * rt)): out[i][j] = o[0]; tok[i] += len(o[0].token_ids)
        for i, k in enumerate(ks):
            a = [[B.clean(x.text) for x in o] for o in out[4 * i:4 * i + 4]]; res[k] = {"a": a, "ans": [[B.answer(x) for x in o] for o in a], "tok": tok[4 * i:4 * i + 4]}
        f.write_text(json.dumps(res)); print("S5D TDATA", tt, len(res), "of", len(D), "parsed by question", np.mean([[[y is not None for y in q] for q in res[k]["ans"]] for k in ks], axis=(0, 2)).round(3).tolist(), flush=True)
    pr = np.mean([[[y is not None for y in q] for q in x["ans"]] for x in res.values()], axis=(0, 2)); print("S5D TDATA DONE", tt, "parsed", pr.round(3).tolist(), "tokens per call", round(float(np.mean([sum(x["tok"]) for x in res.values()]))), flush=True); assert (pr > .9).all(), pr
def llm_(lora=False):
    from vllm import LLM
    S5.patch(); R = G.Render(G.variant()); return R, LLM(model=R.path, max_model_len=24576, gpu_memory_utilization=0.88, seed=0, enable_prefix_caching=True, **(dict(enable_lora=True, max_lora_rank=G.HP["r"]) if lora else {}))
def stage_sdata():
    if S0F.exists(): return print("S5D SDATA exists", flush=True)
    from vllm import SamplingParams
    D = D0("gm"); ks = sorted(set(dpo_keys(D)) | set(D["val"])); R, llm = llm_()
    out = llm.generate([Z.s_prompt(R, B.item(D["calls"][k]), None, fr) for k in ks for fr in FR], SamplingParams(max_tokens=B.MAXGEN, temperature=1.0, seed=0), use_tqdm=False)
    S0F.write_text(json.dumps({k: [list(o.outputs[0].token_ids) for o in out[4 * i:4 * i + 4]] for i, k in enumerate(ks)})); print("S5D SDATA", len(ks), "parsed", round(float(np.mean([B.answer(o.outputs[0].text) is not None for o in out])), 3), flush=True)
def split(ids):
    """common prefix of the four question prompts and the four rests (each rest keeps at least the last prompt token)"""
    m = min(len(x) for x in ids) - 1; n = next((i for i in range(m) if len({x[i] for x in ids}) > 1), m); assert n > 0; return ids[0][:n], [x[n:] for x in ids]
def back(L, terms):
    """mean of the terms (functions -> scalar). With gradients on: backward term by term, so only one graph is in memory. run_epochs divides its loss by G.HP["accum"], so the early terms do the same."""
    n = len(terms); done = 0.
    if not L.torch.is_grad_enabled(): return sum(f() for f in terms) / n
    for f in terms[:-1]: r = f() / n; (r / G.HP["accum"]).backward(); done = done + r.detach()
    return terms[-1]() / n + done
def prep(L, D, k, texts):
    ids = [L.ids(Z.s_prompt(L.R, B.item(D["calls"][k]), None, fr)) for fr in FR]
    if max(map(len, ids)) + max(len(r) for q in texts for r in q) > G.HP["max_prompt"]: return None
    pre, rest = split(ids); return pre, rest, texts
def logp(L, pc, rest, r): return L.logp(pc, rest + r)[-len(r):]
def stage_sft(tt, test=False):
    S5.patch(); D, TD = D0(tt), json.loads(tfile(tt).read_text()); L = B.LM(); cache = {}; ok = lambda k: all(good(TD[k])); tr, va = [k for k in D["train"][str(SEED)] if ok(k)], [k for k in D["val"] if ok(k)]  # noqa: E731
    if test: tr, va = tr[:8], va[:3]
    def loss(k):
        if k not in cache: cache[k] = prep(L, D, k, [[B.resp_ids(L, a) for a in q] for q in good(TD[k])])
        if cache[k] is None: return None
        pre, rest, tx = cache[k]; pc = L.prefix(pre); return back(L, [(lambda s=s, r=r, w=4 * len(q): -logp(L, pc, s, r).mean() * n_ / w) for n_ in [sum(map(len, tx))] for s, q in zip(rest, tx) for r in q])
    print("S5D SFT", tt, "train", len(tr), "val", len(va), flush=True); d = S5.folder(tt, "seqkd4"); d.mkdir(parents=True, exist_ok=True); tag = "g3c_seqkd4_s0" + ("_test" if test else ""); B.run_epochs(L, tr, va, loss, 1e-4, 2, tag, d, SEED)
    if not test: link(d, tag)
def link(d, tag):
    a = d / "lora_g3c_geo_s0"; assert (d / f"lora_{tag}" / "adapter_config.json").exists()
    if not a.exists(): a.symlink_to(f"lora_{tag}")
    (d / "g3c_geo_s0_log.json").write_text((d / f"{tag}_log.json").read_text())
def dtag(lr, n): return f"g3c_soda4_lr{lr:g}_n{n}_s0"
def stage_dpo(tt, lr, n):
    S5.patch(); D, TD, S0 = D0(tt), json.loads(tfile(tt).read_text()), json.loads(S0F.read_text()); L = B.LM(adapter=S5.folder(tt, "seqkd4") / "lora_g3c_geo_s0", trainable=True); ref = {}
    ks, va = [k for k in dpo_keys(D)[:n] if all(good(TD[k]))], [k for k in D["val"][:60] if all(good(TD[k]))]
    for k in ks + va:      # reference log-probabilities: the warm-up adapter before any step. One teacher text per question is the chosen text, the student's own text is the rejected one.
        x = prep(L, D, k, [[B.resp_ids(L, q[0]), list(S0[k][i])] for i, q in enumerate(good(TD[k]))])
        if x is None: continue
        with L.torch.no_grad(): pc = L.prefix(x[0]); ref[k] = (x, [[float(logp(L, pc, s, r).sum()) for r in q] for s, q in zip(x[1], x[2])])
    def loss(k):
        (pre, rest, tx), rf = ref[k]; pc = L.prefix(pre); lp = lambda s, r: logp(L, pc, s, r).sum()  # noqa: E731
        return back(L, [(lambda s=s, q=q, r=r: -L.torch.nn.functional.logsigmoid(B.BETA * ((lp(s, q[0]) - r[0]) - (lp(s, q[1]) - r[1])))) for s, q, r in zip(rest, tx, rf)])
    ks, va = [k for k in ks if k in ref], [k for k in va if k in ref]; print("S5D DPO", tt, lr, n, "calls", len(ks), flush=True); d = S5.folder(tt, "soda4"); d.mkdir(parents=True, exist_ok=True); B.run_epochs(L, ks, va, loss, lr, 1, dtag(lr, n), d, SEED)
def vr(R, llm, items, lora):
    """for each call and each set question: the student writes (greedy), then P(yes), P(no) after 'Answer:' -> list of [[y x 4], [n x 4]] or None"""
    from vllm import SamplingParams
    out = []
    for c in range(0, len(items), 300):
        P, ok = [], []
        for x in items[c:c + 300]: ps = [Z.s_prompt(R, x, None, fr) for fr in FR]; g = max(len(R.tok(p, add_special_tokens=False).input_ids) for p in ps) <= 24576 - B.MAXGEN - 16; ok.append(g); P += ps if g else []
        P2 = []
        for p, o in zip(P, llm.generate(P, SamplingParams(max_tokens=B.MAXGEN, temperature=0), lora_request=lora, use_tqdm=False)): t = o.outputs[0].text; m = list(re.finditer(r"answer:", t, re.I)); P2.append(p + (t[:m[-1].start()] if m else t.rstrip() + "\n") + "Answer:")
        r = iter(llm.generate(P2, SamplingParams(max_tokens=1, temperature=0, logprobs=20), lora_request=lora, use_tqdm=False)); out += [[list(z) for z in zip(*[G.top20_yes_no(next(r).outputs[0].logprobs[0]) for _ in FR])] if g else None for g in ok]
    return out
def ang(x): y, n = (np.array(v, float) for v in x); return 2 * np.arcsin(np.sqrt(np.clip(y / np.maximum(y + n, 1e-9), 0, 1)))
def stage_select(tt):
    from vllm.lora.request import LoRARequest
    d = S5.folder(tt, "soda4")
    if (d / "g3c_geo_s0_log.json").exists(): return print("S5D SELECT exists", tt, flush=True)
    D = D0(tt); R, llm = llm_(True); it = [B.item(D["calls"][k]) for k in D["val"]]; T = np.array([D["calls"][k]["target"] for k in D["val"]]); sc = {}
    for i, (lr, n) in enumerate([(0, 0)] + DGRID):
        p = S5.folder(tt, "seqkd4") / "lora_g3c_geo_s0" if n == 0 else d / f"lora_{dtag(lr, n)}"; r = vr(R, llm, it, LoRARequest(f"c{i}", i + 1, str(p))); g = [j for j, x in enumerate(r) if x]; sc[f"{lr:g}_{n}"] = round(float(np.mean((np.array([ang(r[j]) for j in g]) - T[g]) ** 2)), 5)
    lr, n = min(DGRID, key=lambda z: sc[f"{z[0]:g}_{z[1]}"]); print("S5D SELECT", tt, json.dumps(sc), "chosen", lr, n, "(0_0 = seqkd4, shown only)", flush=True); link(d, dtag(lr, n)); (d / "select.json").write_text(json.dumps({"err": sc, "lr": lr, "n": n}))
def stage_readvr(tt, arm):
    from vllm.lora.request import LoRARequest
    todo = [su for su in S5.SUITES if not S5.rfile(tt, arm + "vr", SEED, su).exists()]
    if not todo: return print("exists vr", tt, arm, flush=True)
    R, llm = llm_(True); lora = LoRARequest("s5d", 1, str(S5.folder(tt, arm) / "lora_g3c_geo_s0"))
    for su in todo:
        it = S5.suite_items(su); it = [(a, b, f"ext:{su}:{c[4:]}", t, n, g) for a, b, c, t, n, g in it[0]] if isinstance(it, tuple) else it; out = []
        for x in vr(R, llm, it, lora):
            if x is None: out.append(None); continue
            y, n = [.5] * len(S.CAND), [.5] * len(S.CAND)      # questions that are not read get a constant
            for j, a, b in zip(JS, *x): y[j], n[j] = a, b
            out.append([y, n])
        f = S5.rfile(tt, arm + "vr", SEED, su); f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(out)); print("S5D VR READ", tt, arm, su, len(out), flush=True)
def slots(arm): return SET if arm in NEW else Z.slots(arm)
def stage_analyze(test=False):
    """S5's analysis, unchanged except: arms = S5 arms + seqkdvr + NEW, and the GO_D rule."""
    src = Path(S5.__file__).read_text().split('if __name__ == "__main__":')[0]; q = '("seqkd4", "soda4", "seqkd4vr", "soda4vr")'
    rep = [('for a in ("q4", "ck", "harm", "v32", "t5", "g8", "own"):', 'for a in ("q4", "ck", "harm", "v32", "t5", "g8", "seqkdvr", "seqkd4", "soda4", "seqkd4vr", "soda4vr", "own"):'), ('for tt in TT for a in ("q4", "ck", "harm", "v32"))', f'for tt in TT for a in {q})'), ('print("S5", json.dumps(out)', 'print("S5D", json.dumps(out)'), ('print("S5 STUDENTS"', 'print("S5D STUDENTS"'), ('open(f"{RES}_s', 'open(f"{RES_D}_s')]
    for a, b in rep: assert src.count(a) == 1, a; src = src.replace(a, b)
    g = {"__name__": "s5d_analyze", "__file__": S5.__file__}; exec(compile(src, "geo_s5_analyze_copy", "exec"), g); g.update(ARMS=S5.ARMS + ("seqkdvr",) + NEW, slots=slots, RES_D=RES); g["stage_analyze"]([SEED], test)
if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:]); st_, tt, test = kw["stage"], kw.get("tt"), kw.get("test") == "1"
    if st_ == "tdata": stage_tdata(tt)
    elif st_ == "sdata": stage_sdata()
    elif st_ == "sft": stage_sft(tt, test)
    elif st_ == "dpo": stage_dpo(tt, float(kw["lr"]), int(kw["n"]))
    elif st_ == "select": stage_select(tt)
    elif st_ == "read": S5.stage_read(tt, kw["arm"], SEED, S5.SUITES)
    elif st_ == "readvr": stage_readvr(tt, kw["arm"])
    elif st_ == "analyze": stage_analyze(test)

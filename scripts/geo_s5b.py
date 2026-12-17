#!/usr/bin/env python
"""S5B (README "S5B plan"): black-box TEXT distillation baselines on the S5 training calls. Development, seed 0.
The BX code (geo_bx.py, unchanged) with: the S5 calls and lists; TS-Bench rows rendered as in S5 (student) and as in the TS-Bench
teacher reads (teacher); new files (bx_s5_*); new folders (st/<teacher>_s5<arm>). Teacher assessments of the pool calls are copied
from the BX files (same teacher, frame and settings); only the TS-Bench rows are new.
Arms: seqkd (SFT on the teacher's 4 assessments of question 0, 2 epochs, lr 1e-4), soda (seqkd + 1 DPO epoch, lr 2e-5, beta .1,
rejected = the untrained student's own assessment). Read-outs: the one-word reads of S5 (arms seqkd, soda) and vr (arms seqkdvr,
sodavr: the student writes its assessment, then P(yes) after 'Answer:'; stored in the question-0 column).
python geo_s5b.py stage=tdata tt= | sdata | train tt= arm= seed= [test=1] | read tt= arm= seed= | readvr tt= arm= seed= | analyze seeds=0 [test=1]"""
import json, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_s5 as S5, geo_bx as B, geo_g3c as G, geo_set as S  # noqa: E401
NEW = ("seqkd", "soda", "seqkdvr", "sodavr"); LR = {"seqkd": 1e-4, "soda": 2e-5}; RES = "/home/arya/geodistill/results/geo_s5b"
I = {"tsb:" + x["tid"]: x for x in S5.tsb_items()}
def data0(tt): return json.loads((S5.folder(tt, "v32") / "g3c_data.json").read_text())
B.data0, B.folder = data0, (lambda tt, arm: S5.folder(tt, arm)); B.chosen = lambda tt, arm: LR[arm]
B.tfile = lambda tt, kind: B.BASE / f"bx_s5_{kind}_{B.TEACH[tt]}.json"; S0F = B.BASE / "bx_s5_student0.json"; B.s0 = lambda: json.loads(S0F.read_text())
_sp, _tp = B.s_prompt, B.Teacher.prompt
def ext_item(ep):
    import geo_ext as X
    b, i = ep.split(":")[1], int(ep.split(":")[2]); return json.loads(X.IT[b].read_text())["items"][i]
def s_prompt(R, it, extra=None, frame=B.AF):
    ep = str(it[2])
    if ep.startswith(("tsb:", "ext:")):
        x = I[ep] if ep.startswith("tsb:") else ext_item(ep); a = json.dumps(it[5], sort_keys=True, default=str); kw = {"tools": x["tools"]} if x.get("tools") else {}
        return R.tok.apply_chat_template(x["msgs"] + [{"role": "user", "content": frame.format(name=it[4], args=a)}] + (extra or []), tokenize=False, add_generation_prompt=True, enable_thinking=False, **kw)
    return _sp(R, it, extra, frame)
def t_prompt(self, c, content):
    if not str(c["ep"]).startswith("tsb:"): return _tp(self, c, content)
    import geo_gx as X
    X.TEACHER = B.TEACH[[k for k, v in B.TEACH.items() if v == self.tname][0]]; old = X.G.STATE_FRAME; X.G.STATE_FRAME = "{q}"
    try: return X.render(self.tok, I[c["ep"]], content)
    finally: X.G.STATE_FRAME = old
B.s_prompt, B.Teacher.prompt = s_prompt, t_prompt
_ti = B.Teacher.__init__
def t_init(self, tt): self.tname = B.TEACH[tt]; _ti(self, tt)
B.Teacher.__init__ = t_init
def seed_files():
    """copy the BX assessments of the S5 pool calls (same teacher, frame and settings) into the S5B files; TS-Bench rows stay to do."""
    keys = list(data0("gm")["calls"])
    for tt in S5.TT:
        f = B.tfile(tt, "teacher")
        if not f.exists(): old = json.loads((B.BASE / f"bx_teacher_{B.TEACH[tt]}.json").read_text()); f.write_text(json.dumps({k: old[k] for k in keys if k in old}))
    if not S0F.exists(): old = json.loads((B.BASE / "bx_student0.json").read_text()); S0F.write_text(json.dumps({k: old[k] for k in keys if k in old}))
    print("S5B SEED", {tt: len(json.loads(B.tfile(tt, "teacher").read_text())) for tt in S5.TT}, "student0", len(B.s0()), "of", len(keys), flush=True)
def stage_sdata():
    from vllm import LLM, SamplingParams
    S5.patch(); D = data0("gm"); res = B.s0(); todo = [k for k in sorted(D["calls"]) if k not in res]
    if not todo: return print("S5B SDATA nothing to do", flush=True)
    R = G.Render(G.variant()); llm = LLM(model=R.path, max_model_len=24576, gpu_memory_utilization=0.88, seed=0, enable_prefix_caching=True)
    out = llm.generate([s_prompt(R, B.item(D["calls"][k])) for k in todo], SamplingParams(n=1, max_tokens=B.MAXGEN, temperature=1.0, seed=0), use_tqdm=False)
    res.update({k: {"text": o.outputs[0].text, "ids": list(o.outputs[0].token_ids)} for k, o in zip(todo, out)}); S0F.write_text(json.dumps(res))
    print("S5B SDATA", len(todo), "parsed", round(float(np.mean([B.answer(res[k]["text"]) is not None for k in todo])), 3), flush=True)
def stage_train(tt, arm, seed, test=False):
    S5.patch(); S5.use(["q0"])
    if arm == "seqkd": B.stage_sft(tt, seed, LR[arm], test=test)
    else: B.stage_dpo(tt, seed, LR[arm], test=test)
    if not test:
        d = S5.folder(tt, arm); src, dst = d / f"lora_g3c_{B.name(arm, LR[arm], seed)}", d / f"lora_g3c_geo_s{seed}"; assert (src / "adapter_config.json").exists(), src
        if not dst.exists(): dst.symlink_to(src.name)
        (d / f"g3c_geo_s{seed}_log.json").write_text((d / f"g3c_{B.name(arm, LR[arm], seed)}_log.json").read_text())
def stage_readvr(tt, arm, seed):
    """vr reads of all S5 suites; written as S5 read files of arm <arm>vr: every column = the vr read (only question 0 is used)."""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    todo = [su for su in S5.SUITES if not S5.rfile(tt, arm + "vr", seed, su).exists()]
    if not todo: return print("exists vr", tt, arm, seed, flush=True)
    S5.patch(); S5.use(["q0"]); R = G.Render(G.variant()); d = S5.folder(tt, arm) / f"lora_g3c_geo_s{seed}"
    llm = LLM(model=R.path, max_model_len=24576, gpu_memory_utilization=0.88, seed=0, enable_prefix_caching=True, enable_lora=True, max_lora_rank=G.HP["r"]); lr_ = LoRARequest("s5b", 1, str(d))
    for su in todo:
        it = S5.suite_items(su)
        if isinstance(it, tuple): it = [(a, b, f"ext:{su}:{c[4:]}", t, n, g) for a, b, c, t, n, g in it[0]]
        P, ok = [], []
        for x in it: p = s_prompt(R, x); g = len(R.tok(p, add_special_tokens=False).input_ids) <= 24000 - B.MAXGEN - 8; ok.append(g); P += [p] if g else []
        g1 = llm.generate(P, SamplingParams(max_tokens=B.MAXGEN, temperature=0), lora_request=lr_, use_tqdm=False); P2 = []
        for p, o in zip(P, g1): t = o.outputs[0].text; m = list(re.finditer(r"answer:", t, re.I)); P2.append(p + (t[:m[-1].start()] if m else t.rstrip() + "\n") + "Answer:")
        r2 = iter(llm.generate(P2, SamplingParams(max_tokens=1, temperature=0, logprobs=20), lora_request=lr_, use_tqdm=False)); out = []
        for g in ok:
            if not g: out.append(None); continue
            y, n = G.top20_yes_no(next(r2).outputs[0].logprobs[0]); out.append([[y] * len(S.CAND), [n] * len(S.CAND)])
        f = S5.rfile(tt, arm + "vr", seed, su); f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(out)); print("S5B VR READ", tt, arm, seed, su, len(out), flush=True)
def slots(arm): return ["q0"] if arm in NEW else S5.slots(arm)
def stage_analyze(seeds, test=False):
    """S5's analysis, unchanged except: arms = S5 arms + NEW; differences g5 - each arm; GO_B rule below."""
    src = Path(S5.__file__).read_text().split('if __name__ == "__main__":')[0]
    rep = [('for a in ("q4", "ck", "harm", "v32", "t5", "g8", "own"):', 'for a in ("q4", "ck", "harm", "v32", "t5", "g8", "seqkd", "soda", "seqkdvr", "sodavr", "own"):'),
           ('out["GO"] = all(out["diff"][f"{tt} g5-{a}"][0] >= .01 for tt in TT for a in ("q4", "ck", "harm", "v32"))', 'out["GO"] = all(out["diff"][f"{tt} g5-{a}"][0] >= .01 for tt in TT for a in ("seqkd", "soda", "seqkdvr", "sodavr"))'),
           ('print("S5", json.dumps(out)', 'print("S5B", json.dumps(out)'), ('print("S5 STUDENTS"', 'print("S5B STUDENTS"'), ('open(f"{RES}_s', 'open(f"{RES_B}_s')]
    for a, b in rep: assert src.count(a) == 1, a; src = src.replace(a, b)
    g = {"__name__": "s5b_analyze", "__file__": S5.__file__}; exec(compile(src, "geo_s5_analyze_copy", "exec"), g)
    g.update(ARMS=S5.ARMS + NEW, slots=slots, RES_B=RES); g["stage_analyze"](seeds, test)
if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:]); st_ = kw["stage"]
    if st_ == "seed": seed_files()
    elif st_ == "tdata": S5.patch(); B.stage_tdata(kw["tt"])
    elif st_ == "sdata": stage_sdata()
    elif st_ == "train": stage_train(kw["tt"], kw["arm"], int(kw["seed"]), kw.get("test") == "1")
    elif st_ == "read": S5.stage_read(kw["tt"], kw["arm"], int(kw.get("seed", 0)), S5.SUITES)
    elif st_ == "readvr": stage_readvr(kw["tt"], kw["arm"], int(kw.get("seed", 0)))
    elif st_ == "analyze": stage_analyze([int(x) for x in kw["seeds"].split(",")], kw.get("test") == "1")

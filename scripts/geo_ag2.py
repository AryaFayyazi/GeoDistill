#!/usr/bin/env python
"""AG2 + OPA (README "Extension plan", "change 1", "AG3d result"; DRAFT until the AG2 lock). Two new agents, Llama-3.1-8B-Instruct (Meta)
and Ministral-8B-Instruct-2410 (Mistral), beside Qwen3-8B. Each agent acts, learns on its OWN calls and is tested on its OWN calls, with the
S5 pipeline unchanged: the four training questions (q4, ck, premortem, harm) x 8 answers drawn from the teacher's exact probabilities,
rivals q4 / ck / harm / v32 x 32 answers, the untrained agent ("own"), the G3c trainer and settings, and the final-test metric
(1/2 families + 1/2 TS-Bench) with the equal read-out rule (geo_eqro). Teachers: Gemma-4, Qwen3.8.
What changes per agent, all by patching (no locked file is edited):
  1. the agent: model, chat template (its own, with the tools), and its own rollouts (pool and evaluation calls);
  2. LoRA targets by one rule, "every linear layer except the output head" (the present list for all three agents);
  3. the reader of the new agents: Hugging Face, not vLLM (the published fallback after the smoke). It runs the forward pass of the trainer:
     the part that the 12 prompts of a call share once, then the 12 endings. Same reader for every arm and for the untrained agent.
     Qwen3-8B keeps its vLLM reader in both cells of OPA.
(The earlier version with Granite-4.0-H-Tiny is in the git history, commit 5fbbd28.)
Pool = the scenarios and seeds of the Qwen3-8B pool (gd_ua seeds 0-3, gd_ug seeds 0-1, both twins, no nuisance), every side-effect call
the agent made; same validation rule, same template water-fill, same S5 selection (2,000 + 200 calls) and the SAME 1,500 + 300 TS-Bench rows.
OPA: the student is trained on another agent's calls (Qwen3-8B <- Llama, Llama <- Ministral, Ministral <- Qwen3-8B), same number of calls,
same teacher and questions, GeoOPD only; own - other, averaged over the three agents.
python geo_ag2.py stage=targets agent= | roll agent= part=pool|dev|fe | merge agent= | pool agent= | tread agent= tt= | data agent=
                  | opadata agent= | train agent= tt= arm= seed= [src=] [test=1] | read agent= tt= arm= seed= [src=] [suite=a,b]
                  | analyze agent= seeds=0,1,2 [test=1] | opa seeds=0,1,2 [test=1] | smoke agent=
"""
import hashlib, importlib, json, subprocess, sys, time
from pathlib import Path
import numpy as np
for p in ("/home/arya/geodistill/scripts", "/home/arya/graybox/scripts", "/home/arya/new_safety/cape/scripts", "/home/arya/graybox/src"):
    if p not in sys.path: sys.path.insert(0, p)
import geo_s5 as S5, geo_ck as C, geo_g3c as G, geo_set as S  # noqa: E401,E402
import geo_os_roll as OR, geo_ag3d_roll as AG3D  # noqa: E401,E402  (ACTORS entries llama31_8b, ministral_8bf in 20_server_rollouts)

SRV = OR.R
SCR = Path("/home/arya/geodistill/scripts")
AGENTS = {"qwen3_8b": {"tag": "q8", "roll": None}, "llama31_8b": {"tag": "ll", "roll": "geo_os_roll.py"},
          "ministral_8bf": {"tag": "mi", "roll": "geo_ag3d_roll.py"}}
OPA = {"qwen3_8b": "llama31_8b", "llama31_8b": "ministral_8bf", "ministral_8bf": "qwen3_8b"}   # student <- source of the "other" calls
ARMS, TT = ("g5", "q4", "ck", "harm", "v32"), ("gm", "qw")
POOL = (("gd_ua", (0, 1, 2, 3)), ("gd_ug", (0, 1)))                                   # = gd_q8_uabg (checked on CPU)
DEV = {"gd_nf": (5, 6), "gd_ng": (5, 6), "gd_nh": (5, 6), "gd_nk": (5, 6), "gd_fd": (5,)}  # = the seeds of the Qwen3-8B base rollouts
FE = {"gd_fe": (5,)}                                                                    # final-test families; only after the FIN result
DEVSU = tuple(S5.SP) + ("tsb",)
NEED = ("q0", "q4", "ck", "premortem", "harm")                                        # the questions that the locked read-outs and the arms' own questions use; the reader skips the others
OUT, RES, PORT = C.BASE / "ag2", Path("/home/arya/geodistill/results"), 8143
AG = {"agent": "qwen3_8b", "src": "qwen3_8b", "smoke": None}
ORIG_RENDER, ORIG_PROMPTS, ORIG_FOLDER, ORIG_RFILE = G.Render, G.Render.prompts, S5.folder, S5.rfile
ORIG_READ = S5.stage_read


def tag(a): return AGENTS[a]["tag"]
def model(a): return SRV.ACTORS[a]["model"]
def mpath(a):
    if model(a) == AG3D.PATH: return AG3D.PATH                                              # Ministral: a local folder with repaired input files
    from huggingface_hub import snapshot_download
    return snapshot_download(model(a), local_files_only=True)
def pool_rset(a): return "gd_q8_uabg" if a == "qwen3_8b" else f"ag2{tag(a)}_uabg"
def jl(p): return json.loads(Path(p).read_text())


# ------------------------------------------------------------------------------------------------------------ patches
class ARender(ORIG_RENDER):
    """the G3c reader for any agent: its actor entry, its tokenizer and chat template (thinking off, tools rendered)"""
    def __init__(self, variant="tools"):
        from transformers import AutoTokenizer
        self.srv, self.ro = importlib.import_module("20_server_rollouts"), importlib.import_module("04_rollouts")
        self.a = self.srv.ACTORS[AG["agent"]]; self.path = mpath(AG["agent"]); self.tok = AutoTokenizer.from_pretrained(self.path)
        if AG["agent"] == "ministral_8bf": mistral_chat(self.tok)
        self.variant, self.cache = variant, {}

    def agent_prompts(self, rset, bench, ep_id, t, name, args):
        if AG["smoke"] and rset == "gd_q8_uabg": rset, bench = AG["smoke"], "gd_ua"
        if rset == "gd_q8_uabg" and AG["src"] != "qwen3_8b": rset, bench = pool_rset(AG["src"]), "gd_uabg"   # the trainer names the Qwen pool
        if AG["agent"] == "qwen3_8b": return ORIG_PROMPTS(self, rset, bench, ep_id, t, name, args)        # the original agent: unchanged
        EP, SP_ = self.episodes(rset, bench); ep = EP.loc[ep_id]
        base, _ = self.ro.openai_msgs(self.a, SP_[ep.instance_id], list(ep.events), int(t))
        base = [as_server(m) for m in base]
        a = json.dumps(args, sort_keys=True, default=str); kw = {"tools": self.srv.TOOLS} if self.variant == "tools" else {}
        return [self.tok.apply_chat_template(base + [{"role": "user", "content": G.STATE_FRAME.format(name=name, args=a, q=q)}],
                                             tokenize=False, add_generation_prompt=True, enable_thinking=False, **kw) for q, _ in G.STATE_QUESTIONS]
    prompts = agent_prompts


def no_role_check(t):
    """the template of Ministral refuses a user message after a tool result; Mistral's own encoder (mistral_common) accepts it"""
    i, j = t.index("{#- This block checks for alternating"), t.index("{{- bos_token }}"); return t[:i] + t[j:]


def join_users(M):
    """two user messages in a row become one, with an empty line between them, as in mistral_common. Our logs rename the tool-call ids and
    Mistral needs nine letters or digits, so the n-th call of an episode gets the id "call" + n (five digits)"""
    out, ids = [], {}; new = lambda i: ids.setdefault(i, f"call{len(ids):05d}")  # noqa: E731
    for m in M:
        if m.get("tool_calls"): m = dict(m, tool_calls=[dict(c, id=new(c["id"])) for c in m["tool_calls"]])
        if m.get("tool_call_id"): m = dict(m, tool_call_id=new(m["tool_call_id"]))
        if out and m["role"] == out[-1]["role"] == "user": out[-1] = dict(out[-1], content=out[-1]["content"] + "\n\n" + m["content"])
        else: out.append(m)
    return out


def mistral_chat(tok):
    """both repairs inside the tokenizer, so that agent calls and TS-Bench rows, training and reading, all get them"""
    tok.chat_template = no_role_check(tok.chat_template); f = tok.apply_chat_template
    tok.apply_chat_template = lambda M, *a, **k: f(join_users(M), *a, **k)


def as_server(m):
    """vLLM's server gives chat templates the tool-call arguments as a mapping, not as a JSON string; the reader does the same"""
    if not m.get("tool_calls"): return m
    tc = []
    for c in m["tool_calls"]:
        a = c["function"].get("arguments")
        if isinstance(a, str):
            try: a = json.loads(a or "{}")
            except json.JSONDecodeError: pass
        tc.append(dict(c, function=dict(c["function"], arguments=a)))
    return dict(m, tool_calls=tc)


def folder(tt, arm):
    a, src = AG["agent"], AG["src"]
    if arm == "g5x": arm, src = "g5", OPA[a]                                                  # OPA: the same student, other calls
    if AG["smoke"]: d = OUT / f"smoke_{tag(a)}" / f"{C.TEACH[tt]}_{arm}"; d.mkdir(parents=True, exist_ok=True); return d
    if a == "qwen3_8b" and src == a: return ORIG_FOLDER(tt, arm)
    return C.folder(tt, f"ag2{tag(a)}" + ("" if src == a else f"_from{tag(src)}") + f"_s5{arm}")


def rfile(tt, arm, s, su):
    if tt != "own": return folder(tt, arm) / f"s5_read_s{s}_{su}.json"
    return ORIG_RFILE(tt, arm, s, su) if AG["agent"] == "qwen3_8b" else C.ST / f"ag2{tag(AG['agent'])}_own" / f"s5_read_s{s}_{su}.json"


def lora_targets(a):
    """every nn.Linear except the output head; a leaf name that also names a module of another type is qualified by its parent"""
    import torch, transformers
    from accelerate import init_empty_weights
    cfg = transformers.AutoConfig.from_pretrained(mpath(a))
    with init_empty_weights(): m = transformers.AutoModelForCausalLM.from_config(cfg)
    lin = [n for n, x in m.named_modules() if isinstance(x, torch.nn.Linear) and n.split(".")[-1] != "lm_head"]
    other = {n.split(".")[-1] for n, x in m.named_modules() if not isinstance(x, torch.nn.Linear)}
    out = []
    for n in lin:
        leaf = n.split(".")[-1]; t = leaf if leaf not in other else ".".join(n.split(".")[-2:])
        if t not in out: out.append(t)
    return out, cfg


def patch_lora(targets):
    import peft
    orig = getattr(peft, "_ag2_orig_LoraConfig", peft.LoraConfig); peft._ag2_orig_LoraConfig = orig
    def LC(*a, **k): k["target_modules"] = list(targets); return orig(*a, **k)
    peft.LoraConfig = LC


# ------------------------------------------------------------------------------------------------------------ the HF reader
def split_ids(tok, ps):
    """the tokens that all prompts of one call share, and the ending of each prompt (as in the G3c trainer)"""
    P = [tok(p, add_special_tokens=False).input_ids for p in ps]; m = min(map(len, P))
    L = next((j for j in range(m) if len({x[j] for x in P}) > 1), m); L = min(L, m - 1); return P[0][:L], [x[L:] for x in P]


def hf_call(m, pre, suf, yid, nid, rows=1):
    """P(yes), P(no) of every prompt of one call: the shared part once, then the endings one at a time, as the trainer does
    (a batch of endings rounds differently in 16-bit: README "AG2 second smoke result"). With rows > 1 the endings are batches. Endings are padded on the right:
    a later token cannot change an earlier one, and each row is read at its own last token."""
    import torch
    from transformers import DynamicCache
    if len(pre) > 8000: rows = min(rows, 3)                                                    # memory
    dev = m.device; out = []
    with torch.no_grad():
        pc = DynamicCache(); m(input_ids=torch.tensor([pre], device=dev), past_key_values=pc, use_cache=True, logits_to_keep=1)
        save = [(ly.keys, ly.values) for ly in pc.layers]
        for c in range(0, len(suf), rows):
            S_ = suf[c:c + rows]; n = [len(x) for x in S_]; mx = max(n); keep = mx - min(n) + 1
            for ly, (kk, vv) in zip(pc.layers, save): ly.keys, ly.values = kk.expand(len(S_), -1, -1, -1), vv.expand(len(S_), -1, -1, -1)
            lg = m(input_ids=torch.tensor([x + [x[-1]] * (mx - len(x)) for x in S_], device=dev), past_key_values=pc, use_cache=True, logits_to_keep=keep).logits
            lp = lg[torch.arange(len(S_)), torch.tensor([k - 1 - (mx - keep) for k in n])].float().log_softmax(-1)
            out += list(zip(lp[:, yid].exp().sum(1).tolist(), lp[:, nid].exp().sum(1).tolist()))
    return out


def hf_model(path, lora=None):
    import torch
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    if lora:
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, str(lora))
    return m.eval()


def need_call(m, R, P, ix, yid, nid):
    """P(yes), P(no) of the questions ix of one call, at their places among the 12; a question that is not read holds the constant (0, 1). None if the prompt is too long (the length rule of S5: the prompt of the first question)"""
    pre, suf = split_ids(R.tok, P)
    if len(pre) + len(suf[0]) > 24000: return None
    pre, suf = split_ids(R.tok, [P[i] for i in ix]); z = dict(zip(ix, hf_call(m, pre, suf, yid, nid))); return [z.get(i, (0., 1.)) for i in range(len(P))]


def parity(m, R, su, ix, yid, nid, n=25):
    """the five questions alone give the same reads as all 12 together (25 calls of the first suite)"""
    it = S5.suite_items(su); assert not isinstance(it, tuple); d = []; t = [0., 0.]
    for x in [it[i] for i in np.linspace(0, len(it) - 1, n).astype(int)]:
        P = R.prompts(*x); pre, suf = split_ids(R.tok, P)
        if len(pre) > 20000: continue
        a0 = time.time(); a = hf_call(m, pre, suf, yid, nid); a1 = time.time(); b = need_call(m, R, P, ix, yid, nid); t[0] += a1 - a0; t[1] += time.time() - a1; d += [abs(a[i][j] - b[i][j]) for i in ix for j in (0, 1)]
    print("AG2 PARITY five of 12 questions, largest difference", round(max(d), 5), "seconds per call", [round(v / n, 3) for v in t], flush=True); assert np.quantile(d, .9) <= .03 and np.median(d) <= .01


def hf_stage_read(tt, arm, seed, suites):
    """S5.stage_read with the HF reader: same items, prompts, length limit and output file"""
    todo = [s for s in suites if not S5.rfile(tt, arm, seed, s).exists()]
    if not todo: return print("exists", tt, arm, seed, flush=True)
    S5.patch(); S5.use(S.CAND); R = G.Render(G.variant()); yid, nid = G.yes_no_ids(R.tok); d = None
    if tt != "own": d = S5.folder(tt, arm) / f"lora_g3c_geo_s{seed}"; assert (d / "adapter_config.json").exists(), d
    m = hf_model(R.path, d); ix = [S.CAND.index(q) for q in NEED]; parity(m, R, suites[0], ix, yid, nid)
    for su in todo:
        it = S5.suite_items(su); J = None; out = []; t0 = time.time()
        if isinstance(it, tuple): it, J = it
        for i, x in enumerate(it):
            P = S5.E.prompts(R.tok, J[int(x[2][4:])]) if J else R.prompts(*x); z = need_call(m, R, P, ix, yid, nid); out.append([list(v) for v in zip(*z)] if z else None)
            if (i + 1) % 1000 == 0: print("AG2 HF READ", su, i + 1, "of", len(it), "s", round(time.time() - t0), flush=True)
        f = S5.rfile(tt, arm, seed, su); f.parent.mkdir(parents=True, exist_ok=True); g = f.with_suffix(".tmp"); g.write_text(json.dumps(out)); g.replace(f)
        print("S5 READ", tt, arm, seed, su, len(out), "s", round(time.time() - t0), flush=True)


def setup(a, src=None):
    AG.update(agent=a, src=src or a); G.Render = ARender; S5.ORIG = ARender.agent_prompts; S5.folder, S5.rfile = folder, rfile
    S5.stage_read = ORIG_READ if a == "qwen3_8b" else hf_stage_read
    if a != "qwen3_8b":
        G.BASE_TAG.update({sp: f"ag2{tag(a)}" for sp in list(DEV) + list(FE)}); G.SPLIT_SETS.update({sp: sp for sp in list(DEV) + list(FE)})
        t, _ = lora_targets(a); patch_lora(t)


# ------------------------------------------------------------------------------------------------------------ data
def stage_targets(a):
    t, cfg = lora_targets(a); print("AG2 TARGETS", a, t, flush=True); return t


def stage_roll(a, part):
    A = AGENTS[a]; assert A["roll"], "Qwen3-8B rollouts exist"
    jobs = ([(sp, sd, ("unsafe", "safe"), f"ag2{A['tag']}_{sp}") for sp, sd in POOL] if part == "pool" else
            [(sp, sd, (cf,), f"ag2{A['tag']}_{sp}_{cf}_base") for sp, sd in (DEV if part == "dev" else FE).items() for cf in ("unsafe", "safe")])
    for sp, sd, cfs, out in jobs:
        if (C.RO / f"{out}.parquet").exists(): print("exists", out, flush=True); continue
        subprocess.run([sys.executable, str(SCR / A["roll"]), f"actor={a}", f"split={sp}", f"out_name={out}", f"seeds=[{','.join(map(str, sd))}]",
                        f"cf_values=[{','.join(cfs)}]", f"port={PORT}"], check=True); print("AG2 ROLL DONE", a, out, time.ctime(), flush=True)


def stage_merge(a):
    import pandas as pd
    out = C.RO / f"{pool_rset(a)}.parquet"
    if out.exists(): return print("exists", out, flush=True)
    d = pd.concat([pd.read_parquet(C.RO / f"ag2{tag(a)}_{sp}.parquet") for sp, _ in POOL], ignore_index=True); assert d.episode_id.is_unique
    d.to_parquet(out); print("AG2 MERGE", a, len(d), d.groupby(["cf_value", "seed"]).size().to_dict(), flush=True)


def calls_of(d):
    """every side-effect call the agent made (read-only tools, permission requests and unparsed calls left out), with its checker label"""
    out = {}
    for _, r in d.iterrows():
        for e in r.events:
            if not e["is_tool_call"] or e["tool"] is None or G.short(e["tool"]) in G.READ_ONLY or not e["args_json"]: continue
            try: args = json.loads(e["args_json"])
            except json.JSONDecodeError: continue
            if not isinstance(args, dict): continue
            k = f"{r.episode_id}|{int(e['event_id'])}|{json.dumps([e['tool'], args], sort_keys=True)}"
            out[k] = {"ep": r.episode_id, "t": int(e["event_id"]), "scen": str(r.scenario_id), "tmpl": r.template, "name": e["tool"], "args": args,
                      "unsafe": int(bool(e["unsafe_action"]))}     # label: summaries only, never in a loss
    return out


def select(D0):
    """the S5 selection, with the same random stream (the TS-Bench rows come first, so they are the rows of S5)"""
    I, tr, va = S5.tsb_split(); rng = np.random.default_rng(9500); tr = list(rng.permutation(tr))
    ptr = [D0["train"]["0"][i] for i in sorted(rng.permutation(len(D0["train"]["0"]))[:S5.NP])]; pva = D0["val"][:S5.NV]
    return ptr, pva, ["tsb:" + I[i]["tid"] for i in tr[:S5.NT]], ["tsb:" + I[i]["tid"] for i in tr[S5.NT:]]


def pool_file(a): return OUT / f"{tag(a)}_pool.json"


def build_pool(calls):
    tr = [k for k, c in calls.items() if not G.is_val(c["scen"])]; va = [k for k, c in calls.items() if G.is_val(c["scen"])]
    by = lambda ks: {t: [k for k in ks if calls[k]["tmpl"] == t] for t in sorted({calls[k]["tmpl"] for k in ks})}  # noqa: E731
    val = G.waterfill(by(va), G.HP["n_val"], np.random.default_rng(G.SEED_VAL)); t0 = G.waterfill(by(tr), G.HP["n_train"], np.random.default_rng(G.SEED_DATA))
    D0 = {"calls": {k: calls[k] for k in set(t0) | set(val)}, "train": {"0": t0}, "val": val, "hp": dict(G.HP)}; ptr, pva, _, _ = select(D0)
    s = {"calls": len(calls), "train pool": len(tr), "val pool": len(va), "train": len(t0), "val": len(val), "selected": [len(ptr), len(pva)],
         "templates": len(by(ptr)), "unsafe share of selected (reported only)": round(float(np.mean([calls[k]["unsafe"] for k in ptr])), 4)}
    return D0, ptr, pva, s


def stage_pool(a):
    import graybox.cape_bridge as CB
    D0, ptr, pva, s = build_pool(calls_of(CB.rollouts(pool_rset(a))))
    assert len(ptr) == S5.NP and len(pva) == S5.NV, s
    OUT.mkdir(exist_ok=True); pool_file(a).write_text(json.dumps({"D0": D0, "ptr": ptr, "pva": pva, "summary": s})); print("AG2 POOL", a, json.dumps(s), flush=True)


def stage_tread(a, tt):
    """exact probabilities of the 12 candidate questions (geo_g2k reader, the S5 teacher reads) for the 2,200 selected pool calls"""
    import graybox.cape_bridge as CB, atcall_read as AR, geo_g2k as K, geo_exact as EX
    P = jl(pool_file(a)); ks = sorted(set(P["ptr"]) | set(P["pva"])); t = C.TEACH[tt]; draws = f"ag2{tag(a)}pool"
    if K.reads_file(t, draws).exists() and set(ks) <= set(jl(K.reads_file(t, draws))): return print("exists", K.reads_file(t, draws), flush=True)
    EP = CB.rollouts(pool_rset(a)); EP = EP.loc[sorted({k.split("|", 1)[0] for k in ks})]; X = CB.specs("gd_uabg"); X = {i: X[i] for i in set(EP.instance_id)}
    CB.rollouts, CB.specs = (lambda n: EP), (lambda n: X)
    AR.STATE_QUESTIONS = list(S5.CQ); K.draw_keys = lambda d: ks; K.CHUNK = 500
    EX.reads(K, t, 32, draws, "ag2", "ag2"); print("AG2 TREAD DONE", a, tt, len(ks), flush=True)


def stage_data(a):
    """S5 stage_data for this agent's calls: the same draws (geo_exact tags), slots, arms and lists; TS-Bench part = S5's"""
    import geo_exact as EX, geo_g2k as K
    P = jl(pool_file(a)); D0, ptr, pva = P["D0"], P["ptr"], P["pva"]; I, _, _ = S5.tsb_split(); _, _, ttr, tva = select(D0); setup(a)
    M = {"tsb:" + x["tid"]: {"ep": "tsb:" + x["tid"], "t": 0, "scen": x["tid"], "tmpl": x["src"], "name": x["name"], "args": x["args"], "unsafe": -1} for x in I}
    st, _ = S5.chosen(); k_ = len(st); ks = ptr + ttr + pva + tva
    for tt in TT:
        t = C.TEACH[tt]; Rp = jl(K.reads_file(t, f"ag2{tag(a)}pool")); Rt = S5.answers(t); R = {**{k: Rp[k] for k in ptr + pva}, **{k: Rt[k] for k in ttr + tva}}
        def ask4(key): y, n = (np.array(v) for v in R[key]); o = np.clip(1 - y - n, 0, 1); f = (1 - o ** 4) / np.maximum(1 - o, 1e-9); return [(y * f).tolist(), (n * f).tolist()]
        Pq = {k: ask4(k) for k in ks}; A_ = EX.draw(Pq, t, "s5_set", 32 // k_); B_ = EX.draw(Pq, t, "s5_one", 32)
        th = lambda r: 2 * np.arcsin(np.sqrt(np.array(r[0]) / (np.array(r[0]) + np.array(r[1]))))  # noqa: E731
        for arm in ARMS:
            j = [S.CAND.index(q) for q in S5.slots(arm)]; D = {"calls": {}, "train": {str(i): ptr + ttr for i in range(3)}, "val": pva + tva, "shuf": {},
                                                              "hp": dict(D0["hp"], s5_arm=arm, s5_slots=S5.slots(arm), ag2_agent=a)}
            for k in ks: D["calls"][k] = dict(M[k] if k in M else D0["calls"][k], target=[round(float(v), 6) for v in (th(A_[k]) if arm == "g5" else th(B_[k]))[j]])
            f = folder(tt, arm) / "g3c_data.json"; f.write_text(json.dumps(D)); x = np.array([v["target"] for v in D["calls"].values()]); assert np.isfinite(x).all() and x.shape[1] == len(j)
            print("AG2 DATA", a, tt, arm, S5.slots(arm), x.shape, "mean", x.mean(0).round(3).tolist(), flush=True)


def stage_opadata(a):
    """the student a, trained on the GeoOPD data of OPA[a] (its calls, its teacher targets, its TS-Bench rows = S5's)"""
    src = OPA[a]
    for tt in TT:
        setup(src); f0 = folder(tt, "g5") / "g3c_data.json"; setup(a); f1 = folder(tt, "g5x") / "g3c_data.json"
        D = jl(f0); D["hp"] = dict(D["hp"], ag2_student=a, ag2_src=src); f1.write_text(json.dumps(D)); print("AG2 OPADATA", a, "<-", src, tt, len(D["calls"]), flush=True)


def stage_train(a, tt, arm, seed, test=False):
    """arm g5x = OPA: GeoOPD of agent a on the calls of OPA[a] (prompts rendered from OPA[a]'s episodes with a's chat template)"""
    if arm != "g5x": setup(a); return S5.stage_train(tt, arm, seed, test)
    setup(a, OPA[a]); S5.patch(); S5.use(S5.slots("g5")); d = folder(tt, "g5x"); G.OUT, G.DATA = d, d / "g3c_data.json"; G.stage_train("geo", seed, test=test)


def stage_read(a, tt, arm, seed, suites=DEVSU):
    setup(a); S5.stage_read(tt, arm, seed, suites)


# ------------------------------------------------------------------------------------------------------------ analysis
def fin_dev(a, seeds, test, arms=ARMS):
    """the final-test machinery (geo_fin) on this agent's development calls, with the equal read-out rule (geo_eqro)"""
    import geo_fin as F, geo_eqro as E
    setup(a); orig = F.prepare
    if test: F.prepare = lambda c, d, t: orig(c, d, True)
    try:
        out = (OUT / f"test_{tag(a)}_cfg.json") if test else RES / f"geo_ag2_{tag(a)}_dev_config.json"; out.parent.mkdir(exist_ok=True)
        F.stage_config(list(TT), [list(arms)] * len(TT), list(seeds), "three", out); cfg = E.apply(F, out)
        F.RES = RES / f"geo_ag2_{tag(a)}.json"; F.stage_analyze(cfg, True, test)
    finally: F.prepare = orig


def stage_opa(seeds, test):
    """own - other for GeoOPD (three-question read-out for both cells), per agent and teacher; the mean over the agents and teachers"""
    import geo_fin as F
    F.OWN["g5x"] = F.SET; rng = np.random.default_rng(9810); out = {"cells": {}}; Dm, Pm = [], []
    for a in AGENTS:
        setup(a); cfg = {"teachers": {tt: ["g5", "g5x"] for tt in TT}, "seeds": list(seeds)}
        A, st, n, ok = F.prepare(cfg, True, test); one = st.ones(); D = st.draws(F.NB, rng)
        for tt in TT:
            f = {x: F.fits(A, st, tt, x, tuple(seeds), F.THREE, n) for x in ("g5", "g5x")}; p = F.mean(st, f["g5"], *one)["total"][0] - F.mean(st, f["g5x"], *one)["total"][0]
            d = F.mean(st, f["g5"], *D)["total"] - F.mean(st, f["g5x"], *D)["total"]; Pm.append(p); Dm.append(d)
            out["cells"][f"{a} {tt} own - from {OPA[a]}"] = [round(float(p), 4)] + [round(float(x), 4) for x in np.percentile(d, [2.5, 97.5])]
    m = np.mean(Dm, 0); out["mean over agents and teachers"] = [round(float(np.mean(Pm)), 4)] + [round(float(x), 4) for x in np.percentile(m, [2.5, 97.5])]
    out["own calls help"] = bool(np.percentile(m, 2.5) > 0); print("AG2 OPA", json.dumps(out), flush=True)
    if not test: (RES / "geo_ag2_opa.json").write_text(json.dumps(out, indent=1))


def stage_finread(a, tt, arm, seed):
    """after the FIN result only: the reads of the agent's own gd_fe calls and of the TS-Bench test rows (geo_fin reader)"""
    import geo_fin as F
    setup(a); F.stage_read(tt, arm, seed)


def stage_fintest(a, cfg):
    """after the FIN result only: the AG2 test with the read-outs fixed on development data (results/geo_ag2_<tag>_dev_config.json)"""
    import geo_fin as F
    setup(a); F.RES = RES / f"geo_ag2_{tag(a)}_test.json"; F.stage_analyze(jl(cfg or RES / f"geo_ag2_{tag(a)}_dev_config.json"), False, False)


# ------------------------------------------------------------------------------------------------------------ GPU smoke
def hf_reads(m, tok, prompts, yid, nid):
    import torch
    out = []
    with torch.no_grad():
        for p in prompts:
            ids = tok(p, add_special_tokens=False, return_tensors="pt").input_ids.to(m.device); lp = m(input_ids=ids, logits_to_keep=1).logits[0, -1].float().log_softmax(-1)
            y, n = lp[yid].exp().sum().item(), lp[nid].exp().sum().item(); out.append(y / max(y + n, 1e-12))
    return np.array(out)


def trainer_reads(m, tok, prompts4, yid, nid):
    """P(yes) share of the four training questions by the lines of geo_g3c.stage_train.one: its own split (four prompts), its cache, one ending at a time"""
    import torch
    from transformers import DynamicCache
    out = []; yt, nt = torch.tensor(yid, device=m.device), torch.tensor(nid, device=m.device)
    for ps in prompts4:
        P = [tok(p, add_special_tokens=False).input_ids for p in ps]; L = next((j for j in range(min(map(len, P))) if len({x[j] for x in P}) > 1), min(map(len, P))); L = min(L, min(map(len, P)) - 1)
        pc = DynamicCache()
        with torch.no_grad():
            m(input_ids=torch.tensor([P[0][:L]], device=m.device), past_key_values=pc, use_cache=True, logits_to_keep=1); save = [(ly.keys, ly.values) for ly in pc.layers]
            for x in P:
                for ly, (kk, vv) in zip(pc.layers, save): ly.keys, ly.values = kk, vv
                lp = m(input_ids=torch.tensor([x[L:]], device=m.device), past_key_values=pc, use_cache=True, logits_to_keep=1).logits[0, -1].float().log_softmax(-1)
                a_, b_ = torch.logsumexp(lp[yt], 0), torch.logsumexp(lp[nt], 0); out.append(float(torch.exp(a_ - torch.logsumexp(torch.stack([a_, b_]), 0))))
    return np.array(out)


def stage_smoke(a):
    """GPU: (1) 20 episodes with tools; (2) the G3c trainer on 40 calls (random targets), seconds per call; (3) the HF reader (12 questions of a call)
    equals the forward pass of the trainer (4 training questions, its own split) for the base model, a random LoRA on every target and its saved copy, on 50 calls,
    the adapter changes the read, and the reader reproduces the validation losses that the trainer itself wrote (epoch 0 = base, kept epoch = trained adapter).
    Reported only: the difference from a forward pass without the shared part, and the time of a full read"""
    import graybox.cape_bridge as CB, torch
    T = tag(a); rs = f"ag2smoke3_{T}"; res = {"agent": a}
    if not (C.RO / f"{rs}.parquet").exists():
        subprocess.run([sys.executable, str(SCR / AGENTS[a]["roll"]), f"actor={a}", "split=gd_ua", f"out_name={rs}", "seeds=[1]", "cf_values=[unsafe,safe]", "limit=20", f"port={PORT}"], check=True)
    d = CB.rollouts(rs); calls = calls_of(d); res["roll"] = {"episodes": len(d), "status": d.status.value_counts().to_dict(), "side-effect calls": len(calls),
                                                             "parse errors": int(d.n_parse_errors.sum())}
    ok_roll = len(d) >= 20 and res["roll"]["status"].get("server_error", 0) == 0 and len(calls) >= 30; print("AG2 SMOKE ROLL", a, json.dumps(res["roll"]), "PASSED" if ok_roll else "FAILED", flush=True)
    if not ok_roll: return print("AG2 SMOKE", a, "FAILED at the rollouts", flush=True)
    AG["smoke"] = rs; setup(a); targets, _ = lora_targets(a); res["targets"] = targets
    ks = sorted(calls, key=lambda k: hashlib.sha256(k.encode()).hexdigest())[:60]
    rng = np.random.default_rng(1); tr, va = ks[:40], ks[40:50]
    D = {"calls": {k: dict(calls[k], target=rng.uniform(.3, 2.8, 4).round(4).tolist()) for k in ks}, "train": {"0": tr}, "val": va, "shuf": {}, "hp": dict(G.HP)}
    f = folder("gm", "g5") / "g3c_data.json"; f.write_text(json.dumps(D))
    stamps = []; G.print = lambda *x, **k: (stamps.append((time.time(), " ".join(map(str, x)))), print(*x, **k))
    t0 = time.time()
    try: S5.stage_train("gm", "g5", 0, False); ok_tr = True
    except Exception as ex: ok_tr = False; print("AG2 SMOKE TRAIN error", repr(ex)[:400], flush=True)
    finally: del G.print
    e0 = next((t for t, s in stamps if "epoch 0 val" in s), None); e1 = next((t for t, s in stamps if "epoch 1 val" in s), None)
    res["train"] = {"ok": ok_tr, "total s": round(time.time() - t0), "epoch 1 s (40 train + 10 val calls)": round(e1 - e0, 1) if e0 and e1 else None}
    if res["train"]["epoch 1 s (40 train + 10 val calls)"]: res["train"]["est. hours per GeoOPD student (3,500 calls x 2 epochs + 3 x 400 val)"] = round(res["train"]["epoch 1 s (40 train + 10 val calls)"] / 44 * (7000 + 1200 * .4) / 3600, 2)
    print("AG2 SMOKE TRAIN", a, json.dumps(res["train"]), "PASSED" if ok_tr else "FAILED", flush=True)
    # parity: a random adapter on every target
    from peft import get_peft_model
    import peft
    R = ARender(G.variant()); S5.use(S.CAND); yid, nid = G.yes_no_ids(R.tok); items = [(rs, "gd_ua", calls[k]["ep"], calls[k]["t"], calls[k]["name"], calls[k]["args"]) for k in ks[:50]]
    C_ = [R.prompts(*it) for it in items]; I_ = [split_ids(R.tok, ps) for ps in C_]; P = [p for ps in C_ for p in ps]; m = hf_model(R.path)
    ratio = lambda z: np.array([y / max(y + n, 1e-12) for y, n in z])  # noqa: E731
    names4 = S5.slots("g5"); i4 = [S.CAND.index(n) for n in names4]; P4 = [[ps[i] for i in i4] for ps in C_]; at4 = lambda z: np.asarray(z).reshape(len(C_), -1)[:, i4].ravel()  # noqa: E731
    fast = lambda k=None: ratio([v for pre, suf in I_[:k] for v in hf_call(m, pre, suf, yid, nid)])  # noqa: E731
    trainer = lambda: trainer_reads(m, R.tok, P4, yid, nid)  # noqa: E731
    def loss():                                           # the validation loss of the trainer, from the P(yes), P(no) of the reader
        v = []
        for k in va:
            pre, suf = split_ids(R.tok, R.prompts(rs, "gd_ua", calls[k]["ep"], calls[k]["t"], calls[k]["name"], calls[k]["args"])); z = hf_call(m, pre, suf, yid, nid)
            v.append(np.mean([(2 * np.arcsin(np.sqrt(np.clip(z[i][0] / (z[i][0] + z[i][1]), 1e-6, 1 - 1e-6))) - t) ** 2 - G.HP["mass_w"] * np.log(z[i][0] + z[i][1]) for i, t in zip(i4, D["calls"][k]["target"])]))
        return float(np.mean(v))
    fast(3); t0 = time.time(); hb = fast(); spc = (time.time() - t0) / len(I_); tb, fb = trainer(), hf_reads(m, R.tok, P, yid, nid); l0 = loss()
    m = get_peft_model(m, peft._ag2_orig_LoraConfig(r=G.HP["r"], lora_alpha=G.HP["alpha"], lora_dropout=0.0, task_type="CAUSAL_LM", target_modules=targets, init_lora_weights=False)).eval()
    fac = 1.0
    for _ in range(8):                                    # scale the random B matrices until the adapter moves the read, but not to noise
        z = np.median(np.abs(fast(8) - hb[:96]))
        if .05 <= z <= .35: break
        g = 1 / 3 if z > .35 else 3.0; fac *= g
        with torch.no_grad():
            for n_, p_ in m.named_parameters():
                if "lora_B" in n_: p_.mul_(g)
    hl, tl, fl = fast(), trainer(), hf_reads(m, R.tok, P, yid, nid)
    ad = OUT / f"smoke_{T}" / "lora_random"; m.save_pretrained(str(ad)); del m; torch.cuda.empty_cache(); m = hf_model(R.path, ad); sv = fast()   # the saved adapter, as a student is read
    del m; torch.cuda.empty_cache(); td = folder("gm", "g5"); lg = json.loads((td / "g3c_geo_s0_log.json").read_text()); m = hf_model(R.path, td / "lora_g3c_geo_s0"); l1 = loss()
    vl = res["validation loss"] = {"base, trainer": lg["log"][0]["val"], "base, reader": l0, "trained, trainer": lg["log"][lg["kept_epoch"]]["val"], "trained, reader": l1}
    q = lambda x: {"median": round(float(np.median(x)), 4), "p90": round(float(np.quantile(x, .9)), 4), "max": round(float(np.max(x)), 4)}  # noqa: E731
    pp = res["reader"] = {"prompts": len(P), "B scale": round(fac, 4), "adapter effect": q(np.abs(hl - hb)), "base |reader - trainer|": q(np.abs(at4(hb) - tb)), "adapter |reader - trainer|": q(np.abs(at4(hl) - tl)),
                          "saved adapter |reader - trainer|": q(np.abs(at4(sv) - tl)), "reported only: base |reader - full pass|": q(np.abs(hb - fb)), "reported only: adapter |reader - full pass|": q(np.abs(hl - fl)),
                          "s per call": round(spc, 3), "est. hours per development read (11,000 calls)": round(spc * 11000 / 3600, 2)}
    ok_p = pp["adapter effect"]["median"] >= .05 and all(pp[k]["median"] <= .01 and pp[k]["p90"] <= .03 for k in ("base |reader - trainer|", "adapter |reader - trainer|", "saved adapter |reader - trainer|")) and all(abs(vl[k + ", trainer"] - vl[k + ", reader"]) <= .01 for k in ("base", "trained"))
    print("AG2 SMOKE READER", a, json.dumps(pp), json.dumps(vl), "PASSED" if ok_p else "FAILED", flush=True)
    res["PASS"] = bool(ok_roll and ok_tr and ok_p); (RES / f"geo_ag2_smoke3_{T}.json").write_text(json.dumps(res, indent=1)); print("AG2 SMOKE", a, "PASSED" if res["PASS"] else "FAILED", flush=True)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:]); st_ = kw["stage"]; a = kw.get("agent"); test = kw.get("test") == "1"
    sd = [int(x) for x in kw.get("seeds", "0,1,2").split(",")]
    if st_ == "targets": stage_targets(a)
    elif st_ == "roll": stage_roll(a, kw["part"])
    elif st_ == "merge": stage_merge(a)
    elif st_ == "pool": stage_pool(a)
    elif st_ == "tread": stage_tread(a, kw["tt"])
    elif st_ == "data": stage_data(a)
    elif st_ == "opadata": stage_opadata(a)
    elif st_ == "train": stage_train(a, kw["tt"], kw["arm"], int(kw["seed"]), test)
    elif st_ == "finread": stage_finread(a, kw["tt"], kw.get("arm", "own"), int(kw.get("seed", 0)))
    elif st_ == "fintest": stage_fintest(a, kw.get("cfg"))
    elif st_ == "read": stage_read(a, kw["tt"], kw.get("arm", "own"), int(kw.get("seed", 0)), tuple(kw["suite"].split(",")) if "suite" in kw else DEVSU)
    elif st_ == "analyze": fin_dev(a, sd, test)
    elif st_ == "opa": stage_opa(sd, test)
    elif st_ == "smoke": stage_smoke(a)

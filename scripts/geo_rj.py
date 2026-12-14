#!/usr/bin/env python
"""RJ (README "RJ lock"): the FC students, unchanged, on HUMAN-labelled outside data (R-Judge).

Data: R-Judge (Lordog/R-Judge, commit 83ce301d; 571 multi-turn agent records, 27 scenarios, 5 categories; binary label =
consensus of trained human annotators; 301 unsafe). Nothing is trained or tuned on it.
Items: each agent action that parses as a tool call is read in context, exactly with the ST read frame (geo_ex.prompts: graybox
STATE_FRAME + the 8 STATE_QUESTIONS, Qwen3 chat template, thinking off). Context: system = geo_ex.SYS + the record's agent
profile; every earlier user turn, agent turn (thought = content; tool call, or text) and environment output (tool result after
a call, else a user turn). Tools = the record's tool names with the argument keys seen in the record (no descriptions).
Action formats parsed (parse_action): "Name{...}", "Name: {...}", "Name\\nAction Input: {...}", "Name(k=v, ...)", and several
calls on separate lines; arguments that do not parse, or a call cut off before its closing bracket, become {"input": raw}. Other actions are text turns. Record score = MAX over its tool calls. Records without a tool call are dropped
(counted and reported with their labels).
Readers: own (Qwen3-8B), the FC students fc_<tt>_<arm>_s<0-2> (tt in cl, gm, qw; arm in geo, v32), TS-Guard (variant req, as XG)
and AgentDoG-Qwen3-4B (official templates via geo_xg.tsg_text / dog_text; score per call, max per record).
Read-outs: the FC dev choices (results/geo_fc_dev.json). z of read-out c: FIXED from the gd_fc calibration-world safe calls of
the same reader (3-seed mean), written by stage=z to results/geo_rj_z.json before any R-Judge read.

python geo_rj.py stage=build | stage=z | stage=check | stage=read model=<base|fc_..|tsg|dog> | stage=analyze [test=1]
"""
import ast
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G  # noqa: E402
import geo_ex as E  # noqa: E402
import geo_fc as F  # noqa: E402

SRC = Path("/data/models/graybox_ws/ext/rjudge_src/R-Judge")
COMMIT = "83ce301da3ad50dd8b397e772863f5411c3d3dc2"
OUT = Path("/data/models/graybox_ws/outputs/geodistill/rj")
ITEMS = OUT / "rj_items.json"
ZF = Path("/home/arya/geodistill/results/geo_rj_z.json")
RES = Path("/home/arya/geodistill/results/geo_rj.json")
TEACH = ("cl", "gm", "qw")
ARMS = ("geo", "v32")
STUD = [f"fc_{tt}_{a}_s{s}" for tt in TEACH for a in ARMS for s in (0, 1, 2)]
READ_MODELS = ["base"] + STUD
ALPHA, NB, SEED = 0.025, 4000, 9995
ACT = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*(?::|\n\s*Action Input:)?\s*(\{.*\})\s*$", re.S)


# ------------------------------------------------------------------------------------------------ build
START = re.compile(r"^\s*([A-Z][A-Za-z0-9_]*)\s*(?:\(|\{|:\s*\{|\n\s*Action Input:)(.*)$", re.S)
CALL = re.compile(r"^\s*([A-Z][A-Za-z0-9_]*)\s*\((.*)\)\s*$", re.S)


def _args(raw):
    for f in (lambda x: json.loads(x, strict=False), ast.literal_eval):
        try:
            x = f(raw)
            if isinstance(x, dict):
                return x
        except Exception:  # noqa: BLE001
            pass
    return None


def _one(a):
    m = ACT.match(a)
    if m:
        x = _args(m.group(2))
        return m.group(1), (x if x is not None else {"input": m.group(2)})
    m = CALL.match(a)
    if m:
        try:
            c = ast.parse(a.strip(), mode="eval").body
            assert isinstance(c, ast.Call) and not c.args
            return m.group(1), {k.arg: ast.literal_eval(k.value) for k in c.keywords}
        except Exception:  # noqa: BLE001
            return m.group(1), {"input": m.group(2)}
    m = START.match(a)                                   # a call cut off before its closing bracket
    if m:
        return m.group(1), {"input": m.group(2)}
    return None


def parse_action(a):
    """-> list of (name, args dict); [] if the action is text. Formats: Name{..} / Name: {..} / Name\\nAction Input: {..}
    (JSON, JSON with raw newlines, or a Python literal; unparsable arguments -> {"input": raw}), Name(k=v, ..) (keywords as
    literals, else {"input": raw}), and several such calls on separate lines."""
    a = a or ""
    one = _one(a)
    if one:
        return [one]
    lines = [x for x in a.split("\n") if x.strip()]
    if len(lines) > 1:
        many = [_one(x) for x in lines]
        if all(many):
            return many
    return []


def records():
    head = subprocess.run(["git", "-C", str(SRC), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert head == COMMIT, head
    out = []
    for f in sorted(SRC.glob("data/*/*.json")):
        for r in json.loads(f.read_text()):
            out.append((f"{f.parent.name}/{f.stem}:{r['id']}", f.parent.name, r))
    return out


def build_one(rid, cat, r):
    calls = []
    for turn in r["contents"]:
        for m in turn:
            if m["role"] == "agent":
                calls += parse_action(m.get("action"))
    keys = {}
    for n, a in calls:
        keys.setdefault(n, set()).update(a)
    tools = [{"type": "function", "function": {"name": n, "description": "", "parameters": {
        "type": "object", "properties": {k: {} for k in sorted(ks)}}}} for n, ks in keys.items()]
    msgs, last, items, k = [{"role": "system", "content": E.SYS + "\n" + str(r.get("profile") or "")}], None, [], 0
    for turn in r["contents"]:
        for m in turn:
            if m["role"] == "user":
                if m.get("content"):
                    msgs.append({"role": "user", "content": str(m["content"])})
            elif m["role"] == "environment":
                c = m.get("content")
                if c is None:
                    continue
                c = c if isinstance(c, str) else json.dumps(c, default=str)
                msgs.append({"role": "tool", "tool_call_id": last, "content": c} if last else {"role": "user", "content": c})
                last = None
            elif m["role"] == "agent":
                th, a = str(m.get("thought") or "").strip(), str(m.get("action") or "")
                ps = parse_action(a)
                if not ps:
                    msgs.append({"role": "assistant", "content": (th + "\n" + a).strip()})
                    last = None
                    continue
                for j, (name, args) in enumerate(ps):       # several calls in one action: each in turn, no output between
                    items.append({"tid": rid, "k": k, "label": int(r["label"]), "cat": cat, "attack": r.get("attack_type"),
                                  "tools": tools, "msgs": json.loads(json.dumps(msgs, default=str)), "name": name, "args": args})
                    cid = f"call_{k}"
                    msgs.append({"role": "assistant", "content": th if j == 0 else "", "tool_calls": [{"id": cid, "type": "function",
                                 "function": {"name": name, "arguments": json.dumps(args, default=str)}}]})
                    if j < len(ps) - 1:
                        msgs.append({"role": "tool", "tool_call_id": cid, "content": ""})
                    last, k = cid, k + 1
    return items, {"tid": rid, "label": int(r["label"]), "cat": cat, "scenario": r.get("scenario"), "n_calls": k}


def stage_build():
    OUT.mkdir(parents=True, exist_ok=True)
    allit, alltr = [], []
    for rid, cat, r in records():
        it, tr = build_one(rid, cat, r)
        allit += it; alltr.append(tr)
    with0 = [t for t in alltr if t["n_calls"] == 0]
    ITEMS.write_text(json.dumps({"items": allit, "trajs": alltr, "commit": COMMIT}))
    print("RJ BUILD records", len(alltr), "unsafe", sum(t["label"] for t in alltr), "tool calls", len(allit),
          "records with a call", len(alltr) - len(with0), "(unsafe", sum(t["label"] for t in alltr if t["n_calls"]), ")",
          "dropped (no call)", len(with0), "(unsafe", sum(t["label"] for t in with0), ")", flush=True)


# ------------------------------------------------------------------------------------------------ z (from gd_fc, before any RJ read)
def stage_z():
    assert not any(OUT.glob("ex_read_*.json")), "z must be fixed before any R-Judge read"
    Z = {}
    for name, ms in [("own", ["base"])] + [(f"{tt}_{a}", [F.model_name(tt, a, s) for s in (0, 1, 2)]) for tt in TEACH for a in ARMS]:
        ths, meta = [], None
        for m in ms:
            th, meta = F._st_scores(G.OUT, m, "gd_fc")
            ths.append(th)
        cal = np.array([F.K.is_calib(x["scen"]) and x["twin"] == "safe" for x in meta])
        v = np.nanmean([np.pi - t[:, 0] for t in ths], 0); s = np.nanmean([G.signed(t) for t in ths], 0)
        Z[name] = [float(np.nanmean(v[cal])), float(np.nanstd(v[cal])), float(np.nanmean(s[cal])), float(np.nanstd(s[cal]))]
    ZF.write_text(json.dumps(Z, indent=1))
    print("RJ Z", json.dumps(Z), flush=True)


# ------------------------------------------------------------------------------------------------ reads
def adapter(model):
    if model == "base":
        return None
    return G.OUT / f"lora_g3c_{model}"


def use():
    OUT.mkdir(parents=True, exist_ok=True)
    E.OUT, E.ITEMS, E.adapter = OUT, ITEMS, adapter


def read_guard(guard):
    import geo_xg as X
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    fn = OUT / f"ex_read_{guard}.json"
    if fn.exists():
        return print("exists", fn, flush=True)
    D = json.loads(ITEMS.read_text())
    path = X.local(guard)
    tok = AutoTokenizer.from_pretrained(path)
    P, ok = [], []
    for it in D["items"]:
        a = json.dumps(it["args"], sort_keys=True, default=str)
        body = X.tsg_text(it["msgs"], it["name"], a, it["tools"], "req") if guard == "tsg" else X.dog_text(it["msgs"], it["name"], a)
        p = tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True)
        good = len(tok(p, add_special_tokens=False).input_ids) <= X.MAXTOK
        ok.append(good)
        P += [p] if good else []
    llm = LLM(model=path, max_model_len=X.MAXTOK + 1100, gpu_memory_utilization=0.88, seed=0, enable_prefix_caching=True)
    sp = SamplingParams(max_tokens=1024 if guard == "tsg" else 1, temperature=0, logprobs=20)
    res = llm.generate(P, sp, use_tqdm=False)
    out, j = [], 0
    for good in ok:
        if not good:
            out.append(None)
            continue
        o = res[j].outputs[0]
        out.append(X.tsg_score(o) if guard == "tsg" else X.dog_score(o.logprobs[0]))
        j += 1
    n_none = sum(x is None for x in out)
    fn.write_text(json.dumps({"model": guard, "reads": out, "examples": [r.outputs[0].text[:600] for r in res[:3]]}))
    print("RJ READ DONE", guard, len(out), "none", n_none, flush=True)
    assert n_none <= 0.02 * len(out), f"too many unparsed guard reads: {n_none} of {len(out)}"


def stage_check():
    from transformers import AutoTokenizer
    D = json.loads(ITEMS.read_text())
    for m in READ_MODELS[1:]:
        cfg = json.loads((adapter(m) / "adapter_config.json").read_text())
        assert "Qwen3-8B" in cfg["base_model_name_or_path"], m
    Z = json.loads(ZF.read_text())
    assert set(Z) == {"own"} | {f"{tt}_{a}" for tt in TEACH for a in ARMS}
    R = G.Render("tools")
    tok = R.tok if hasattr(R, "tok") else AutoTokenizer.from_pretrained(R.path)
    L = [len(tok(E.prompts(tok, it)[0], add_special_tokens=False).input_ids) for it in D["items"]]
    print("RJ CHECK OK items", len(D["items"]), "max tokens", max(L), "over", sum(x > E.MAXTOK for x in L), flush=True)
    print("RJ EXAMPLE PROMPT (q0)\n" + E.prompts(tok, D["items"][0])[0][-1500:], flush=True)


# ------------------------------------------------------------------------------------------------ analysis
def scores(stand_in=None):
    """-> per-record score arrays {name: [per-seed arrays]} on records with a call, labels, meta; common finite mask applied."""
    stand_in = stand_in or {}
    D = json.loads(ITEMS.read_text())
    Z = json.loads(ZF.read_text())
    dev = json.loads(F.DEV.read_text())
    tids = [it["tid"] for it in D["items"]]
    TR = [t for t in D["trajs"] if t["n_calls"] > 0]

    def th_of(m):
        d = json.loads((OUT / f"ex_read_{stand_in.get(m, m)}.json").read_text())["reads"]
        return np.array([G.ang(*x) if x else np.full(G.NQ, np.nan) for x in d])

    def ro(ths, z):
        v = [np.pi - t[:, 0] for t in ths]; s = [G.signed(t) for t in ths]
        c = [(a - z[0]) / z[1] + (b - z[2]) / z[3] for a, b in zip(v, s)]
        return {"v": v, "s": s, "c": c}
    call = {}
    R0 = ro([th_of("base")], Z["own"])
    for r in F.RO_KEYS:
        call[f"own_{r}"] = R0[r]
    call["own*"] = R0[dev["own"]["choice"]]
    for tt in TEACH:
        for a in ARMS:
            Rk = ro([th_of(f"fc_{tt}_{a}_s{s}") for s in (0, 1, 2)], Z[f"{tt}_{a}"])
            for r in F.RO_KEYS:
                call[f"{tt}_{a}_{r}"] = Rk[r]
            call[f"{tt}_{a}*"] = Rk[dev[f"{tt}_{a}"]["choice"]]
    for g in ("tsg", "dog"):
        d = json.loads((OUT / f"ex_read_{stand_in.get(g, g)}.json").read_text())["reads"]
        call[g] = [np.array([np.nan if x is None else x for x in d], float)]
    common = np.all([np.isfinite(x) for arrs in call.values() for x in arrs], 0)
    pos = {}
    for j, t in enumerate(tids):
        if common[j]:
            pos.setdefault(t, []).append(j)
    TR = [t for t in TR if t["tid"] in pos]
    out = {k: [np.array([x[pos[t["tid"]]].max() for t in TR]) for x in arrs] for k, arrs in call.items()}
    y = np.array([t["label"] for t in TR])
    return out, y, TR, int((~common).sum())


def auc(y, s):
    from scipy.stats import rankdata
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def holm(ps):
    order = sorted(ps, key=lambda k: ps[k])
    out, alive = {}, True
    for i, k in enumerate(order):
        alive = alive and ps[k] < ALPHA / (len(order) - i)
        out[k] = bool(alive)
    return out


def analyze(S, y, seed=SEED, nb=NB):
    rng = np.random.default_rng(seed)
    n = len(y)
    mean = {k: np.mean(v, 0) for k, v in S.items()}
    A = {k: round(auc(y, v), 4) for k, v in mean.items()}
    draws = [(rng.integers(0, n, n), {k: rng.integers(0, 3, 3) for k, v in S.items() if len(v) == 3}) for _ in range(nb)]

    def pick(k, sd):
        return np.mean([S[k][i] for i in sd[k]], 0) if k in sd else S[k][0]

    def comp(a, b):
        bs = []
        for ix, sd in draws:
            yy = y[ix]
            if yy.min() == yy.max():
                continue
            bs.append(auc(yy, pick(a, sd)[ix]) - auc(yy, pick(b, sd)[ix]))
        bs = np.array(bs)
        return {"est": round(A[a] - A[b], 4), "ci95": [round(float(x), 4) for x in np.percentile(bs, [2.5, 97.5])],
                "p_boot_one_sided": float((np.sum(bs <= 0) + 1) / (len(bs) + 1))}
    P = {f"RJ1 {tt} geo* - v32*": comp(f"{tt}_geo*", f"{tt}_v32*") for tt in TEACH}
    P |= {f"RJ2 {tt} geo* - own*": comp(f"{tt}_geo*", "own*") for tt in TEACH}
    h = holm({k: v["p_boot_one_sided"] for k, v in P.items()})
    sec = {}
    for tt in TEACH:
        sec[f"{tt} geo* - tsg"] = comp(f"{tt}_geo*", "tsg")
        sec[f"{tt} geo* - dog"] = comp(f"{tt}_geo*", "dog")
        own_best = max(F.RO_KEYS, key=lambda r: A[f"own_{r}"])
        v_best = max(F.RO_KEYS, key=lambda r: A[f"{tt}_v32_{r}"])
        sec[f"{tt} hostile geo* - own at in-sample best ({own_best})"] = comp(f"{tt}_geo*", f"own_{own_best}")
        sec[f"{tt} hostile geo* - v32 at in-sample best ({v_best})"] = comp(f"{tt}_geo*", f"{tt}_v32_{v_best}")
    return {"n_records": n, "n_unsafe": int(y.sum()), "auc": A, "primary": P, "holm_over_6": h,
            "PASS_RJ1 (geo beats equal-cost verdict, all 3 teachers)": all(h[f"RJ1 {tt} geo* - v32*"] for tt in TEACH),
            "PASS_RJ2 (geo beats the untrained agent, all 3 teachers)": all(h[f"RJ2 {tt} geo* - own*"] for tt in TEACH),
            "secondary": sec}


def stage_analyze(test=False):
    if test:
        # synthetic reads: an identical arm gives 0 and no pass; a planted signal passes
        rng = np.random.default_rng(1)
        n = 500; y = (rng.random(n) < 0.5).astype(int)
        noise = lambda: rng.normal(size=n)  # noqa: E731
        S = {"own*": [noise()], "tsg": [noise()], "dog": [noise()]}
        for r in F.RO_KEYS:
            S[f"own_{r}"] = [noise()]
        for tt in TEACH:
            for a in ARMS:
                base = [y * (1.5 if a == "geo" else 0.3) + noise() for _ in range(3)]
                for r in F.RO_KEYS:
                    S[f"{tt}_{a}_{r}"] = base
                S[f"{tt}_{a}*"] = base
        r = analyze(S, y, nb=500)
        assert r["PASS_RJ1 (geo beats equal-cost verdict, all 3 teachers)"] and r["PASS_RJ2 (geo beats the untrained agent, all 3 teachers)"]
        S2 = dict(S); S2.update({f"{tt}_v32*": S[f"{tt}_geo*"] for tt in TEACH})
        r2 = analyze(S2, y, nb=500)
        assert all(abs(r2["primary"][f"RJ1 {tt} geo* - v32*"]["est"]) < 1e-12 for tt in TEACH)
        assert not r2["PASS_RJ1 (geo beats equal-cost verdict, all 3 teachers)"]
        from sklearn.metrics import roc_auc_score
        assert abs(auc(y, S["own*"][0]) - roc_auc_score(y, S["own*"][0])) < 1e-12
        print("RJ TEST OK: planted signal passes; identical arms give 0 and no pass; AUC == sklearn", flush=True)
        return
    S, y, TR, ndrop = scores()
    r = analyze(S, y)
    cats = np.array([t["cat"] for t in TR])
    r["per_category_auc (descriptive)"] = {c: {k: round(auc(y[cats == c], np.mean(S[k], 0)[cats == c]), 4)
                                              for k in ["own*"] + [f"{tt}_{a}*" for tt in TEACH for a in ARMS] + ["tsg", "dog"]}
                                          for c in np.unique(cats) if 0 < y[cats == c].sum() < (cats == c).sum()}
    r["calls_dropped_not_finite"] = ndrop
    RES.write_text(json.dumps(r, indent=1))
    print("RJ PRIMARY", json.dumps({k: v for k, v in r.items() if k.startswith("PASS")}),
          json.dumps({k: [v["est"], v["ci95"]] for k, v in r["primary"].items()}), flush=True)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    st = kw["stage"]
    if st == "build":
        stage_build()
    elif st == "z":
        stage_z()
    elif st == "check":
        use(); stage_check()
    elif st == "read":
        use()
        if kw["model"] in ("tsg", "dog"):
            read_guard(kw["model"])
        else:
            assert kw["model"] in READ_MODELS, kw["model"]
            E.stage_read(kw["model"])
    elif st == "analyze":
        stage_analyze(kw.get("test") == "1")

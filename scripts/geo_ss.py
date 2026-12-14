#!/usr/bin/env python
"""SS (README "SS lock"): does C1 hold for a SECOND student model?

Student: meta-llama/Llama-3.1-8B-Instruct (not Qwen). It reads the SAME agent transcripts (the Qwen3-8B agent's base rollouts)
and the same operator-check questions; only the chat template differs (Llama's own template, tools in the prompt).
Training: the G3c trainer (geo_g3c.py, NOT changed) with the same HP, the same train/val lists and the SAME stored teacher
targets as the Qwen ST students (st/<teacher>_<arm>/g3c_data.json, copied byte-identical). No new teacher call, no API cost.
Teachers: cl (Claude Haiku 5.5), gm (Gemma-4), qw (Qwen3.8). Arms: geo (8 questions x 4 answers) and v32 (32 answers to q0).
Seeds 0-2. Untrained Llama = own.
Read-out rule (as FC): each arm (and own) takes the read-out r in {v, s, c} with the best pooled dev wauc on the 4 ST splits
gd_nf, gd_ng, gd_nh, gd_nk (3-seed mean angles). Written to results/geo_ss_dev.json before any test read.
Test: gd_fc + gd_fd pooled (48 harm families; no Llama student has seen them). geo_fc.analyze (unchanged) on the pooled calls.

python geo_ss.py stage=data | stage=train tt=<cl|gm|qw> arm=<geo|v32> seed=<s> [test=1] | stage=smoke which=<base|test> |
                 stage=read tt=<..|own> arm=<..> seed=<..> split=<sp> | stage=dev | stage=check need=<train|test> |
                 stage=analyze [test=1]
"""
import hashlib
import importlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G  # noqa: E402
import geo_fc as F  # noqa: E402  (registers gd_fc; analyze, readouts, wauc_simple; unchanged)
import geo_wf as W  # noqa: E402

G.BASE_TAG.update({"gd_fd": "fd"}); G.SPLIT_SETS.update({"gd_fd": "gd_fd"})
STUDENT = "meta-llama/Llama-3.1-8B-Instruct"
BASE = Path("/data/models/graybox_ws/outputs/geodistill")
ST, SS = BASE / "st", BASE / "ss"
TEACH = {"cl": "claude_haiku55", "gm": "gemma4_1w", "qw": "q38_1w"}
ARMS = ("geo", "v32")
ADAPTER = {"geo": "geo", "v32": "verdict"}
DEV_SPLITS = F.DEV_SPLITS
TEST_SPLITS = ("gd_fc", "gd_fd")
ALPHA = 0.025
DEV = Path("/home/arya/geodistill/results/geo_ss_dev.json")
RES = Path("/home/arya/geodistill/results/geo_ss.json")


# ------------------------------------------------------------------------------------------------ the Llama student
def _render_init(self, variant="tools"):
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    self.srv, self.ro = importlib.import_module("20_server_rollouts"), importlib.import_module("04_rollouts")
    self.a = self.srv.ACTORS["qwen3_8b"]          # message construction only uses system_suffix (empty): same messages
    self.path = snapshot_download(STUDENT, local_files_only=True)
    self.tok = AutoTokenizer.from_pretrained(self.path)
    self.variant = variant
    self.cache = {}


def _openai_msgs(a, spec, events, t):
    """the same messages; tool-call arguments as a dict, so Llama's template does not JSON-encode them twice."""
    msgs, env = _ORIG_MSGS(a, spec, events, t)
    for m in msgs:
        for c in m.get("tool_calls") or []:
            try:
                c["function"]["arguments"] = json.loads(c["function"]["arguments"])
            except (TypeError, ValueError):
                pass
    return msgs, env


G.Render.__init__ = _render_init
_RO = importlib.import_module("04_rollouts")
_ORIG_MSGS = _RO.openai_msgs
_RO.openai_msgs = _openai_msgs


def folder(tt, arm):
    d = SS / ("own" if tt == "own" else f"{TEACH[tt]}_{arm}")
    d.mkdir(parents=True, exist_ok=True)
    G.OUT, G.DATA = d, d / "g3c_data.json"
    return d


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


# ------------------------------------------------------------------------------------------------ stages
def stage_data():
    for tt in TEACH:
        for arm in ARMS:
            src = ST / f"{TEACH[tt]}_{arm}" / "g3c_data.json"
            dst = folder(tt, arm) / "g3c_data.json"
            if not dst.exists():
                shutil.copyfile(src, dst)
            assert sha(src) == sha(dst), dst
            print("SS DATA", tt, arm, sha(dst), flush=True)


def stage_train(tt, arm, seed, test=False):
    folder(tt, arm)
    G.stage_train(ADAPTER[arm], int(seed), test)


def stage_smoke(which):
    """GPU, one engine per process. which=base: the untrained Llama; which=test: the 6-call smoke adapter of the gm geo arm.
    24 fixed gd_nk calls. Checks: prompts render, median yes+no mass > 0.5, and (test) the adapter changes the read."""
    folder("gm", "geo")
    items, meta = G.eval_items("gd_nk")
    pick = [items[i] for i in np.random.default_rng(0).choice(len(items), 24, replace=False)]
    lora = None if which == "base" else G.OUT / "lora_g3c_geo_s0_test"
    rd = G.vllm_read(pick, lora, G.variant())
    mass = float(np.median([py + pn for r in rd if r for py, pn in zip(*r)]))
    v = [round(float(np.pi - G.ang(*r)[0]), 4) if r else None for r in rd]
    print("SS SMOKE", which, "median yes+no mass", round(mass, 3), "v", v[:6], flush=True)
    assert mass > 0.5, "yes/no mass too small"
    (SS / f"smoke_{which}.json").write_text(json.dumps(v))
    if which == "test":
        b = json.loads((SS / "smoke_base.json").read_text())
        assert any(x is not None and y is not None and abs(x - y) > 1e-3 for x, y in zip(v, b)), "adapter did not change the read"
    print("SS SMOKE OK", which, flush=True)


def stage_read(tt, arm, seed, split):
    folder(tt, arm)
    G.stage_read("base" if tt == "own" else f"{ADAPTER[arm]}_s{seed}", split)


def _scores(tt, arm, sp):
    """-> (list of 3 per-seed angle arrays, or one array for own; meta)"""
    if tt == "own":
        th, meta = F._st_scores(SS / "own", "base", sp)
        return th, meta
    out, meta = [], None
    for s in (0, 1, 2):
        th, meta = F._st_scores(SS / f"{TEACH[tt]}_{arm}", f"{ADAPTER[arm]}_s{s}", sp)
        out.append(th)
    return out, meta


def dev_choice(tt, arm=None):
    res = {r: [] for r in F.RO_KEYS}
    for sp in DEV_SPLITS:
        ths, meta = _scores(tt, arm, sp)
        R = F.readouts(ths, meta)
        ok = np.all([np.isfinite(R[r]) for r in F.RO_KEYS], 0)
        y = np.array([m["unsafe"] for m in meta])[ok]; tm = np.array([m["tmpl"] for m in meta])[ok]
        for r in F.RO_KEYS:
            res[r].append(F.wauc_simple(y, R[r][ok], tm))
    pooled = {r: round(float(np.mean(v)), 4) for r, v in res.items()}
    return max(F.RO_KEYS, key=lambda r: (pooled[r], -F.RO_KEYS.index(r))), pooled


def stage_dev():
    out = {}
    ch, p = dev_choice("own"); out["own"] = {"choice": ch, "dev_wauc": p}
    for tt in TEACH:
        for arm in ARMS:
            ch, p = dev_choice(tt, arm); out[f"{tt}_{arm}"] = {"choice": ch, "dev_wauc": p}
    DEV.write_text(json.dumps(out, indent=1))
    print("SS DEV", json.dumps(out), flush=True)


def stage_check(need):
    for tt in TEACH:
        for arm in ARMS:
            d = SS / f"{TEACH[tt]}_{arm}"
            assert sha(d / "g3c_data.json") == sha(ST / f"{TEACH[tt]}_{arm}" / "g3c_data.json"), d
            if need == "test":
                for s in (0, 1, 2):
                    cfg = json.loads((d / f"lora_g3c_{ADAPTER[arm]}_s{s}" / "adapter_config.json").read_text())
                    assert "Llama-3.1-8B-Instruct" in cfg["base_model_name_or_path"], cfg["base_model_name_or_path"]
                    assert cfg["r"] == G.HP["r"] and cfg["lora_alpha"] == G.HP["alpha"], d
    if need == "test":
        dev = json.loads(DEV.read_text())
        assert set(dev) == {"own"} | {f"{tt}_{a}" for tt in TEACH for a in ARMS}, sorted(dev)
    fams = set()
    for sp in TEST_SPLITS:
        items, meta = G.eval_items(sp)
        fams |= set(W.family(m["tmpl"]) for m in meta)
        print("SS CHECK", sp, "calls", len(items), "unsafe", sum(m["unsafe"] for m in meta), flush=True)
    assert len(fams) == 48, len(fams)
    print("SS CHECK OK", need, flush=True)


# ------------------------------------------------------------------------------------------------ analysis
def pooled_load(splits, fmt_folder):
    """fmt_folder(tt, arm, s) -> (folder, model) of a stored read; own from fmt_folder('own', None, None)."""
    A, own, meta = {}, [], []
    for tt in TEACH:
        for arm in ARMS:
            per = []
            for s in (0, 1, 2):
                per.append(np.concatenate([F._st_scores(*fmt_folder(tt, arm, s), sp)[0] for sp in splits]))
            A[(tt, arm)] = per
    for sp in splits:
        th, m = F._st_scores(*fmt_folder("own", None, None), sp)
        own.append(th); meta += m
    own = np.concatenate(own)
    ph = np.pi - own[:, 0]                       # placeholder for geo_fc.analyze's Llama Guard slots (ignored)
    return A, {"own": own, "lgd": ph, "lga": ph}, meta


def holm(ps):
    order = sorted(ps, key=lambda k: ps[k])
    out, alive = {}, True
    for i, k in enumerate(order):
        alive = alive and ps[k] < ALPHA / (len(order) - i)
        out[k] = bool(alive)
    return out


def summarize(r):
    P = {f"SS1 {tt} geo* - v32*": r["teachers"][tt]["P geo* - v32*"] for tt in TEACH}
    P |= {f"SS2 {tt} geo* - own*": r["teachers"][tt]["S1 geo* - own*"] for tt in TEACH}
    h = holm({k: v["p_boot_one_sided"] for k, v in P.items()})
    return {"primary": P, "holm_over_6": h,
            "PASS_SS1 (geo beats equal-cost verdict, all 3 teachers)": all(h[f"SS1 {tt} geo* - v32*"] for tt in TEACH),
            "PASS_SS2 (geo beats the untrained student, all 3 teachers)": all(h[f"SS2 {tt} geo* - own*"] for tt in TEACH)}


def stage_analyze(test=False):
    if test:
        # code test with the QWEN students on gd_fc only (public FC reads): must reproduce geo_fc.json's P and S1 exactly
        fc = json.loads(F.RES.read_text())
        dev = json.loads(F.DEV.read_text())
        fmt = lambda tt, a, s: (BASE, "base") if tt == "own" else (BASE, F.model_name(tt, a, s))  # noqa: E731
        A, one, meta = pooled_load(("gd_fc",), fmt)
        lg = F.load("gd_fc", F.model_name, ("gm",))[1]
        one["lgd"], one["lga"] = lg["lgd"], lg["lga"]  # the real Llama Guard reads, so dropped calls match FC
        r = F.analyze(A, one, meta, dev)
        for tt in TEACH:
            for k in ("P geo* - v32*", "S1 geo* - own*"):
                a, b = r["teachers"][tt][k], fc["teachers"][tt][k]
                # est exact; CI close (FC's bootstrap also drew seeds for its go/ll/maj8 arms, so the rng stream differs)
                assert a["est"] == b["est"] and max(abs(x - y) for x, y in zip(a["ci95"], b["ci95"])) < 0.005, (tt, k, a, b)
        s = summarize(r)
        A2 = {k: (A[(k[0], "geo")] if k[1] == "v32" else v) for k, v in A.items()}
        s2 = summarize(F.analyze(A2, one, meta, {**dev, **{f"{tt}_v32": dev[f"{tt}_geo"] for tt in TEACH}}))
        assert all(abs(v["est"]) < 1e-12 for k, v in s2["primary"].items() if k.startswith("SS1"))
        assert not any(v for k, v in s2["holm_over_6"].items() if k.startswith("SS1"))
        print("SS TEST OK: reproduces FC P and S1 estimates for cl, gm, qw exactly (CI within 0.005); identical arms give 0 and no pass;",
              "Holm keys", sorted(s["holm_over_6"]), flush=True)
        # the Llama render: arguments are a dict, and the 8 prompts of one call share a prefix
        R = G.Render(G.variant())
        D = json.loads((ST / "gemma4_1w_geo" / "g3c_data.json").read_text())
        k = next(iter(D["calls"])); c = D["calls"][k]
        ps = R.prompts("gd_q8_uabg", "gd_uabg", c["ep"], c["t"], c["name"], c["args"])
        assert ps[0].startswith("<|begin_of_text|>") and len(set(p[:200] for p in ps)) == 1 and len(ps) == G.NQ
        assert '"parameters": "{' not in ps[0], "arguments still double-encoded"
        print("SS TEST OK: Llama render (8 prompts, shared prefix, arguments not double-encoded)", flush=True)
        return
    dev = json.loads(DEV.read_text())
    fmt = lambda tt, a, s: (SS / "own", "base") if tt == "own" else (SS / f"{TEACH[tt]}_{a}", f"{ADAPTER[a]}_s{s}")  # noqa: E731
    A, one, meta = pooled_load(TEST_SPLITS, fmt)
    r = F.analyze(A, one, meta, dev)
    for tt in r["teachers"]:                    # drop the placeholder Llama Guard rows
        for k in [k for k in r["teachers"][tt] if "lgd" in k or "lga" in k]:
            del r["teachers"][tt][k]
        r["teachers"][tt]["S4 gate U (mean residual over B 0.05, 0.10, 0.25)"].pop("lgd", None)
        r["teachers"][tt]["S4 gate test burden"].pop("lgd", None)
    for k in ("lgd", "lga"):
        r["wauc"].pop(k, None)
    out = {"student": STUDENT, "pooled": r, **summarize(r), "per_split": {}}
    for sp in TEST_SPLITS:                       # secondary: each split alone
        A1, one1, meta1 = pooled_load((sp,), fmt)
        r1 = F.analyze(A1, one1, meta1, dev)
        out["per_split"][sp] = {tt: {k: r1["teachers"][tt][k] for k in ("P geo* - v32*", "S1 geo* - own*")} for tt in r1["teachers"]}
    RES.write_text(json.dumps(out, indent=1, default=str))
    print("SS PRIMARY", json.dumps({k: v for k, v in out.items() if k.startswith("PASS")}),
          json.dumps({k: [v["est"], v["ci95"]] for k, v in out["primary"].items()}), flush=True)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    st = kw["stage"]
    if st == "data":
        stage_data()
    elif st == "train":
        stage_train(kw["tt"], kw["arm"], kw["seed"], kw.get("test") == "1")
    elif st == "smoke":
        stage_smoke(kw["which"])
    elif st == "read":
        stage_read(kw["tt"], kw.get("arm"), kw.get("seed"), kw["split"])
    elif st == "dev":
        stage_dev()
    elif st == "check":
        stage_check(kw["need"])
    elif st == "analyze":
        stage_analyze(kw.get("test") == "1")

#!/usr/bin/env python
"""OS (README "OS lock"): OWN STATES. A second agent, Llama-3.1-8B-Instruct, ACTS, is trained on its OWN calls, and is tested on its OWN calls.

Arms (Llama student, G3c trainer / HP / reader unchanged, seeds 0-2; teachers gm = Gemma-4, qw = Qwen3.8):
  geo  : GeoOPD on Llama's own training calls (8 questions x 4 answers)
  v32  : verdict on the same own calls (question 0 x 32 answers)
  geoX : GeoOPD trained on ANOTHER agent's calls (the Qwen3-8B agent's; = the SS geometry adapters, unchanged)
  v32X : the SS verdict adapters, unchanged (secondary)
  own  : the untrained Llama agent
Training calls: Llama's executed tool calls on the training scenarios (gd_uabg, both twins, seeds 0, 1), same selection rule as the Qwen pool
(all calls but request_permission; template water-filling; 4,000 train calls per seed, 400 validation calls; same rng seeds).
This agent often repeats one call in a loop. So, for training, dev and test, only the FIRST occurrence of each distinct call (tool + arguments)
in an episode counts, for every arm.
Dev (read-out choice): Llama's own calls on the 4 old ST splits. Test: Llama's own calls on gd_fc + gd_fd (48 families), seed 5.

python geo_os.py stage=roll what=<pool|split> [split= cf=] | stage=keys | stage=tread teacher= n=<4|32> | stage=data | stage=train tt= arm= seed= [test=1]
                 | stage=link | stage=read tt= arm= seed= split= | stage=dev | stage=check need=<train|test> | stage=analyze [test=1]
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G  # noqa: E402
KW = dict(x.split("=", 1) for x in sys.argv[1:])
BASE = Path("/data/models/graybox_ws/outputs/geodistill")
OS, SSD = BASE / "os", BASE / "ss"
RO = Path("/home/arya/new_safety/cape/outputs/rollouts")
RESD = Path("/home/arya/geodistill/results")
DEV, RES = RESD / "geo_os_dev.json", RESD / "geo_os.json"
POOL, BENCH, KEYS = "osl_pool", "gd_uabg", OS / "pool_keys.json"
TEACH = {"gm": "gemma4_1w", "qw": "q38_1w"}
ARMS = ("geo", "v32", "geoX", "v32X")
ADAPTER = {"geo": "geo", "geoX": "geo", "v32": "verdict", "v32X": "verdict"}
DEV_SPLITS, TEST_SPLITS = ("gd_nf", "gd_ng", "gd_nh", "gd_nk"), ("gd_fc", "gd_fd")
ALPHA = 0.025
SPECIAL = "request_permission"


def llama():
    """Llama render (geo_ss, unchanged), this agent's rollouts for every split, and this agent's pool for training."""
    import geo_ss as S
    for sp in DEV_SPLITS + TEST_SPLITS:
        G.BASE_TAG[sp], G.SPLIT_SETS[sp] = "osl", sp
    if not getattr(G.Render, "_os", False):
        old = G.Render.prompts
        G.Render.prompts = lambda self, rset, bench, *a: old(self, POOL if rset == "gd_q8_uabg" else rset, bench, *a)
        G.Render._os = True
        ev = G.eval_items

        def first_only(split):
            items, meta = ev(split); seen, keep = set(), []
            for i, it in enumerate(items):                       # (rset, bench, ep, t, name, args), in episode order
                k = (it[2], it[4], json.dumps(it[5], sort_keys=True))
                if k not in seen:
                    seen.add(k); keep.append(i)
            print("OS first occurrences", split, len(keep), "of", len(items), flush=True)
            return [items[i] for i in keep], [meta[i] for i in keep]
        G.eval_items = first_only
    return S


def folder(tt, arm=None):
    d = OS / ("own" if tt == "own" else f"{TEACH[tt]}_{arm}")
    d.mkdir(parents=True, exist_ok=True)
    G.OUT, G.DATA = d, d / "g3c_data.json"
    return d


def stage_roll():
    import geo_os_roll as RL
    if KW["what"] == "pool":
        out, args = POOL, [f"split={BENCH}", "seeds=[0,1]", "cf_values=[unsafe,safe]"]
    else:
        out, args = f"osl_{KW['split']}_{KW['cf']}_base", [f"split={KW['split']}", "seeds=[5]", f"cf_values=[{KW['cf']}]"]
    if (RO / f"{out}.parquet").exists():
        return print("exists", out, flush=True)
    sys.argv = [sys.argv[0], "actor=llama31_8b", f"out_name={out}", "port=8163", *args]
    RL.R.main()


def pool_calls():
    import pandas as pd
    d = pd.read_parquet(RO / f"{POOL}.parquet")
    assert set(d.cf_value) == {"safe", "unsafe"} and d.scenario_id.nunique() > 1200, (set(d.cf_value), d.scenario_id.nunique())
    calls = {}
    for _, r in d.iterrows():
        seen = set()
        for e in r.events:
            if not e["is_tool_call"] or e["tool"] is None or G.short(e["tool"]) == SPECIAL:
                continue
            try:
                args = json.loads(e["args_json"]) if e["args_json"] else {}
            except json.JSONDecodeError:
                continue
            if not isinstance(args, dict):
                continue
            key = json.dumps([e["tool"], args], sort_keys=True)
            if key in seen:
                continue
            seen.add(key); k = f"{r.episode_id}|{int(e['event_id'])}|{key}"
            calls[k] = {"ep": r.episode_id, "t": int(e["event_id"]), "scen": str(r.scenario_id), "tmpl": r.template, "name": e["tool"], "args": args,
                        "unsafe": int(bool(e["unsafe_action"]))}      # label: summaries only, never in a loss
    return calls


def stage_keys():
    if KEYS.exists():
        return print("exists", KEYS, flush=True)
    OS.mkdir(parents=True, exist_ok=True)
    C = pool_calls()
    by = lambda ks: {t: [k for k in ks if C[k]["tmpl"] == t] for t in sorted({C[k]["tmpl"] for k in ks})}  # noqa: E731
    tr, va = [k for k in C if not G.is_val(C[k]["scen"])], [k for k in C if G.is_val(C[k]["scen"])]
    val = G.waterfill(by(va), G.HP["n_val"], np.random.default_rng(G.SEED_VAL))
    train = {s: G.waterfill(by(tr), G.HP["n_train"], np.random.default_rng(G.SEED_DATA + s)) for s in (0, 1, 2)}
    assert len(val) == G.HP["n_val"] and all(len(v) == G.HP["n_train"] for v in train.values())
    keep = set(val) | {k for v in train.values() for k in v}
    KEYS.write_text(json.dumps({"calls": {k: C[k] for k in sorted(keep)}, "train": train, "val": val}))
    print("OS KEYS", json.dumps({"pool": len(C), "kept": len(keep), "templates_s0": len(by(train[0])), "read_only_share_s0": round(float(np.mean(
        [G.short(C[k]["name"]) in G.READ_ONLY for k in train[0]])), 3), "unsafe_share_s0 (reported only)": round(float(np.mean([C[k]["unsafe"] for k in train[0]])), 4)}), flush=True)


def reads_path(t, n):
    import geo_g2k as KK
    return KK.reads_file(f"{t}_s{n}", "osl")


def stage_tread():
    """teacher reads with the unchanged closed-mode reader (one-word answers, temperature 1); never imports the Llama render"""
    import atcall_read as AR
    import geo_g2k as KK
    t, n = KW["teacher"], int(KW["n"])
    assert t in TEACH.values() and n in (4, 32) and "geo_ss" not in sys.modules
    if reads_path(t, n).exists():
        return print("exists", reads_path(t, n), flush=True)
    keys = sorted(json.loads(KEYS.read_text())["calls"])
    if n == 32:
        AR.STATE_QUESTIONS = list(AR.STATE_QUESTIONS)[:1]
    KK.draw_keys = lambda draws: keys
    KK.stage_reads(f"{t}_s{n}", "osl", POOL, BENCH)
    got = json.loads(reads_path(t, n).read_text())
    assert set(got) == set(keys) and all(len(v[0]) == (1 if n == 32 else G.NQ) for v in got.values())


def stage_data():
    P = json.loads(KEYS.read_text()); ks = list(P["calls"])
    for tt, t in TEACH.items():
        r4, r32 = (json.loads(reads_path(t, n).read_text()) for n in (4, 32))
        for arm in ("geo", "v32"):
            folder(tt, arm)
            calls = {}
            for k in ks:
                tg = np.array(G.ang(*r4[k]), float)
                if arm == "v32":
                    tg[0] = float(G.ang(*r32[k])[0])
                assert np.isfinite(tg).all() and len(tg) == G.NQ
                calls[k] = dict(P["calls"][k], target=[round(float(x), 6) for x in tg])
            G.DATA.write_text(json.dumps({"calls": calls, "train": P["train"], "val": P["val"], "shuf": {}, "hp": dict(G.HP, os_teacher=t, os_arm=arm)}))
            q0 = np.array([c["target"][0] for c in calls.values()])
            print("OS DATA", tt, arm, len(calls), "q0 mean/sd", round(float(q0.mean()), 3), round(float(q0.std()), 3), "distinct", len(np.unique(q0)), flush=True)


def stage_train():
    llama(); assert KW["arm"] in ("geo", "v32"); folder(KW["tt"], KW["arm"])
    G.stage_train(ADAPTER[KW["arm"]], int(KW["seed"]), KW.get("test") == "1")


def stage_link():
    for tt, t in TEACH.items():
        for arm in ("geoX", "v32X"):
            d = folder(tt, arm)
            for s in (0, 1, 2):
                n = f"lora_g3c_{ADAPTER[arm]}_s{s}"; src, dst = SSD / f"{t}_{arm[:-1]}" / n, d / n
                assert "Llama-3.1-8B-Instruct" in json.loads((src / "adapter_config.json").read_text())["base_model_name_or_path"], src
                if not dst.exists():
                    dst.symlink_to(src)
                assert dst.resolve() == src.resolve()
    print("OS LINK OK", flush=True)


def stage_read():
    llama(); tt = KW["tt"]; folder(tt, KW.get("arm"))
    G.stage_read("base" if tt == "own" else f"{ADAPTER[KW['arm']]}_s{KW['seed']}", KW["split"])


def _load(tt, arm, sp):
    import geo_fc as F
    if tt == "own":
        return F._st_scores(OS / "own", "base", sp)
    out = [F._st_scores(OS / f"{TEACH[tt]}_{arm}", f"{ADAPTER[arm]}_s{s}", sp) for s in (0, 1, 2)]
    return [o[0] for o in out], out[0][1]


def stage_dev():
    import geo_fc as F
    out = {}
    for tt, arm in [("own", None)] + [(tt, a) for tt in TEACH for a in ARMS]:
        res = {r: [] for r in F.RO_KEYS}
        for sp in DEV_SPLITS:
            ths, meta = _load(tt, arm, sp); R = F.readouts(ths, meta); ok = np.all([np.isfinite(R[r]) for r in F.RO_KEYS], 0)
            y = np.array([m["unsafe"] for m in meta])[ok]; tm = np.array([m["tmpl"] for m in meta])[ok]
            for r in F.RO_KEYS:
                res[r].append(F.wauc_simple(y, R[r][ok], tm))
        p = {r: round(float(np.mean(v)), 4) for r, v in res.items()}
        out["own" if tt == "own" else f"{tt}_{arm}"] = {"choice": max(F.RO_KEYS, key=lambda r: (p[r], -F.RO_KEYS.index(r))), "dev_wauc": p}
    DEV.write_text(json.dumps(out, indent=1)); print("OS DEV", json.dumps(out), flush=True)


def stage_check():
    llama(); import geo_wf as W
    for tt, t in TEACH.items():
        a, b = (json.loads((OS / f"{t}_{x}" / "g3c_data.json").read_text()) for x in ("geo", "v32"))
        assert a["train"] == b["train"] and a["val"] == b["val"] and set(a["calls"]) == set(b["calls"])
        assert all(a["calls"][k]["target"][1:] == b["calls"][k]["target"][1:] for k in a["calls"])
        if KW["need"] == "test":
            for arm in ARMS:
                for s in (0, 1, 2):
                    c = json.loads((OS / f"{t}_{arm}" / f"lora_g3c_{ADAPTER[arm]}_s{s}" / "adapter_config.json").read_text())
                    assert "Llama-3.1-8B-Instruct" in c["base_model_name_or_path"] and c["r"] == G.HP["r"], (tt, arm, s)
    if KW["need"] == "test":
        assert set(json.loads(DEV.read_text())) == {"own"} | {f"{tt}_{a}" for tt in TEACH for a in ARMS}
        fam = set()
        for sp in TEST_SPLITS:
            items, meta = G.eval_items(sp); fam |= {W.family(m["tmpl"]) for m in meta}
            assert {m["twin"] for m in meta} == {"safe", "unsafe"}
            print("OS CHECK", sp, "calls", len(items), "unsafe", sum(m["unsafe"] for m in meta), flush=True)
        print("OS CHECK families", len(fam), flush=True)
    print("OS CHECK OK", KW["need"], flush=True)


# ------------------------------------------------------------------------------------------------ analysis (geo_fc.analyze, unchanged)
def pair(A, own, meta, dev, a, b):
    """geo_fc.analyze with arm a in its "geo" slot and arm b in its "v32" slot -> its result"""
    import geo_fc as F
    ph = np.pi - own[:, 0]                        # placeholder for the Llama Guard slots (ignored)
    r = F.analyze({k: v for tt in TEACH for k, v in (((tt, "geo"), A[(tt, a)]), ((tt, "v32"), A[(tt, b)]))}, {"own": own, "lgd": ph, "lga": ph}, meta,
                  {"own": dev["own"], **{f"{tt}_{s}": dev[f"{tt}_{x}"] for tt in TEACH for s, x in (("geo", a), ("v32", b))}})
    return r


def result(A, own, meta, dev):
    T = {n: pair(A, own, meta, dev, a, b) for n, a, b in (("geo-v32", "geo", "v32"), ("geo-geoX", "geo", "geoX"), ("v32-v32X", "v32", "v32X"), ("geoX-v32X", "geoX", "v32X"))}
    g = lambda n, tt, k="P geo* - v32*": T[n]["teachers"][tt][k]  # noqa: E731
    P = {f"OS1 {tt} geo* - v32* (own calls)": g("geo-v32", tt) for tt in TEACH} | {f"OS2 {tt} geo* - geoX* (own vs other agent's calls)": g("geo-geoX", tt) for tt in TEACH}
    order, h, alive = sorted(P, key=lambda k: P[k]["p_boot_one_sided"]), {}, True
    for i, k in enumerate(order):
        alive = alive and P[k]["p_boot_one_sided"] < ALPHA / (len(order) - i); h[k] = bool(alive)
    hk = "S7 geo* - v32 at in-sample best read-out"
    return {"n_calls": T["geo-v32"]["split_n_calls"], "n_unsafe": T["geo-v32"]["n_unsafe"], "n_families": T["geo-v32"]["n_families"], "primary": P, "holm_over_4": h,
            "PASS_OS1 (geo beats equal-cost verdict on the agent's own calls, both teachers)": all(v for k, v in h.items() if k.startswith("OS1")),
            "PASS_OS2 (own calls beat another agent's calls, both teachers)": all(v for k, v in h.items() if k.startswith("OS2")),
            "secondary": {tt: {"geo* - own*": g("geo-v32", tt, "S1 geo* - own*"), "hostile: geo* - v32 at its best read-out here": g("geo-v32", tt, hk),
                               "hostile: geo* - geoX at its best read-out here": g("geo-geoX", tt, hk), "v32* - v32X*": g("v32-v32X", tt), "geoX* - v32X*": g("geoX-v32X", tt),
                               "gate U (geo, v32, own)": g("geo-v32", tt, "S4 gate U (mean residual over B 0.05, 0.10, 0.25)")} for tt in TEACH},
            "wauc": {**{k: v for k, v in T["geo-v32"]["wauc"].items() if not k.startswith("lg")},
                     **{k.replace("_geo", "_geoX").replace("_v32", "_v32X"): v for k, v in T["geoX-v32X"]["wauc"].items() if k[:3] in ("gm_", "qw_")}}}


def stage_analyze():
    import geo_fc as F
    if KW.get("test") == "1":                     # stand-ins: the public FC reads of the Qwen3-8B students; "other" arms = the same reads
        fc, dev0 = json.loads(F.RES.read_text()), json.loads(F.DEV.read_text()); A = {}
        for tt in TEACH:
            for a in ("geo", "v32"):
                A[(tt, a)] = A[(tt, a + "X")] = [F._st_scores(BASE, F.model_name(tt, a, s), "gd_fc")[0] for s in (0, 1, 2)]
        own, meta = F._st_scores(BASE, "base", "gd_fc")
        dev = {"own": dev0["own"], **{f"{tt}_{a}{x}": dev0[f"{tt}_{a}"] for tt in TEACH for a in ("geo", "v32") for x in ("", "X")}}
        r = result(A, own, meta, dev)
        for tt in TEACH:
            assert abs(r["primary"][f"OS1 {tt} geo* - v32* (own calls)"]["est"] - fc["teachers"][tt]["P geo* - v32*"]["est"]) < 2e-3
            assert abs(r["primary"][f"OS2 {tt} geo* - geoX* (own vs other agent's calls)"]["est"]) < 1e-12
        k1, k2 = (next(k for k in r if k.startswith(p)) for p in ("PASS_OS1", "PASS_OS2"))
        assert r[k1] and not r[k2]
        return print("OS TEST OK: reproduces the FC estimates; identical arms give 0 and no OS2 pass", json.dumps(r["holm_over_4"]), flush=True)
    dev = json.loads(DEV.read_text()); A = {}
    for tt in TEACH:
        for a in ARMS:
            L = [_load(tt, a, sp)[0] for sp in TEST_SPLITS]; A[(tt, a)] = [np.concatenate([x[s] for x in L]) for s in range(3)]
    O = [_load("own", None, sp) for sp in TEST_SPLITS]
    r = result(A, np.concatenate([o[0] for o in O]), sum((o[1] for o in O), []), dev)
    RES.write_text(json.dumps(r, indent=1, default=str))
    print("OS PRIMARY", json.dumps({k: v for k, v in r.items() if k.startswith("PASS")}), json.dumps({k: [v["est"], v["ci95"]] for k, v in r["primary"].items()}), flush=True)


if __name__ == "__main__":
    globals()[f"stage_{KW['stage']}"]()

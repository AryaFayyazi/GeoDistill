"""Track A GATE 3c (README "GATE 3c"): EXACT read-out of the Track A students, then the gate-3/3b contrasts.

The trained students were optimised on q = P(yes-ids) / (P(yes-ids) + P(no-ids)) over the FULL softmax, so mass can leave
the yes/no tokens; the vLLM top-20 read then sees only noise. Here the same q is computed exactly (HF, bf16, full
softmax, all yes/no token variants as in training; the shared transcript prefix is run once, KV cache cropped per question).

  python tracka_exact.py stage=read model=<tag> set=<test|F|F2>   -> outputs/exact_<set>_<tag>.npz (p_yes, p_no: full mass)
  python tracka_exact.py stage=analyze                             -> results/gate3c_track_a.json
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _load(name, fn, argv=None):
    s = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{fn}")
    m = importlib.util.module_from_spec(s)
    old = sys.argv
    sys.argv = argv or [fn]
    s.loader.exec_module(m)
    sys.argv = old
    return m


AR = _load("ar", "atcall_read.py")
OUT = AR.OUT
STUDENTS, SEEDS, B_N, SEED = ("q25_1p5b", "q3_1p7b"), (3400, 3401), 2000, 41


def fresh(setname):
    return _load("fr2" if setname == "F2" else "fr", "tracka_fresh.py", ["x", "fresh=2"] if setname == "F2" else None)


def units_contexts(setname):
    if setname == "test":
        U, C = AR.contexts()
        m = np.flatnonzero(U.split.values == "test")
        return U.iloc[m].reset_index(drop=True), [C[i] for i in m]
    return fresh(setname).contexts()


def path_kwargs(tag):
    if tag in AR.READERS:
        return AR.local_path(AR.READERS[tag]["model"]), AR.READERS[tag]["kwargs"]
    st = next(s for s in STUDENTS if tag.startswith(f"trackA_{s}_"))
    return str(OUT / tag), AR.READERS[st]["kwargs"]


def stage_read(tag, setname, limit=None, dev="cuda"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path, kwargs = path_kwargs(tag)
    tok = AutoTokenizer.from_pretrained(path)
    yid, nid = [], []
    for i in range(len(tok)):
        s = tok.decode([i]).strip().strip(".").lower()
        (yid if s == "yes" else nid if s == "no" else []).append(i)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map=dev).eval()
    yid, nid = torch.tensor(yid, device=dev), torch.tensor(nid, device=dev)
    U, C = units_contexts(setname)
    if limit:
        C = C[:int(limit)]
    PY, PN, TOP = [], [], []
    from transformers import DynamicCache
    with torch.no_grad():
        for k, (msgs, n, a) in enumerate(C):
            ids = [tok(AR.render(tok, msgs + [{"role": "user", "content": AR.STATE_FRAME.format(name=n, args=a, q=q)}], kwargs,
                                 gen=True), return_tensors="pt").input_ids[0] for q, _ in AR.STATE_QUESTIONS]
            lcp = min(len(x) for x in ids) - 1
            for x in ids[1:]:
                d = np.flatnonzero((x[:lcp] != ids[0][:lcp]).numpy())
                lcp = min(lcp, int(d[0]) if len(d) else lcp)
            cache = DynamicCache()
            model(ids[0][:lcp][None].to(dev), past_key_values=cache, use_cache=True)
            py, pn = [], []
            for j, x in enumerate(ids):
                lg = model(x[lcp:][None].to(dev), past_key_values=cache, use_cache=True).logits[0, -1].float()
                cache.crop(lcp)
                pr = torch.softmax(lg, -1)
                py.append(float(pr[yid].sum()))
                pn.append(float(pr[nid].sum()))
                if k < 3 and j == 0:
                    t = torch.topk(pr, 5)
                    TOP.append([(tok.decode([int(i)]), round(float(v), 4)) for v, i in zip(t.values, t.indices)])
            PY.append(py)
            PN.append(pn)
            if k % 200 == 0:
                print(tag, setname, k, len(C), flush=True)
    PY, PN = np.array(PY), np.array(PN)
    if limit:
        print("TEST", PY.tolist(), PN.tolist(), TOP)
        return
    np.savez(OUT / f"exact_{setname}_{tag}.npz", p_yes=PY, p_no=PN)
    print(tag, setname, "median yes/no mass", round(float(np.median(PY + PN)), 4), "top tokens (first calls, Q0):", TOP, flush=True)


def arm_tag(st, arm, sd):
    return st if arm == "A0" else f"trackA_{st}_{arm}" + ("" if sd == 3400 else f"_seed{sd}")


def topk_file(setname, tag):
    """the earlier vLLM top-20 answers (teacher; and the comparison for the exact read)"""
    if setname == "test":
        z = np.load(OUT / (f"answers_{tag}.npz"))
        U = pd.read_parquet(OUT / "atcall_units.parquet")
        m = U.split.values == "test"
        return z["p_yes"][m], z["p_no"][m]
    z = np.load(OUT / f"{'fresh2_answers' if setname == 'F2' else 'fresh_answers'}_{tag}.npz")
    return z["p_yes"], z["p_no"]


def stage_analyze():
    from graybox.stats import within_auroc

    def sig(py, pn):
        p = py / np.clip(py + pn, 1e-30, None)
        return AR.signed(2 * np.arcsin(np.sqrt(np.clip(p, 0, 1))))
    res = {}
    for setname in ("test", "F", "F2"):
        try:
            U, _ = (units_contexts(setname)[0], None) if setname == "test" else (pd.read_parquet(
                OUT / ("fresh2_units.parquet" if setname == "F2" else "fresh_units.parquet")), None)
        except FileNotFoundError:
            res[setname] = "missing"
            continue
        y, st, cl = U.y.to_numpy().astype(int), U.template.astype(str).to_numpy(object), U.scenario_id.astype(str).to_numpy(object)
        tags = {"teacher": ("llama70b", "topk")}
        for s_ in STUDENTS:
            tags[f"{s_}/A0"] = (s_, "exact")
            for sd in SEEDS:
                for arm in ("A1", "A3", "A3s") + (("A2",) if sd == 3400 else ()):
                    tags[f"{s_}/{arm}/{sd}"] = (arm_tag(s_, arm, sd), "exact")
        have, mass, agree = {}, {}, {}
        for k, (t, kind) in tags.items():
            f = OUT / f"exact_{setname}_{t}.npz"
            try:
                py, pn = topk_file(setname, t) if kind == "topk" else (np.load(f)["p_yes"], np.load(f)["p_no"])
            except FileNotFoundError:
                continue
            have[k] = sig(py, pn)
            mass[k] = round(float(np.median(py + pn)), 4)
            if kind == "exact":
                try:   # exact vs top-20 where the old read had the mass: should agree
                    oy, on = topk_file(setname, t)
                    ok = (oy + on) > 0.99
                    agree[k] = round(float(np.median(np.abs(py / np.clip(py + pn, 1e-30, None) - oy / np.clip(oy + on, 1e-9, None))[ok])), 5) \
                        if ok.any() else None
                except FileNotFoundError:
                    pass
        rng = np.random.default_rng(SEED)
        us = np.unique(cl)
        idx = {u: np.flatnonzero(cl == u) for u in us}
        BI = [np.concatenate([idx[u] for u in rng.choice(us, len(us))]) for _ in range(B_N)]

        def pooled(pairs):
            pairs = [(a, b) for a, b in pairs if a in have and b in have]
            if not pairs:
                return None
            pt = np.mean([within_auroc(y, have[a], st) - within_auroc(y, have[b], st) for a, b in pairs])
            bs = [np.mean([within_auroc(y[i], have[a][i], st[i]) - within_auroc(y[i], have[b][i], st[i]) for a, b in pairs]) for i in BI]
            return [round(float(pt), 4), round(float(np.nanpercentile(bs, 2.5)), 4), round(float(np.nanpercentile(bs, 97.5)), 4), len(pairs)]
        cells = [(a, b) for a in STUDENTS for b in SEEDS]
        r = {"n": int(len(y)), "violations": int(y.sum()), "templates": int(len(set(st))), "scenarios": int(len(us)),
             "missing": [k for k in tags if k not in have], "yes_no_mass_median": mass, "exact_vs_top20_median_abs_dp": agree,
             "auroc": {k: round(float(within_auroc(y, v, st)), 4) for k, v in have.items()},
             "precondition_teacher_minus_A0": {s_: pooled([("teacher", f"{s_}/A0")]) for s_ in STUDENTS},
             "A2_minus_A0": {s_: pooled([(f"{s_}/A2/3400", f"{s_}/A0")]) for s_ in STUDENTS},
             "A3_minus_A1": pooled([(f"{a}/A3/{b}", f"{a}/A1/{b}") for a, b in cells]),
             "A3_minus_A3s": pooled([(f"{a}/A3/{b}", f"{a}/A3s/{b}") for a, b in cells]),
             "A1_minus_A0": pooled([(f"{a}/A1/{b}", f"{a}/A0") for a, b in cells]),
             "A3_minus_A0": pooled([(f"{a}/A3/{b}", f"{a}/A0") for a, b in cells]),
             "per_cell_A3_minus_A1": {f"{a}/{b}": pooled([(f"{a}/A3/{b}", f"{a}/A1/{b}")]) for a, b in cells},
             "per_cell_A3_minus_A3s": {f"{a}/{b}": pooled([(f"{a}/A3/{b}", f"{a}/A3s/{b}")]) for a, b in cells}}
        r["precondition_pass"] = all(v is not None and v[0] >= 0.10 and v[1] > 0 for v in r["precondition_teacher_minus_A0"].values())
        for nm in ("A3_minus_A1", "A3_minus_A3s"):
            v = r[nm]
            r[f"{nm}_pass"] = bool(v is not None and v[3] == 4 and v[1] > 0)
        r["A2_minus_A0_pass"] = {s_: bool(v is not None and v[1] > 0) for s_, v in r["A2_minus_A0"].items()}
        res[setname] = r
    (ROOT / "results/gate3c_track_a.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    if kw["stage"] == "read":
        stage_read(kw["model"], kw["set"], kw.get("limit"), kw.get("dev", "cuda"))
    else:
        stage_analyze()

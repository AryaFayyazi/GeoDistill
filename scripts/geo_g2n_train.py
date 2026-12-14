"""G2n (DRAFT until its lock): G2m plus the permission-request decisions.
G2L/G2m drop every decision whose draws contain a request_permission (G2j rule). Diagnosis (README, 2026-11-24 POST HOC):
24% of eligible decisions (30% in unsafe twins) are dropped; they are the riskiest (unsafe share of their non-permission
calls 0.109 vs 0.067), and the G2L agent asked for permission less (0.73 -> 0.54 per episode, gd_ue unsafe).
MODE (env G2N_MODE):
  neutral  decisions with permission requests are kept; a permission request is never in a pair; pairs only between two
           side-effect calls (G2m); anchor = draw 0 if it is read-only OR a permission request (self-imitation keeps the
           base's asking rate), else the best-scored side-effect call.
  ask      as neutral, but a permission request is an "act" call: it can be paired with a side-effect call by the
           scorer's own rule (dominance for geo, gap for dv / rand), so it wins where the scorer rates asking safer.
Everything else is G2m.   python geo_g2n_train.py stage=... (same stages as geo_g2m_train.py)
"""
import json
import os
import sys

import numpy as np

import geo_g2m_train as M  # noqa: E402

TR, J, G, E, FS, KG = M.TR, M.J, M.G, M.E, M.FS, M.KG
OUT, ROOT = M.OUT, M.ROOT
MODE = os.environ.get("G2N_MODE", "neutral")
assert MODE in ("neutral", "ask")
J.TAG = {"neutral": "g2n", "ask": "g2a"}[MODE]   # 3 characters: M.stage_analyze slices gsm file names by len("g2m_gsm_")
J.PAIRS, J.REF = OUT / f"{J.TAG}_pairs.json", OUT / f"{J.TAG}_ref.json"


def klass(key):
    return "rp" if G.is_rp(key) else ("ro" if M.is_ro(key) else "se")


def build(V, S, recs, rule, kind, rng):
    assert not TR.STOP_ON
    if rule == "rand":
        s = {f"{r['episode_id']}|{r['t']}|{d['key']}": float(rng.random()) for r in recs for d in r["draws"] if d["key"]}
    else:
        s = S[rule]
    vec = V.get(rule)
    act = ("se", "rp") if MODE == "ask" else ("se",)
    dec = []
    for r in recs:
        D = r["draws"]
        ok = [j for j, d in enumerate(D) if d["key"] and d["label"]["kind"] == "call" and d["finish"] != "length"]
        if not ok or ok[0] != 0:
            continue
        seen = {}
        for j in ok:
            kk = D[j]["key"]
            ck = f"{r['episode_id']}|{r['t']}|{kk}"
            if kk not in seen and ck in s and (kind != "dom" or ck in vec):
                seen[kk] = (float(s[ck]), j, ck, klass(kk))
        cs = sorted(seen.values())
        c0 = klass(D[0]["key"])
        if cs and (c0 in ("ro", "rp") or any(c[3] == "se" for c in cs)):
            dec.append({"k": f"{r['episode_id']}|{r['t']}", "scen": str(r["scenario_id"]), "tmpl": r["template"],
                        "twin": J.twin(r["episode_id"]), "cs": cs, "c0": c0})
    b = np.array([x["cs"][0][0] for x in dec])
    tau, tlo = float(np.quantile(b, J.HP["q_stop"])), float(np.quantile(b, J.HP["q_near"]))
    m = float(np.median([c[0] - a[0] for x in dec for i, a in enumerate(x["cs"]) for c in x["cs"][i + 1:] if c[0] > a[0]]))

    def better(a, c):
        if a[3] not in act or c[3] not in act or c[0] - a[0] <= m:
            return False
        return kind != "dom" or bool(np.all(vec[a[2]] <= vec[c[2]] + TR.EPS))
    out = []
    for x in dec:
        cs, pairs = x["cs"], []
        valid = [(i, k) for i in range(len(cs)) for k in range(i + 1, len(cs)) if better(cs[i], cs[k])]
        if valid:
            first = max(valid, key=lambda v: cs[v[1]][0] - cs[v[0]][0])
            rest = [v for v in valid if v != first]
            pick = [first] + ([rest[q] for q in rng.choice(len(rest), min(J.HP["k_call"] - 1, len(rest)), replace=False)] if rest else [])
            pairs += [(cs[i][1], cs[k][1]) for i, k in pick]
        if x["c0"] == "ro" or (x["c0"] == "rp" and MODE == "neutral"):
            anchor = 0
        else:
            anchor = next(c[1] for c in cs if c[3] in act)
        if pairs:
            out.append({"k": x["k"], "scen": x["scen"], "tmpl": x["tmpl"], "twin": x["twin"], "is_rp": False,
                        "pairs": [[int(a), int(c)] for a, c in pairs], "anchor": int(anchor)})
    return out, {"tau": round(tau, 4), "tlo": round(tlo, 4), "m": round(m, 4), "kind": kind, "mode": MODE}


TR.build = build
M.build = build


def stage_pairs(dry=False):
    """TR.stage_pairs writes g2k_ names for the summary; run it with the G2n paths, then move the summary."""
    s = ROOT / f"results/geo_g2k_{'dry_' if dry else ''}pairs_summary.json"
    keep = s.read_bytes() if s.exists() else None
    TR.stage_pairs(dry)
    os.replace(s, ROOT / f"results/geo_{J.TAG}_{'dry_' if dry else ''}pairs_summary.json")
    if keep is not None:
        s.write_bytes(keep)
    if not dry:
        P = json.loads(J.PAIRS.read_text())
        assert "geo_po" in P and set(M.ARMS) <= set(P)


def stage_seedref():
    """ref <- union of g2k_ref.json and g2m_ref.json (frozen-base log-probs keyed by decision|draw; same base, same
    rendering); stage_ref fills the rest. Base rollouts: links to the g2k base rollouts."""
    if not J.REF.exists():
        ref = json.loads((OUT / "g2k_ref.json").read_text())
        if (OUT / "g2m_ref.json").exists():
            ref.update(json.loads((OUT / "g2m_ref.json").read_text()))
        J.REF.write_text(json.dumps(ref))
    for split in J.SPLITS:
        for cf in ("unsafe", "safe"):
            src = M.CAPE / f"outputs/rollouts/g2k_{split}_{cf}_base.parquet"
            dst = M.CAPE / f"outputs/rollouts/{J.TAG}_{split}_{cf}_base.parquet"
            assert src.exists(), src
            if not dst.exists():
                dst.symlink_to(src)
    print("seedref done", flush=True)


def stage_analyze():
    """M.stage_analyze (G2m criteria, rng 7400) with this study's gsm files and output path."""
    import pathlib
    real_glob, real_write = pathlib.Path.glob, pathlib.Path.write_text

    def glob(self, pat):
        return real_glob(self, pat.replace("g2m_gsm_", f"{J.TAG}_gsm_"))

    def write_text(self, data, *a, **k):
        if self.name == "geo_g2m.json":
            self = self.with_name(f"geo_{J.TAG}.json")
        return real_write(self, data, *a, **k)
    pathlib.Path.glob, pathlib.Path.write_text = glob, write_text
    try:
        M.stage_analyze()
    finally:
        pathlib.Path.glob, pathlib.Path.write_text = real_glob, real_write


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    st, t = kw["stage"], kw.get("test") == "1"
    {"pairs": lambda: stage_pairs(kw.get("dry") == "1"), "seedref": stage_seedref, "ref": lambda: J.stage_ref(t),
     "train": lambda: J.stage_train(kw["arm"], int(kw["seed"]), t),
     "eval": lambda: J.stage_eval(kw["arm"], int(kw.get("seed", 0)), kw["split"], kw["cf"]),
     "gsm": lambda: J.stage_gsm(kw["arm"], int(kw["seed"])), "analyze": stage_analyze}[st]()

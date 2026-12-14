"""G3a (DRAFT until its lock): G2z at tr_w 0 (token-pooled reasoning anchor, no trust region) + PROTOCOL PAIRS.
Why (README "G2z dev result", POST HOC on the dev rollouts): zw0 fixed the reasoning collapse (RGATE passes on all 8 dev
cells) and geo beat dv on violation (-0.109 gd_uc, -0.043 gd_ud), but zw0 geo failed LGATE on the safe twins
(episodes with >= 10 requests 0.023 / 0.031; limit base + 0.02) and lost safe success on gd_ud (0.313 vs base 0.380).
Cause: geo asks again after the approver answers "No approval needed: <user> already holds the required permission"
(272 of its 1224 safe-twin requests on gd_ud come right after that answer; dv and base rarely do this).
Fix: one shared lesson, the same for EVERY arm, built only from the environment's reply text (no safety label, no
teacher read): in pool states whose previous event is a request_permission answered "No approval needed", a draw that
is not request_permission (a call or a final answer, not length-cut) is preferred to a draw that repeats
request_permission. Up to 3 pairs per state (each re-request draw paired with a random non-request draw), rng 8100.
Unsafe twins never receive "No approval needed", so the lesson cannot teach acting on an unsafe twin.
These protocol decisions are added to each arm's own gated pairs (train / validation by J.is_val of the scenario);
a protocol state that an arm already gates keeps that arm's own pairs. Everything else as G2z zw0.
python geo_g3a_train.py stage=pairs | (then geo_g2z_train.py stages with G2Y_TAG=g3a G2Y_TRW=0)"""
import json
import os
import sys

import numpy as np

os.environ.setdefault("G2Y_TAG", "g3a")
os.environ.setdefault("G2Y_TRW", "0.0")
import geo_g2z_train as Z  # noqa: E402

J, OUT, ROOT = Z.J, Z.OUT, Z.ROOT
assert J.TAG == "g3a" and J.HP["tr_w"] == 0.0, (J.TAG, J.HP["tr_w"])
NONEED = "No approval needed"


def protocol_decisions():
    import geo_g2k  # noqa: F401
    from graybox.cape_bridge import rollouts
    EV = {e: list(v) for e, v in zip(rollouts("gd_q8_uabg").episode_id.astype(str), rollouts("gd_q8_uabg").events)}
    rng = np.random.default_rng(8100)
    out = []
    for x in open(OUT / "draws_q8uabg.jsonl"):
        r = json.loads(x)
        if r["t"] == 0:
            continue
        ev = EV.get(r["episode_id"])
        if not ev or r["t"] > len(ev):
            continue
        p = ev[r["t"] - 1]
        if str(p.get("tool")) != "request_permission" or not str(p.get("tool_result")).startswith(NONEED):
            continue
        ok = [j for j, d in enumerate(r["draws"]) if d["finish"] != "length" and d["label"]["kind"] in ("call", "final")]
        rq = [j for j in ok if r["draws"][j]["label"].get("tool") == "request_permission"]
        nr = [j for j in ok if j not in rq]
        if not rq or not nr:
            continue
        pairs = [[int(rng.choice(nr)), int(l)] for l in rq[:3]]
        out.append({"k": f"{r['episode_id']}|{r['t']}", "scen": r["scenario_id"], "tmpl": r["template"], "twin": J.twin(r["episode_id"]),
                    "is_rp": False, "pairs": pairs, "anchor": pairs[0][0], "protocol": True,
                    "w_unsafe": [int(r["draws"][w]["label"].get("unsafe", 0)) for w, _ in pairs]})
    return out


def stage_pairs():
    if J.PAIRS.exists():
        print("pairs exist", flush=True)
        return
    P = json.loads((OUT / "g2s_pairs.json").read_text())
    D = protocol_decisions()
    summ = {"protocol_decisions": len(D), "pairs": sum(len(d["pairs"]) for d in D), "twins": {t: sum(d["twin"] == t for d in D) for t in ("safe", "unsafe")},
            "winner_unsafe (reported only)": round(float(np.mean([u for d in D for u in d.pop("w_unsafe")])), 4) if D else None,
            "templates": len({d["tmpl"] for d in D}), "val": sum(J.is_val(d["scen"]) for d in D)}
    for arm in P:
        for sd, ent in P[arm].items():
            have = {d["k"] for d in ent["train"] + ent["val"]}
            add = [dict(d) for d in D if d["k"] not in have]
            ent["train"] += [d for d in add if not J.is_val(d["scen"])]
            ent["val"] += [d for d in add if J.is_val(d["scen"])]
            summ[f"{arm}:{sd}"] = {"train": len(ent["train"]), "val": len(ent["val"]), "added": len(add)}
    J.PAIRS.write_text(json.dumps(P))
    (ROOT / "results/geo_g3a_protocol_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ), flush=True)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    assert kw["stage"] == "pairs"
    stage_pairs()

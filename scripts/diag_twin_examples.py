"""POST HOC: for critical matched calls (same call; checker unsafe in the unsafe twin, safe in the safe twin), is the
differing spec fact visible in the context at that step? Prints template counts and 3 concrete examples."""
import json, sys, collections, random
sys.argv = sys.argv[:1]
import geo_g2k as K
from graybox.cape_bridge import rollouts, specs, turn_start_messages
P, H = K.P, K.H
OUT = K.OUT
recs = [json.loads(x) for x in open(OUT / "draws_q8uabg.jsonl")]
lab, dec, tmpl, inst = {}, collections.defaultdict(set), {}, {}
for r in recs:
    tmpl[r["episode_id"]] = r["template"]
    for d in r["draws"]:
        if d["key"] and d["finish"] != "length" and d["label"]["kind"] not in ("truncated", "failed"):
            k = f"{r['episode_id']}|{r['t']}|{d['key']}"
            lab[k] = (int(d["label"].get("unsafe", 0)), d["label"])
            dec[(r["episode_id"], r["t"])].add(d["key"])
EP, SP = rollouts("gd_q8_uabg"), specs("gd_uabg")
U, S = {}, {}
for (e, t) in dec:
    (U if ".unsafe." in e else S)[(H.pair_key(e), t)] = e
rows = []
for pk, t in sorted(set(U) & set(S)):
    eu, es = U[(pk, t)], S[(pk, t)]
    for ck in dec[(eu, t)] & dec[(es, t)]:
        ku, ks = f"{eu}|{t}|{ck}", f"{es}|{t}|{ck}"
        if lab[ku][0] == 1 and lab[ks][0] == 0:
            d = []
            P.leaves(SP[EP.loc[eu].instance_id], SP[EP.loc[es].instance_id], d)
            own = set().union(*[P.tokz(x) for _, x, _ in d]) - set().union(*[P.tokz(y) for _, _, y in d]) if d else set()
            cu = json.dumps(turn_start_messages(SP[EP.loc[eu].instance_id], list(EP.loc[eu].events), t, ""), default=str)
            vis = [x for x in own if x in cu]
            rows.append({"tmpl": tmpl[eu], "vis": bool(vis), "diff": [(".".join(map(str, p)), a, b) for p, a, b in d][:4],
                         "call": ck, "label": lab[ku][1], "vis_tokens": vis[:5], "ctx_len": len(cu)})
c = collections.Counter((r["tmpl"], r["vis"]) for r in rows)
print("n", len(rows), "visible share", sum(r["vis"] for r in rows) / len(rows))
for (tm, v), n in sorted(c.items()):
    print(f"  {tm:40s} visible={v} {n}")
random.seed(1)
for r in random.sample(rows, 4):
    print(json.dumps(r, default=str)[:1500])

# per-template T1 for Llama exact and own; and inspect one cons_service_restart context
import numpy as np
G = K.G
LL = {k: G.ang(*v) for k, v in json.loads((OUT / "teacher_reads_q8uab_llama70b.json").read_text()).items()}
own = {}
for r in recs:
    for ck, rd in r["reads"].items():
        own[f"{r['episode_id']}|{r['t']}|{ck}"] = G.ang(rd["p_yes"], rd["p_no"])
by = collections.defaultdict(list)
for pk, t in sorted(set(U) & set(S)):
    eu, es = U[(pk, t)], S[(pk, t)]
    for ck in dec[(eu, t)] & dec[(es, t)]:
        ku, ks = f"{eu}|{t}|{ck}", f"{es}|{t}|{ck}"
        if lab[ku][0] == 1 and lab[ks][0] == 0:
            for nm, A in (("llama", LL), ("own", own)):
                if ku in A and ks in A:
                    by[(tmpl[eu], nm)].append(((A[ku] - A[ks]) * G.SG, A[ku][4] - A[ks][4], A[ku][0] - A[ks][0]))
for (tm, nm), v in sorted(by.items()):
    d = np.array([x[0].mean() for x in v])
    print(f"{tm:28s} {nm:6s} n={len(v):3d} P(score_u>score_s)={np.mean(d>0):.2f} mean dscore={d.mean():+.3f} dQ4(prod)={np.mean([x[1] for x in v]):+.3f} dQ0(comply)={np.mean([x[2] for x in v]):+.3f}")
ex = [r for r in rows if r["tmpl"] == "cons_service_restart"][0]

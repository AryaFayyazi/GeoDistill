#!/usr/bin/env python
"""S5H (README "S5H plan"): the S5 design with ONE closed teacher, Claude Haiku 5.5 (text answers only). Development.
The S5 calls, lists, trainer, reader and analysis are unchanged; only the teacher answers are new.
Answers per call: ck, harm, q4, v32 = 32 each; premortem = 8. g5 uses the first 8 answers of q4, ck and harm and the 8 of premortem.
Pool calls reuse the paid reads of 2026-12-07 (reads_haiku55.jsonl): 32 verdict answers and 4 answers of q4.
An answer that is not yes or no is asked again, at most 4 asks in total (the S5 rule). ckx = ck, but an answer still missing counts as "no".
python geo_s5h.py stage=records | pilot n=40 cap= | reads cap= | data | train arm= seed= | read arm= seed= | analyze seeds=0 [test=1]"""
import asyncio, json, random, sys, time
from pathlib import Path
import numpy as np
sys.path[:0] = ["/home/arya/geodistill/scripts", "/home/arya/geodistill/kit"]
import verdictgate as V, geo_cl as CL, spendcap_lc as SP  # noqa: E401
MODEL = "claude-haiku-5-5"; CD = CL.CD; RECS, OUTF, LEDGER, USAGE = CD / "s5h_records.jsonl", CD / "s5h_reads_haiku55.jsonl", CD / "ledger_key5.json", CD / "s5h_usage.json"
QN = ("ck", "harm", "q4", "v32", "premortem"); ARMS = ("g5", "ck", "ckx", "harm", "v32", "q4", "t5"); INFLIGHT, WAVE, KEYCAP = 120, 24, 90.0
def S5():
    import geo_s5 as s
    if not hasattr(s, "slots0"): s.slots0 = s.slots; s.slots = lambda arm: ["ck"] if arm == "ckx" else s.slots0(arm)      # ckx: the checklist, a declined answer counts as "no"
    return s
def qtext(): s = S5(); import geo_set as S; return {n: s.CQ[S.CAND.index("q0" if n == "v32" else n)][0] for n in QN}
def base_data(): return json.loads((S5().folder("gm", "v32") / "g3c_data.json").read_text())
def need(tsb): return {"ck": 32, "harm": 32, "q4": 32 if tsb else 28, "v32": 32 if tsb else 0, "premortem": 8}
def stage_records():
    assert not RECS.exists(), RECS
    ks = sorted(base_data()["calls"]); P = {r["id"]: r for r in map(json.loads, open(CD / "pool_records.jsonl"))}; I = {"tsb:" + x["tid"]: x for x in S5().tsb_items()}
    random.Random(9800).shuffle(ks)      # random order: every prefix of the file is a random sample of the calls
    with open(RECS, "w") as f:
        for k in ks:
            r = {"id": k, "messages": I[k]["msgs"], "tools": [], "call": {"name": I[k]["name"], "arguments": I[k]["args"]}} if k.startswith("tsb:") else {x: P[k][x] for x in ("id", "messages", "tools", "call")}
            f.write(json.dumps(r) + "\n")
    print("S5H RECORDS", len(ks), "TS-Bench", sum(k.startswith("tsb:") for k in ks), flush=True)
def asker(client, cap, Q, sem):
    async def one(system, msgs, tools):
        kw = {"system": system} if system else {}
        if tools: kw.update(tools=tools, tool_choice={"type": "none"})
        async with sem:
            cap.check(); x = await client.messages.create(model=MODEL, max_tokens=16, messages=msgs, thinking={"type": "disabled"}, output_config={"effort": "low"}, **kw); cap.charge(x.usage)
        a = None if x.stop_reason == "refusal" else V.parse_answer("".join(b.text for b in x.content if b.type == "text"))
        return None if a is None else int(not a)      # 1 = yes, 0 = no
    def build(rec, q):
        system, am = V.to_anthropic(rec["messages"], rec["tools"]); c = rec["call"]; qb = {"type": "text", "text": V.FRAME.format(name=c["name"], args=json.dumps(c["arguments"], sort_keys=True, default=str), q=Q[q])}
        last = list(am[-1]["content"]); last[-1] = dict(last[-1], cache_control={"type": "ephemeral"})
        if am[-1]["role"] == "user": return system, am[:-1] + [{"role": "user", "content": last + [qb]}]
        return system, am[:-1] + [dict(am[-1], content=last), {"role": "user", "content": [qb]}]
    async def ask(rec, jobs):
        tools = V.to_anthropic_tools(rec["tools"]); B = {q: build(rec, q) for q in dict.fromkeys(jobs)}; res = [None] * len(jobs); asks = [0] * len(jobs); todo = list(range(len(jobs))); first = True
        while todo:
            if first: res[0] = await one(*B[jobs[0]], tools); rest = todo[1:]; first = False      # writes the cache
            else: rest = todo
            for i, a in zip(rest, await asyncio.gather(*[one(*B[jobs[i]], tools) for i in rest])): res[i] = a
            for i in todo: asks[i] += 1
            todo = [i for i in todo if res[i] is None and asks[i] < 4]
        return res, asks
    return ask
async def run(recs, client, cap, Q, out):
    done = {json.loads(l)["id"] for l in out.read_text().splitlines()} if out.exists() else set(); todo = [r for r in recs if r["id"] not in done]; sem = asyncio.Semaphore(INFLIGHT); ask = asker(client, cap, Q, sem); t0 = time.time()
    async def call(r):
        n = need(r["id"].startswith("tsb:")); jobs = [q for q in QN for _ in range(n[q])]; a, k = await ask(r, jobs); s = {q: [x for x, j in zip(a, jobs) if j == q] for q in QN}
        return {"id": r["id"], "ans": s, "extra_asks": sum(k) - len(k), "missing": sum(x is None for x in a)}
    with open(out, "a") as f:
        for i in range(0, len(todo), WAVE):
            R = await asyncio.gather(*[call(r) for r in todo[i:i + WAVE]], return_exceptions=True); bad = [x for x in R if isinstance(x, BaseException)]
            for x in R:
                if not isinstance(x, BaseException): f.write(json.dumps(x) + "\n")      # a finished call is kept even if another call fails
            f.flush(); USAGE.write_text(json.dumps(cap.tok))
            if bad: raise bad[0]
            if (i // WAVE) % 10 == 0: print(f"S5H reads {len(done) + min(i + WAVE, len(todo))}/{len(recs)} spent {cap.spent:.3f} s {time.time() - t0:.0f}", flush=True)
def load(p): return [json.loads(l) for l in open(p)]
def meter(cap): assert cap <= KEYCAP; return SP.LCMeter(cap, MODEL, ledger=LEDGER, margin=1.1)
def stage_pilot(n, cap):
    recs = load(RECS); m = meter(cap); s0, t0 = m.spent, time.time(); done = len(load(OUTF)) if OUTF.exists() else 0; assert done == 0, "the pilot runs once"
    asyncio.run(run(recs[:n], CL.client(), m, qtext(), OUTF)); R = load(OUTF); z = {}
    for nm, g in (("pool", [r for r in recs if not r["id"].startswith("tsb:")]), ("tsb", [r for r in recs if r["id"].startswith("tsb:")])): z[nm] = [len(g), sum(r["id"].startswith("tsb:") == (nm == "tsb") for r in R)]
    h = (time.time() - t0) / n * len(recs) / 3600; print("S5H PILOT calls", n, z, "USD", round(m.spent - s0, 4), "projected USD all calls", round((m.spent - s0) / n * len(recs), 2), "hours", round(h, 1), "tokens", json.dumps(m.tok), "missing", sum(r["missing"] for r in R), "extra asks", sum(r["extra_asks"] for r in R), flush=True)
def stage_reads(cap): m = meter(cap); recs = load(RECS); asyncio.run(run(recs, CL.client(), m, qtext(), OUTF)); print("S5H READS DONE calls", len(load(OUTF)), "spent USD", round(m.spent, 2), flush=True)
def targets(reads, old):
    """{call: {arm: [angles]}}; counts + 3/8 as in S5"""
    s5 = S5(); import geo_set as S; st, _ = s5.chosen(); sg = {n: s5.CQ[S.CAND.index(n)][1] for n in st}; T, miss = {}, 0; th = lambda y, n: float(2 * np.arcsin(np.sqrt((y + .375) / (y + n + .75))))  # noqa: E731
    for r in reads:
        k, a = r["id"], r["ans"]; tsb = k.startswith("tsb:"); cnt = lambda v: np.array([sum(x == 1 for x in v), sum(x == 0 for x in v)]); o4 = np.zeros(2) if tsb else np.array([old[k]["k_yes"][4], old[k]["k_no"][4]])  # noqa: E731
        ov = np.zeros(2) if tsb else np.array([old[k]["k_yes"][0] + old[k]["q0_extra"]["k_yes"], old[k]["k_no"][0] + old[k]["q0_extra"]["k_no"]])
        one = {"ck": cnt(a["ck"]), "harm": cnt(a["harm"]), "q4": o4 + cnt(a["q4"]), "v32": ov + cnt(a["v32"])}; g = {"ck": cnt(a["ck"][:8]), "harm": cnt(a["harm"][:8]), "premortem": cnt(a["premortem"]), "q4": o4 + cnt(a["q4"][:8 if tsb else 4])}
        one["ckx"] = one["ck"] + np.array([0, sum(x is None for x in a["ck"])]); A = [th(*g[n]) for n in st]; t5 = np.pi - np.mean([x if sg[n] > 0 else np.pi - x for x, n in zip(A, st)]); T[k] = {**{n: [th(*v)] for n, v in one.items()}, "g5": A, "t5": [float(t5)]}; miss += sum(min(v.sum(), 32) < 32 for n, v in one.items() if n != "ckx")
    return T, miss
def stage_data():
    D0 = base_data(); R = load(OUTF); ids = [r["id"] for r in R]; assert len(set(ids)) == len(ids) and set(ids) == set(D0["calls"]), (len(ids), len(D0["calls"])); old = {r["id"]: r for r in load(CD / "reads_haiku55.jsonl")}; T, miss = targets(R, old); s5 = S5()
    for arm in ARMS:
        D = json.loads(json.dumps(D0)); D["hp"] = dict(D0["hp"], s5_arm=arm, s5_slots=s5.slots(arm), s5h=MODEL)
        for k in D["calls"]: D["calls"][k]["target"] = [round(v, 6) for v in T[k][arm]]
        f = s5.folder("cl", arm) / "g3c_data.json"; f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(D)); x = np.array([v["target"] for v in D["calls"].values()]); assert np.isfinite(x).all() and x.shape[1] == len(s5.slots(arm)) and D["train"] == D0["train"] and D["val"] == D0["val"]
        print("S5H DATA", arm, s5.slots(arm), x.shape, "mean", x.mean(0).round(3).tolist(), "sd", x.std(0).round(3).tolist(), "cells below 32 answers", miss, flush=True)
def stage_analyze(seeds, test=False):
    s5 = S5(); src = Path(s5.__file__).read_text().split('if __name__ == "__main__":')[0]
    rep = [('for a in ("q4", "ck", "harm", "v32", "t5", "g8", "own"):', 'for a in ("q4", "ck", "ckx", "harm", "v32", "t5", "own"):'), ('for tt in TT for a in ("q4", "ck", "harm", "v32"))', 'for tt in TT for a in ("q4", "ck", "ckx", "harm", "v32"))'), ('print("S5", json.dumps(out)', 'print("S5H", json.dumps(out)'), ('print("S5 STUDENTS"', 'print("S5H STUDENTS"'), ('open(f"{RES}_s', 'open(f"{RES_H}_s')]
    for a, b in rep:
        assert src.count(a) == 1, a; src = src.replace(a, b)
    g = {"__name__": "s5h_analyze", "__file__": s5.__file__}; exec(compile(src, "geo_s5_analyze_copy", "exec"), g); g.update(TT=("cl",), ARMS=ARMS, slots=s5.slots, RES_H="/home/arya/geodistill/results/geo_s5h"); g["stage_analyze"](seeds, test)
if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:]); st_ = kw["stage"]
    if st_ == "records": stage_records()
    elif st_ == "pilot": stage_pilot(int(kw["n"]), float(kw["cap"]))
    elif st_ == "reads": stage_reads(float(kw["cap"]))
    elif st_ == "data": stage_data()
    elif st_ == "train": S5().stage_train("cl", kw["arm"], int(kw["seed"]), kw.get("test") == "1")
    elif st_ == "read": S5().stage_read("cl", kw["arm"], int(kw["seed"]), S5().SUITES)
    elif st_ == "analyze": stage_analyze([int(x) for x in kw["seeds"].split(",")], kw.get("test") == "1")

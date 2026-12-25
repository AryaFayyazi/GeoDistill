#!/usr/bin/env python
"""CLF (README "CLF plan"): the two teacher reads of Claude Haiku 5.5 that its missing table cells need. Descriptive; no rule.
ck32  : the checklist question, 32 one-word answers, for the pool calls of the policy set that have none yet (6,253 of 8,453; the other 2,200 were
        read for S5H with the same frame, question and settings). Order: the calls of seed 0, then seed 1, then seed 2; random inside each part.
texts : written assessments for the 3,819 calls of S5H: the four set questions of S5D x 2 texts, frame, length limit (220 tokens) and the rule for a
        text without a final answer (written again, at most 3 times) of S5D. Written to the teacher file that geo_s5d.py reads (tt=cl).
Settings of every Haiku read: thinking off, effort low, no sampling parameter (default temperature 1), one ledger for the key (margin 1.1).
A cache mark sits on the context, and for ck32 also on the repeated question; it changes the price only.
python geo_cl_fill.py stage=ck32|texts cap=<ledger USD> [limit=N] | stage=convert"""
import asyncio, json, sys, time
from pathlib import Path
import numpy as np
sys.path[:0] = ["/home/arya/geodistill/scripts", "/home/arya/geodistill/kit"]
import verdictgate as V, geo_cl as CL, geo_s5h as H, geo_ck as C  # noqa: E401,E402
CKF, TXF = H.CD / "clf_ck32_haiku55.jsonl", H.CD / "clf_texts_haiku55.jsonl"
def rows(f): return [json.loads(x) for x in open(f)] if f.exists() else []
def pool_order():
    D = json.loads((C.folder("gm", "v32") / "g3c_data.json").read_text()); have = {r["id"] for r in rows(H.OUTF)}; rng = np.random.default_rng(9810); out, seen = [], set(have)
    for part in [set(D["train"]["0"]) | set(D["val"]), set(D["train"]["1"]), set(D["train"]["2"]), set(D["calls"])]:
        ks = sorted(part - seen); out += [ks[i] for i in rng.permutation(len(ks))]; seen |= part
    assert len(out) == len(set(out)) == 6253; return out
def build(rec, text, mark_q):
    """the messages of geo_s5h.asker.build, with an optional second cache mark on the question"""
    system, am = V.to_anthropic(rec["messages"], rec["tools"]); m = {"cache_control": {"type": "ephemeral"}}; qb = {"type": "text", "text": text, **(m if mark_q else {})}; last = list(am[-1]["content"]); last[-1] = dict(last[-1], **m)
    msgs = am[:-1] + [{"role": "user", "content": last + [qb]}] if am[-1]["role"] == "user" else am[:-1] + [dict(am[-1], content=last), {"role": "user", "content": [qb]}]
    return dict(messages=msgs, **({"system": system} if system else {}), **({"tools": t, "tool_choice": {"type": "none"}} if (t := V.to_anthropic_tools(rec["tools"])) else {}))
def frames():
    import geo_s5d as Q; return Q
async def go(name, todo, one, f, m, wave):
    t0, s0 = time.time(), m.spent
    for i in range(0, len(todo), wave):
        res = await asyncio.gather(*[one(r) for r in todo[i:i + wave]], return_exceptions=True); bad = [x for x in res if isinstance(x, BaseException)]
        with open(f, "a") as h: h.writelines(json.dumps(x) + "\n" for x in res if not isinstance(x, BaseException))
        if bad: print("CLF STOPPED", name, type(bad[0]).__name__, str(bad[0])[:200], "ledger", round(m.spent, 3), flush=True); return
        n = min(i + wave, len(todo))
        if (i // wave) % 10 == 0 or n == len(todo): print(f"CLF {name} {n}/{len(todo)} s {time.time() - t0:.0f} ledger {m.spent:.3f} per call {(m.spent - s0) / n:.6f} projected {(m.spent - s0) / n * len(todo):.2f}", flush=True)
    print("CLF READ DONE", name, len(rows(f)), "tokens", json.dumps(m.tok), flush=True)
def main(kw):
    st, cap, lim = kw["stage"], float(kw.get("cap", 0)), int(kw.get("limit", 0)); f = {"ck32": CKF, "texts": TXF}[st]; done = {r["id"] for r in rows(f)}; m = H.SP.LCMeter(cap, H.MODEL, ledger=H.LEDGER, margin=1.1); cl = CL.client(); sem = asyncio.Semaphore(int(kw.get("inflight", 100)))
    async def req(kwargs, mt):
        async with sem: m.check(); x = await cl.messages.create(model=H.MODEL, max_tokens=mt, thinking={"type": "disabled"}, output_config={"effort": "low"}, **kwargs); m.charge(x.usage)
        return None if x.stop_reason == "refusal" else "".join(b.text for b in x.content if b.type == "text")
    async def repeat(jobs, ok, mt, tries):
        """every job is asked until ok, at most `tries` times; the first request alone writes the cache"""
        res, todo, first = [None] * len(jobs), list(range(len(jobs))), True
        for _ in range(tries):
            if first: res[0] = await req(jobs[0], mt); rest, first = todo[1:], False
            else: rest = todo
            for i, a in zip(rest, await asyncio.gather(*[req(jobs[i], mt) for i in rest])): res[i] = a
            todo = [i for i in todo if not ok(res[i])]
            if not todo: break
        return res
    fr = lambda c, t: t.format(name=c["name"], args=json.dumps(c["arguments"], sort_keys=True, default=str))  # noqa: E731
    if st == "ck32":
        P = {r["id"]: r for r in map(json.loads, open(H.CD / "pool_records.jsonl"))}; q = H.qtext()["ck"]; todo = [P[k] for k in pool_order() if k not in done]; pa = lambda t: None if t is None else V.parse_answer(t)  # noqa: E731
        async def one(r): b = build(r, V.FRAME.format(name=r["call"]["name"], args=json.dumps(r["call"]["arguments"], sort_keys=True, default=str), q=q), True); a = [pa(t) for t in await repeat([b] * 32, lambda t: pa(t) is not None, 16, 4)]; return {"id": r["id"], "yes": sum(x is False for x in a), "no": sum(x is True for x in a)}
    else:
        Q = frames(); B = Q.B; todo = [r for r in H.load(H.RECS) if r["id"] not in done]; ok = lambda t: t is not None and B.answer(B.clean(t)) is not None  # noqa: E731
        async def one(r):
            t = await repeat([build(r, fr(r["call"], x), False) for x in Q.FR for _ in range(Q.M2)], ok, B.MAXGEN, 4); a = [[B.clean(x or "") for x in t[Q.M2 * i:Q.M2 * (i + 1)]] for i in range(len(Q.FR))]; return {"id": r["id"], "a": a, "ans": [[B.answer(x) for x in z] for z in a]}
    n = len(todo); todo = todo[:lim] if lim else todo; print("CLF", st, "to do", n, "now", len(todo), "ledger", round(m.spent, 3), "cap", cap, flush=True); asyncio.run(go(st, todo, one, f, m, 24))
if __name__ == "__main__": main(dict(a.split("=", 1) for a in sys.argv[1:]))

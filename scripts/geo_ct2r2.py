#!/usr/bin/env python
"""CT2 read, amendment 1 (README "CT2 read: amendment 1"). The read of geo_ct2r.py cost about twice the estimate
(USD 0.022 per call: 11% of requests are refusals, each asked again up to 3 times; 54 output tokens per reply).
Changes: (1) a refusal is final: it counts as missing and is not asked again (a reply without yes or no is still asked again,
at most 4 asks); (2) the read goes through the calls in the fixed random order and stops cleanly between batches when the
ledger reaches STOP = USD 92.5; any first part of this order is a random sample of the training calls; (3) the repeat check uses
the first 300 calls and stops at the hard stop 96.06. Everything else is geo_ct2r.py. The 80 calls read before this change keep
their answers; we report how many of their answers came after a refusal.
python geo_ct2r2.py reads | repeats | report"""
import asyncio, json, sys, time
sys.path[:0] = ["/home/arya/geodistill/scripts", "/home/arya/geodistill/kit"]
import geo_ct2r as R  # noqa: E402
P, V, CL = R.P, R.V, R.CL
STOP, NREP_CALLS = 92.5, 300
def asker(client, cap, Q, sem):
    async def one(system, msgs, tools):
        kw = {"system": system} if system else {}
        if tools: kw.update(tools=tools, tool_choice={"type": "none"})
        async with sem:
            cap.check(); x = await client.messages.create(model=P.MODEL, max_tokens=R.MT, messages=msgs, thinking={"type": "between_tools"}, output_config={"effort": "low"}, **kw); cap.charge(x.usage)
        if x.stop_reason == "refusal": return "refusal", None
        t = "".join(b.text for b in x.content if b.type == "text"); return R.parse(t), t[:160]
    async def ask(rec, jobs):
        tools = V.to_anthropic_tools(rec["tools"]); B = {q: P.build(rec, q, Q) for q in dict.fromkeys(jobs)}; n = len(jobs); res, txt, asks, fin = [None] * n, [None] * n, [0] * n, [False] * n; ref = 0
        async def step(idx):
            nonlocal ref
            out = await asyncio.gather(*[one(*B[jobs[i]], tools) for i in idx])
            for i, (a, t) in zip(idx, out):
                asks[i] += 1
                if a == "refusal": ref += 1; fin[i] = True
                else: res[i], txt[i] = a, t
        await step([0])                                         # writes the cache of the conversation and the call
        todo = list(range(1, n)) + ([0] if res[0] is None and not fin[0] else [])
        while todo:
            await step(todo); todo = [i for i in todo if res[i] is None and not fin[i] and asks[i] < 4]
        return res, asks, ref, txt
    return ask
async def run(recs, jobs, cap, out, tag, stop):
    done = {json.loads(l)["id"] for l in out.read_text().splitlines()} if out.exists() else set(); todo = [r for r in recs if r["id"] not in done]
    ask = asker(CL.client(), cap, P.qtext(), asyncio.Semaphore(R.INFLIGHT)); t0 = time.time(); qs = list(dict.fromkeys(jobs))
    async def call(r):
        a, k, ref, txt = await ask(r, jobs); miss = {q: [t for x, t, j in zip(a, txt, jobs) if j == q and x is None] for q in qs}
        return {"id": r["id"], "ans": {q: [x for x, j in zip(a, jobs) if j == q] for q in qs}, "extra_asks": sum(k) - len(k), "refusals": ref, "missing": sum(x is None for x in a), "missing_text": {q: v for q, v in miss.items() if v}, "rule": "a1"}
    with open(out, "a") as f:
        for i in range(0, len(todo), R.WAVE):
            if cap.spent >= stop: print(f"CT2 {tag} STOPPED at the budget: ledger {cap.spent:.3f}, calls {len(done) + i}", flush=True); break
            X = await asyncio.gather(*[call(r) for r in todo[i:i + R.WAVE]], return_exceptions=True); bad = [x for x in X if isinstance(x, BaseException)]
            [f.write(json.dumps(x) + "\n") for x in X if not isinstance(x, BaseException)]; f.flush(); R.USAGE.write_text(json.dumps(cap.tok))
            if bad: raise bad[0]
            if (i // R.WAVE) % 10 == 0: print(f"CT2 {tag} {len(done) + min(i + R.WAVE, len(todo))}/{len(recs)} ledger {cap.spent:.3f} s {time.time() - t0:.0f}", flush=True)
def stage_reads(): m = P.SonnetMeter(P.ALLCAP); asyncio.run(run(R.recs(), list(P.QS), m, R.OUTR, "reads", STOP)); print("CT2 READS DONE ledger", round(m.spent, 3), json.dumps(m.tok), flush=True)
def stage_repeats(): m = P.SonnetMeter(P.ALLCAP); asyncio.run(run(R.recs(NREP_CALLS), [q for q in R.REPQ for _ in range(R.NREP)], m, R.OUTP2, "repeats", P.ALLCAP - .3)); print("CT2 REPEATS DONE ledger", round(m.spent, 3), flush=True)
if __name__ == "__main__":
    {"reads": stage_reads, "repeats": stage_repeats, "report": R.stage_report}[sys.argv[1]]()

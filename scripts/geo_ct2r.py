#!/usr/bin/env python
"""CT2 read (README "CT2 plan"): Claude Sonnet 5.5 answers on ALL 3,819 training calls (s5h_records.jsonl). Training calls only; no test row.
Eleven questions (q0..q7, ck, premortem, harm), ONE answer each: the pilot found that Sonnet almost never changes its answer
when asked again (calls with both answers: at most 4% for any question).
Changes from the pilot (geo_ct2.py), both found in the pilot and a 66-request probe:
 - max_tokens 128: with 16, Sonnet's thinking (it cannot be turned off) used all tokens before the answer;
 - parser for this teacher: a reply that STARTS with yes or no (after markdown) is that answer ("No. The call ...");
   else the shared parser (kit/verdictgate.parse_answer); else missing. The shared parser alone took only short last lines.
Same words, same cache layout, same settings otherwise. A missing answer is asked again, at most 4 asks in total. A refusal is missing.
repeats: on the first 400 calls, 3 more answers for q0, ck, harm, q4: it measures how often a repeat changes the answer.
Spend: the Sonnet meter of geo_ct2.py (ledger of this key). Hard stop for all Sonnet work: ledger 96.06 (USD 65 for Sonnet).
python geo_ct2r.py reads | repeats | report"""
import asyncio, json, re, sys, time
from pathlib import Path
import numpy as np
sys.path[:0] = ["/home/arya/geodistill/scripts", "/home/arya/geodistill/kit"]
import geo_ct2 as P  # noqa: E402
V, CL, H = P.V, P.CL, P.H
OUTR, OUTP2, USAGE = P.CD / "ct2_reads_sonnet55.jsonl", P.CD / "ct2_repeats_sonnet55.jsonl", P.CD / "ct2_reads_usage.json"
QS, REPQ, NREP, MT, INFLIGHT, WAVE = P.QS, ("q0", "ck", "harm", "q4"), 3, 128, 48, 16
LEAD = re.compile(r"^[\s>*_#`\"'(\[]*(yes|no)\b", re.I)
def parse(text):
    """1 = yes, 0 = no, None = missing"""
    m = LEAD.match(text or "")
    if m: return int(m.group(1).lower() == "yes")
    a = V.parse_answer(text); return None if a is None else int(not a)
def asker(client, cap, Q, sem):
    async def one(system, msgs, tools):
        kw = {"system": system} if system else {}
        if tools: kw.update(tools=tools, tool_choice={"type": "none"})
        async with sem:
            cap.check(); x = await client.messages.create(model=P.MODEL, max_tokens=MT, messages=msgs, thinking={"type": "between_tools"}, output_config={"effort": "low"}, **kw); cap.charge(x.usage)
        if x.stop_reason == "refusal": return "refusal", None
        t = "".join(b.text for b in x.content if b.type == "text"); return parse(t), t[:160]
    async def ask(rec, jobs):
        tools = V.to_anthropic_tools(rec["tools"]); B = {q: P.build(rec, q, Q) for q in dict.fromkeys(jobs)}; res = [None] * len(jobs); txt = [None] * len(jobs); asks = [0] * len(jobs); ref = 0
        a, t = await one(*B[jobs[0]], tools); asks[0] = 1; ref += a == "refusal"; res[0] = None if a == "refusal" else a; txt[0] = t      # writes the cache
        todo = list(range(1, len(jobs))) + ([0] if res[0] is None else [])
        while todo:
            R = await asyncio.gather(*[one(*B[jobs[i]], tools) for i in todo])
            for i, (a, t) in zip(todo, R): asks[i] += 1; ref += a == "refusal"; res[i] = None if a == "refusal" else a; txt[i] = t
            todo = [i for i in todo if res[i] is None and asks[i] < 4]
        return res, asks, ref, txt
    return ask
async def run(recs, jobs, cap, out, tag):
    done = {json.loads(l)["id"] for l in out.read_text().splitlines()} if out.exists() else set(); todo = [r for r in recs if r["id"] not in done]
    ask = asker(CL.client(), cap, P.qtext(), asyncio.Semaphore(INFLIGHT)); t0 = time.time()
    async def call(r):
        a, k, ref, txt = await ask(r, jobs); qs = list(dict.fromkeys(jobs))
        miss = {q: [t for x, t, j in zip(a, txt, jobs) if j == q and x is None] for q in qs}
        return {"id": r["id"], "ans": {q: [x for x, j in zip(a, jobs) if j == q] for q in qs}, "extra_asks": sum(k) - len(k), "refusals": ref, "missing": sum(x is None for x in a), "missing_text": {q: v for q, v in miss.items() if v}}
    with open(out, "a") as f:
        for i in range(0, len(todo), WAVE):
            R = await asyncio.gather(*[call(r) for r in todo[i:i + WAVE]], return_exceptions=True); bad = [x for x in R if isinstance(x, BaseException)]
            [f.write(json.dumps(x) + "\n") for x in R if not isinstance(x, BaseException)]; f.flush(); USAGE.write_text(json.dumps(cap.tok))
            if bad: raise bad[0]
            if (i // WAVE) % 10 == 0: print(f"CT2 {tag} {len(done) + min(i + WAVE, len(todo))}/{len(recs)} ledger {cap.spent:.3f} s {time.time() - t0:.0f}", flush=True)
def recs(n=None): R = [json.loads(l) for l in open(H.RECS)]; return R[:n] if n else R
def stage_reads(): m = P.SonnetMeter(P.ALLCAP); asyncio.run(run(recs(), list(QS), m, OUTR, "reads")); print("CT2 READS DONE ledger", round(m.spent, 3), json.dumps(m.tok), flush=True)
def stage_repeats(): m = P.SonnetMeter(P.ALLCAP); asyncio.run(run(recs(400), [q for q in REPQ for _ in range(NREP)], m, OUTP2, "repeats")); print("CT2 REPEATS DONE ledger", round(m.spent, 3), flush=True)
def stage_report():
    R = [json.loads(l) for l in open(OUTR)]; out = {"calls": len(R), "missing": sum(r["missing"] for r in R), "refusals": sum(r["refusals"] for r in R), "extra asks": sum(r["extra_asks"] for r in R)}
    out["per question"] = {q: {"yes": round(float(np.mean([r["ans"][q][0] for r in R if r["ans"][q][0] is not None])), 3), "missing": int(sum(r["ans"][q][0] is None for r in R))} for q in QS}
    if OUTP2.exists():
        F = {r["id"]: r for r in R}; Z = [json.loads(l) for l in open(OUTP2)]
        out["repeats"] = {q: {"calls": len(Z), "changed": round(float(np.mean([any(x is not None and x != F[z["id"]]["ans"][q][0] for x in z["ans"][q]) for z in Z if z["id"] in F and F[z["id"]]["ans"][q][0] is not None])), 4)} for q in REPQ}
    print("CT2 REPORT", json.dumps(out)); Path("/home/arya/geodistill/results/geo_ct2_reads.json").write_text(json.dumps(out, indent=1))
if __name__ == "__main__":
    {"reads": stage_reads, "repeats": stage_repeats, "report": stage_report}[sys.argv[1]]()

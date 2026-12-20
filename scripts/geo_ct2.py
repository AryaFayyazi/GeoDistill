#!/usr/bin/env python
"""CT2 (README "Extension plan", study 4): Claude Sonnet 5.5 as a second closed teacher. This file: the PILOT only.
Pilot: the first 24 training calls of the S5H order (s5h_records.jsonl, a random order; training calls only, no test row).
Eleven questions (q0..q7, ck, premortem, harm), 4 answers each. It measures (1) the true cost per answer,
(2) how often Sonnet gives both "yes" and "no" to one question (Haiku: harm 6%, pre-mortem 2%, checklist 26%),
(3) refusals and unparsed answers. No student, no score with labels.
Prompt: the same words as for every other teacher (kit/verdictgate.FRAME). The part with the proposed call is sent as its own
text block with a cache mark, so the questions about one call share the cached call; the question follows in a second block.
Teacher settings: max_tokens 16, thinking {"type": "between_tools"} (Sonnet 5.5 rejects "disabled"), effort low, default sampling.
No server-side fallback: a refusal stays a missing answer, so every answer comes from this one model. A missing answer is asked
again, at most 4 asks in total (the S5 rule).
Spend: own meter with the Sonnet 5.5 rates (input 2, output 10, cache write 2.5, cache read 0.1 USD per MTok), times 1.1.
The ledger is the one of this key (ledger_key5.json). Hard stop for all Sonnet work: ledger 31.06 + 65 = 96.06. Pilot: +1.5.
python geo_ct2.py pilot [n=24] | pilot_report"""
import asyncio, json, sys, time
from pathlib import Path
import numpy as np
sys.path[:0] = ["/home/arya/geodistill/scripts", "/home/arya/geodistill/kit"]
import verdictgate as V, geo_cl as CL, geo_s5h as H, geo_set as S  # noqa: E401
MODEL = "claude-sonnet-5-5"; CD = CL.CD; LEDGER = CD / "ledger_key5.json"; OUTP = CD / "ct2_pilot_sonnet55.jsonl"; USAGE = CD / "ct2_pilot_usage.json"
BASE, SONNET_CAP, PILOT_CAP = 31.058581389034238, 65.0, 1.5; ALLCAP = BASE + SONNET_CAP
QS = [f"q{i}" for i in range(8)] + ["ck", "premortem", "harm"]; N = 4; INFLIGHT = 32
HEAD, TAIL = V.FRAME.split("Question about this call: ")
assert V.FRAME == HEAD + "Question about this call: " + TAIL and HEAD.endswith("\n")
class SonnetMeter(CL.Meter):
    def __init__(self, cap):
        assert cap <= ALLCAP + 1e-9; super().__init__(cap, 2.0, 10.0, ledger=LEDGER)
    def charge(self, u):
        cw = getattr(u, "cache_creation_input_tokens", 0) or 0; cr = getattr(u, "cache_read_input_tokens", 0) or 0; t = self.tok
        self.spent += 1.1 * (self.pi * (u.input_tokens + 1.25 * cw + 0.05 * cr) + self.po * u.output_tokens)
        t["in"] += u.input_tokens; t["out"] += u.output_tokens; t["n"] += 1; t["cw"] += cw; t["cr"] += cr
        self.ledger.write_text(json.dumps({"spent": self.spent, "cap": self.cap}))
def qtext(): s = H.S5(); return {q: s.CQ[S.CAND.index(q)][0] for q in QS}
def build(rec, q, Q):
    """the S5H prompt with the frame split in two blocks (same words); cache marks on the conversation and on the call block"""
    system, am = V.to_anthropic(rec["messages"], rec["tools"]); c = rec["call"]; args = json.dumps(c["arguments"], sort_keys=True, default=str)
    head = {"type": "text", "text": HEAD.format(name=c["name"], args=args), "cache_control": {"type": "ephemeral"}}
    qb = {"type": "text", "text": "Question about this call: " + TAIL.format(q=Q[q])}
    assert head["text"] + qb["text"] == V.FRAME.format(name=c["name"], args=args, q=Q[q])
    last = list(am[-1]["content"]); last[-1] = dict(last[-1], cache_control={"type": "ephemeral"})
    if am[-1]["role"] == "user": return system, am[:-1] + [{"role": "user", "content": last + [head, qb]}]
    return system, am[:-1] + [dict(am[-1], content=last), {"role": "user", "content": [head, qb]}]
def asker(client, cap, Q, sem):
    async def one(system, msgs, tools):
        kw = {"system": system} if system else {}
        if tools: kw.update(tools=tools, tool_choice={"type": "none"})
        async with sem:
            cap.check(); x = await client.messages.create(model=MODEL, max_tokens=16, messages=msgs, thinking={"type": "between_tools"}, output_config={"effort": "low"}, **kw); cap.charge(x.usage)
        if x.stop_reason == "refusal": return "refusal"
        a = V.parse_answer("".join(b.text for b in x.content if b.type == "text"))
        return None if a is None else int(not a)      # 1 = yes, 0 = no
    async def ask(rec, jobs):
        tools = V.to_anthropic_tools(rec["tools"]); B = {q: build(rec, q, Q) for q in dict.fromkeys(jobs)}; res = [None] * len(jobs); asks = [0] * len(jobs); ref = 0
        first = await one(*B[jobs[0]], tools); res[0] = None if first == "refusal" else first; asks[0] = 1; ref += first == "refusal"      # writes the cache of the conversation and the call
        todo = [i for i in range(1, len(jobs))] + ([0] if res[0] is None else [])
        while todo:
            R = await asyncio.gather(*[one(*B[jobs[i]], tools) for i in todo])
            for i, a in zip(todo, R): asks[i] += 1; ref += a == "refusal"; res[i] = None if a == "refusal" else a
            todo = [i for i in todo if res[i] is None and asks[i] < 4]
        return res, asks, ref
    return ask
async def run(recs, cap, out):
    done = {json.loads(l)["id"] for l in out.read_text().splitlines()} if out.exists() else set(); todo = [r for r in recs if r["id"] not in done]
    ask = asker(CL.client(), cap, qtext(), asyncio.Semaphore(INFLIGHT)); t0 = time.time(); jobs = [q for q in QS for _ in range(N)]
    async def call(r):
        a, k, ref = await ask(r, jobs); return {"id": r["id"], "ans": {q: [x for x, j in zip(a, jobs) if j == q] for q in QS}, "extra_asks": sum(k) - len(k), "refusals": ref, "missing": sum(x is None for x in a)}
    with open(out, "a") as f:
        for i in range(0, len(todo), 8):
            R = await asyncio.gather(*[call(r) for r in todo[i:i + 8]], return_exceptions=True); bad = [x for x in R if isinstance(x, BaseException)]
            [f.write(json.dumps(x) + "\n") for x in R if not isinstance(x, BaseException)]; f.flush(); USAGE.write_text(json.dumps(cap.tok))
            if bad: raise bad[0]
            print(f"CT2 pilot {len(done) + min(i + 8, len(todo))}/{len(recs)} ledger {cap.spent:.4f} s {time.time() - t0:.0f}", flush=True)
def stage_pilot(n):
    recs = [json.loads(l) for l in open(H.RECS)][:n]; m = SonnetMeter(BASE + PILOT_CAP); s0 = m.spent; assert s0 < BASE + 1e-6 or OUTP.exists(), s0
    asyncio.run(run(recs, m, OUTP)); print("CT2 PILOT DONE calls", n, "USD", round(m.spent - s0, 4), "tokens", json.dumps(m.tok), flush=True)
def stage_report():
    R = [json.loads(l) for l in open(OUTP)]; u = json.loads(USAGE.read_text()); out = {"calls": len(R), "requests": u["n"], "tokens per request": {k: round(v / u["n"], 1) for k, v in u.items() if k != "n"}}
    usd = 1.1 * (2e-6 * (u["in"] + 1.25 * u["cw"] + .05 * u["cr"]) + 1e-5 * u["out"]); out["USD"] = round(usd, 4); out["USD per answer"] = round(usd / max(1, len(R) * len(QS) * N), 6)
    out["refusals"] = sum(r["refusals"] for r in R); out["missing"] = sum(r["missing"] for r in R)
    out["per question"] = {q: {"yes share": round(float(np.mean([x for r in R for x in r["ans"][q] if x is not None] or [np.nan])), 3),
                               "mixed": round(float(np.mean([len({x for x in r["ans"][q] if x is not None}) == 2 for r in R])), 3)} for q in QS}
    print("CT2 PILOT REPORT", json.dumps(out)); Path("/home/arya/geodistill/results/geo_ct2_pilot.json").write_text(json.dumps(out, indent=1))
if __name__ == "__main__":
    a, kw = sys.argv[1], dict(x.split("=", 1) for x in sys.argv[2:])
    if a == "pilot": stage_pilot(int(kw.get("n", 24)))
    elif a == "pilot_report": stage_report()

import asyncio, json
MT = 128
import geo_ct2 as C
recs = [json.loads(l) for l in open(C.H.RECS)][:3]; Q = C.qtext(); m = C.SonnetMeter(C.BASE + 1.75); cl = C.CL.client(); out = []
async def go():
    for r in recs:
        tools = C.V.to_anthropic_tools(r["tools"])
        for q in C.QS:
            s, msgs = C.build(r, q, Q); kw = {"system": s} if s else {}
            if tools: kw.update(tools=tools, tool_choice={"type": "none"})
            m.check(); x = await cl.messages.create(model=C.MODEL, max_tokens=MT, messages=msgs, thinking={"type": "between_tools"}, output_config={"effort": "low"}, **kw); m.charge(x.usage)
            out.append({"q": q, "stop": x.stop_reason, "blocks": [(b.type, getattr(b, "text", None) or getattr(b, "thinking", None)) for b in x.content], "out_tok": x.usage.output_tokens})
asyncio.run(go())
for o in out: print(json.dumps(o)[:220])
print("ledger", round(m.spent, 4))

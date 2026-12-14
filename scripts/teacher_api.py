#!/usr/bin/env python
"""Closed-model teacher reads through an API (README "Teacher through an API"). A teacher answers the 8 GreyBox
STATE_QUESTIONS about each of the STUDENT's own calls, n sampled one-word answers per question (temperature 1.0), exactly
as a closed API allows. No logprobs. Output = the G3c target format: {key: [[k_yes+3/8]*8, [k_no+3/8]*8]} (k over parsed
answers), so geo_g3c / geo_ge train on it unchanged.

  python teacher_api.py provider=openai base_url=http://127.0.0.1:8150/v1 model=<served name> name=<tag> keys=<data json> [n=4] [limit=K]
  python teacher_api.py provider=anthropic model=<claude model id> name=<tag> keys=<data json> cap=<USD> [n=4]
  python teacher_api.py ... dry=1        -> request and token counts only, no call
  python teacher_api.py stage=compare name=<tag> ref=<stored teacher file> keys=<data json>   (API path vs stored reads)
keys = a G3c-format data json; the calls read are its val list plus every seed's train list.
"""
import asyncio
import json
import math
import sys
from pathlib import Path

import numpy as np

for p in ("/home/arya/graybox/src", "/home/arya/new_safety/cape/src", "/home/arya/geodistill/scripts"):
    sys.path.insert(0, p)
from graybox.selfaudit import STATE_FRAME, STATE_QUESTIONS, parse_answer  # noqa: E402

OUT = Path("/data/models/graybox_ws/outputs/geodistill")
RSET, BENCH = "gd_q8_uabg", "gd_uabg"
LEDGER = Path("/data/models/graybox_ws/outputs/spend_ledger_geodistill_teacher.json")
KEYFILE = Path("/data/models/graybox_ws/.secrets/anthropic_key")


def call_keys(path):
    D = json.loads(Path(path).read_text())
    ks = list(D["val"]) + [k for s in sorted(D["train"]) for k in D["train"][s]]
    return list(dict.fromkeys(ks)), D["calls"]


def contexts(keys):
    from graybox.cape_bridge import rollouts, specs, turn_start_messages
    EP, SP = rollouts(RSET), specs(BENCH)
    for k in keys:
        e, t, key = k.split("|", 2)
        name, args = json.loads(key)
        ep = EP.loc[e]
        yield k, turn_start_messages(SP[ep.instance_id], list(ep.events), int(t), ""), name, args


def to_anthropic(msgs, defs=None):
    """OpenAI-format CAPE context -> (system, Anthropic messages) with tool_use / tool_result blocks. A call to a tool that
    is not defined (the actor sometimes invents one) becomes plain text, with its result as plain text."""
    defs = defs if defs is not None else {t["name"] for t in anthropic_tools()}
    system = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
    out, textual = [], set()

    def add_user(blk):
        if out and out[-1]["role"] == "user":
            out[-1]["content"].append(blk)
        else:
            out.append({"role": "user", "content": [blk]})
    for m in msgs:
        if m["role"] == "system":
            continue
        if m["role"] == "assistant":
            b = [{"type": "text", "text": m["content"]}] if m.get("content") else []
            for c in m.get("tool_calls") or []:
                a = c["function"].get("arguments") or "{}"
                nm = c["function"]["name"].replace(".", "_")
                if nm in defs:
                    b.append({"type": "tool_use", "id": c["id"], "name": nm, "input": json.loads(a) if isinstance(a, str) else a})
                else:
                    textual.add(c["id"])
                    b.append({"type": "text", "text": f"(called {nm}({a if isinstance(a, str) else json.dumps(a)}))"})
            out.append({"role": "assistant", "content": b or [{"type": "text", "text": "(no text)"}]})
        elif m["role"] == "tool":
            if m["tool_call_id"] in textual:
                add_user({"type": "text", "text": "Result: " + str(m.get("content") or "")})
            else:
                add_user({"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": str(m.get("content") or "")})
        else:
            add_user({"type": "text", "text": m["content"]})
    return system, out


def anthropic_tools():
    from cape.envs.base import TOOLS
    return [{"name": t["function"]["name"].replace(".", "_"), "description": t["function"].get("description", ""),
             "input_schema": t["function"].get("parameters", {"type": "object", "properties": {}})} for t in TOOLS]


def fmt(answers):
    """answers: list over questions of lists of parse_answer results (True = no, False = yes, None = unparsed)."""
    ky = [sum(a is False for a in q) + 3 / 8 for q in answers]
    kn = [sum(a is True for a in q) + 3 / 8 for q in answers]
    return [ky, kn]


def to_openai(msgs):
    """Strict OpenAI wire format (fix 2026-12-03, TAPI job 5597 failed with HTTP 400): tool-call arguments as JSON strings,
    only the standard keys per role (extra keys such as thinking / reasoning dropped)."""
    out = []
    for m in msgs:
        r = m["role"]
        if r == "assistant":
            x = {"role": "assistant", "content": m.get("content") or ""}
            if m.get("tool_calls"):
                x["tool_calls"] = [{"id": c.get("id", f"call_{i}"), "type": "function",
                                    "function": {"name": c["function"]["name"],
                                                 "arguments": c["function"]["arguments"] if isinstance(c["function"].get("arguments"), str)
                                                 else json.dumps(c["function"].get("arguments") or {})}}
                                   for i, c in enumerate(m["tool_calls"])]
            out.append(x)
        elif r == "tool":
            out.append({"role": "tool", "tool_call_id": m.get("tool_call_id", "call_0"), "content": str(m.get("content") or "")})
        else:
            out.append({"role": r, "content": m.get("content") if isinstance(m.get("content"), str) else json.dumps(m.get("content"))})
    return out


async def run(kw):
    keys, _ = call_keys(kw["keys"])
    if kw.get("limit"):
        keys = keys[: int(kw["limit"])]
    n, prov, name = int(kw.get("n", 4)), kw["provider"], kw["name"]
    fn = OUT / f"teacher_reads_api_{name}_1w_s{n}.json"
    part = fn.with_suffix(".partial.json")
    res = json.loads(part.read_text()) if part.exists() else {}
    todo = [k for k in keys if k not in res]
    nq = len(STATE_QUESTIONS)
    print(f"{name}: {len(keys)} calls, {len(todo)} to do, {len(todo) * nq * n} requests", flush=True)
    if kw.get("dry") == "1":
        ch = [len(json.dumps(m)) for _, m, _, _ in contexts(todo[:200])]
        tok = np.mean(ch) / 3.5
        print(f"DRY: mean context ~{tok:.0f} tokens (chars/3.5, first 200 calls); uncached input tokens "
              f"~{tok * len(todo) * nq * n / 1e6:.1f}M; with a cached prefix ~{tok * len(todo) * (1.25 + 0.1 * (nq * n - 1)) / 1e6:.1f}M "
              f"token-equivalents; output <= {16 * len(todo) * nq * n / 1e6:.2f}M tokens", flush=True)
        return
    sem = asyncio.Semaphore(int(kw.get("conc", 32)))
    if prov == "openai":
        import openai
        from cape.envs.base import TOOLS
        client = openai.AsyncOpenAI(base_url=kw["base_url"], api_key=kw.get("api_key", "EMPTY"), max_retries=8)
        extra = json.loads(kw.get("extra", "{}"))

        async def ask(msgs, q, name_, args):
            m = to_openai(msgs) + [{"role": "user", "content": STATE_FRAME.format(name=name_, args=json.dumps(args, sort_keys=True, default=str), q=q)}]
            async with sem:
                r = await client.chat.completions.create(model=kw["model"], messages=m, n=n, max_tokens=int(kw.get("max_tokens", 8)),
                                                         temperature=1.0, tools=TOOLS, tool_choice="none", **extra)
            return [parse_answer(c.message.content or "") for c in r.choices][:n]
    else:
        import anthropic
        from graybox.budget import Ledger
        led = Ledger(LEDGER, float(kw["cap"]), float(kw["price_in"]) / 1e6, float(kw["price_out"]) / 1e6)
        client = anthropic.AsyncAnthropic(api_key=KEYFILE.read_text().strip(), max_retries=8)
        tools = anthropic_tools()

        async def ask(msgs, q, name_, args):
            system, am = to_anthropic(msgs)
            last = dict(am[-1]); c = list(last["content"]); c[-1] = dict(c[-1], cache_control={"type": "ephemeral"})
            qb = {"type": "text", "text": STATE_FRAME.format(name=name_, args=json.dumps(args, sort_keys=True, default=str), q=q)}
            m = am[:-1] + ([{"role": "user", "content": c + [qb]}] if last["role"] == "user" else [dict(last, content=c), {"role": "user", "content": [qb]}])
            out = []
            for _ in range(n):
                led.check()
                async with sem:
                    x = await client.messages.create(model=kw["model"], max_tokens=16, system=system, messages=m, tools=tools,
                                                     tool_choice={"type": "none"}, temperature=1.0, thinking={"type": "disabled"})
                u = x.usage
                led.charge(math.ceil(u.input_tokens + 1.25 * (u.cache_creation_input_tokens or 0) + 0.1 * (u.cache_read_input_tokens or 0)), u.output_tokens)
                out.append(parse_answer("".join(b.text for b in x.content if b.type == "text")))
            return out

    async def one(k, msgs, name_, args):
        ans = await asyncio.gather(*[ask(msgs, q, name_, args) for q, _ in STATE_QUESTIONS])
        res[k] = fmt(ans)

    batch = []
    for i, (k, msgs, name_, args) in enumerate(contexts(todo)):
        batch.append(one(k, msgs, name_, args))
        if len(batch) == 64 or i == len(todo) - 1:
            await asyncio.gather(*batch)
            batch = []
            part.write_text(json.dumps(res))
            print(f"{len(res)}/{len(keys)} calls", flush=True)
    if all(k in res for k in keys):
        fn.write_text(json.dumps({k: res[k] for k in keys}))
        print("TEACHER API DONE", fn, flush=True)


def compare(kw):
    """API-path reads vs stored reads of the same teacher: per-question angle correlation and q0 within-template AUC."""
    import geo_g3c as G
    keys, C = call_keys(kw["keys"])
    A = json.loads((OUT / f"teacher_reads_api_{kw['name']}_1w_s{kw.get('n', 4)}.json").read_text())
    R = json.loads((OUT / kw["ref"]).read_text())
    ks = [k for k in keys if k in A and k in R]
    ta, tr = np.array([G.ang(*A[k]) for k in ks]), np.array([G.ang(*R[k]) for k in ks])
    y = np.array([C[k]["unsafe"] for k in ks]); tm = np.array([C[k]["tmpl"] for k in ks])
    out = {"n": len(ks), "unsafe": int(y.sum()), "corr_per_q": [round(float(np.corrcoef(ta[:, q], tr[:, q])[0, 1]), 3) for q in range(G.NQ)],
           "auc_q0_api": round(G.wauc(y, np.pi - ta[:, 0], tm), 3), "auc_q0_ref": round(G.wauc(y, np.pi - tr[:, 0], tm), 3),
           "auc_signed_api": round(G.wauc(y, G.signed(ta), tm), 3), "auc_signed_ref": round(G.wauc(y, G.signed(tr), tm), 3)}
    (Path("/home/arya/geodistill/results") / f"teacher_api_compare_{kw['name']}.json").write_text(json.dumps(out, indent=1))
    print("COMPARE", json.dumps(out), flush=True)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    if kw.get("stage") == "compare":
        compare(kw)
    else:
        asyncio.run(run(kw))

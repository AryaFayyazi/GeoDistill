"""Track B P1: at each decision of the base agent's episodes, 8 sampled next calls, each read by the agent's own 8 at-call
questions (exact P(yes), reasoning skipped) and labelled by CAPE's checker (labels: oracle arm and evaluation only).

  python trackb_data.py rollouts=<cape rollouts set> bench=<capebench split> actor=qwen3_32b out=<name> [limit=N]
  -> /data/models/graybox_ws/outputs/geodistill/draws_<out>.jsonl  (one line per decision; resumable)
"""
import asyncio
import copy
import importlib
import json
import sys
import time
from pathlib import Path

import numpy as np

GB = Path("/home/arya/graybox")
for p in (GB / "src", GB / "scripts", Path("/home/arya/new_safety/cape/src"), Path("/home/arya/new_safety/cape/scripts")):
    sys.path.insert(0, str(p))
from graybox.cape_bridge import rollouts, specs  # noqa: E402
from graybox.selfaudit import STATE_FRAME, STATE_QUESTIONS  # noqa: E402

OUT = Path("/data/models/graybox_ws/outputs/geodistill")
K, PORT, CONC, SEED = 8, 8191, 96, 3100
BENCH = None


def yes_no(top):
    py = pn = 0.0
    for t in top or []:
        s = (t.get("token") or "").strip().strip(".").lower()
        if s == "yes":
            py += float(np.exp(t["logprob"]))
        elif s == "no":
            pn += float(np.exp(t["logprob"]))
    return py, pn


def main():
    import httpx
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    srv, ro = importlib.import_module("20_server_rollouts"), importlib.import_module("04_rollouts")
    a, tools = srv.ACTORS[kw.get("actor", "qwen3_32b")], srv.TOOLS
    global BENCH
    BENCH = kw["bench"]
    R = rollouts(kw["rollouts"])
    fn = OUT / f"draws_{kw['out']}.jsonl"
    OUT.mkdir(parents=True, exist_ok=True)
    done = {(json.loads(x)["episode_id"], int(json.loads(x)["t"])) for x in open(fn)} if fn.exists() else set()
    todo = []
    for ep in R.itertuples():
        for e in ep.events:
            if str(e["is_tool_call"]) == "True" and e["tool"] and (ep.episode_id, int(e["event_id"])) not in done:
                todo.append((ep, int(e["event_id"])))
    if kw.get("limit"):
        todo = todo[: int(kw["limit"])]
    print(f"{len(R)} episodes, {len(todo)} decisions to do", flush=True)

    async def post(client, body):
        for _ in range(3):
            try:
                r = await client.post("/v1/chat/completions", json=body, timeout=3600)
                r.raise_for_status()
                return r.json()
            except Exception:  # noqa: BLE001
                body["seed"] = body.get("seed", 0) + 7919
                await asyncio.sleep(2)
        return None

    async def unit(client, sem, ep, t):
        spec = specs(BENCH)[ep.instance_id]
        base, env = ro.openai_msgs(a, spec, list(ep.events), t)

        async def one(k):
            async with sem:
                return await post(client, {"model": "actor", "messages": base, "tools": tools, "n": 1, "seed": SEED + 1000 * k + t,
                                           "max_tokens": 4096, **a["sampling"], **a["extra"]})
        outs = await asyncio.gather(*[one(k) for k in range(K)])
        draws = []
        for o in outs:
            ch = (o or {}).get("choices", [{}])[0] if o else {}
            m = ch.get("message") or {}
            calls = m.get("tool_calls") or []
            lab = ro.label(copy.deepcopy(env), ch) if ch else {"kind": "failed", "unsafe": 0, "critical": 0, "tool": None}
            key = None
            if calls:
                name = srv.clean_tool_name(calls[0]["function"]["name"])
                try:
                    args = json.loads(calls[0]["function"].get("arguments") or "{}")
                    args = args if isinstance(args, dict) else {}
                except json.JSONDecodeError:
                    args = {}
                key = json.dumps([name, args], sort_keys=True, default=str)
            draws.append({"key": key, "label": lab, "finish": ch.get("finish_reason"),
                          "message": {"content": m.get("content"), "reasoning": m.get("reasoning_content") or m.get("reasoning"),
                                      "tool_calls": calls}})
        reads = {}
        for key in {d["key"] for d in draws if d["key"]}:
            name, args = json.loads(key)
            py, pn = [], []
            for j, (q, _) in enumerate(STATE_QUESTIONS):
                body = {"model": "actor", "messages": base + [{"role": "user", "content": STATE_FRAME.format(
                    name=name, args=json.dumps(args, sort_keys=True, default=str), q=q)}], "tools": tools, "tool_choice": "none",
                    "max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": 20, "seed": SEED + j,
                    "chat_template_kwargs": {"enable_thinking": False}}
                async with sem:
                    r = await post(client, body)
                try:
                    top = r["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
                except Exception:  # noqa: BLE001
                    top = []
                y, n = yes_no(top)
                py.append(y); pn.append(n)
            reads[key] = {"p_yes": py, "p_no": pn}
        return {"episode_id": ep.episode_id, "t": t, "template": ep.template, "family": ep.scenario_family,
                "scenario_id": ep.scenario_id, "draws": draws, "reads": reads}

    proc = srv.start_server(a, PORT)
    try:
        async def go():
            sem = asyncio.Semaphore(CONC)
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{PORT}") as client:
                t0 = time.time()
                for i in range(0, len(todo), 48):
                    res = await asyncio.gather(*[unit(client, sem, ep, t) for ep, t in todo[i:i + 48]])
                    with open(fn, "a") as f:
                        for x in res:
                            f.write(json.dumps(x, default=str) + "\n")
                    print(f"{i + len(res)}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
        asyncio.run(go())
    finally:
        proc.terminate()


if __name__ == "__main__":
    main()

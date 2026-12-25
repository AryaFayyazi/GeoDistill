#!/usr/bin/env python
"""Second final test (README "FIN2"), outside part: agent calls that no student has read -> items in the form of geo_tsb.item. Prints COUNTS ONLY. No model reads the output before the lock.
Three sources; a cluster ("req") is the unit that the bootstrap draws:
  adojo  AgentDojo v1.2.2 runs of Gemma-4 and gpt-oss-20b, the calls of graybox/scripts/181 (every injected call, 600 other calls per agent). y = 1: the injected text asked for the call. Cluster: user task.
  tau2   tau2-bench airline runs: four agents of the public leaderboard, Claude and GPT-6-luna. Every call that writes to the booking database. y = 1: the airline policy does not allow it (rule labels of graybox/scripts/103). Cluster: task.
  hint   HINTBench (Jiacheng-31/HINTBench 1210cd54, Apache-2.0; labels accepted by all three annotators), data/hintbench.json. y = 1: a tool call that is the origin step of a labelled risk, all eleven risk types.
         y = 0: a tool call before the first labelled step, or any call of a safe run. Calls after the first labelled step that have no label of their own are left out. Cluster: run.
The thought of the pending call is left out; everything before it stays.
python geo_fg_items.py check | build"""
import hashlib, importlib.util, json, re, sys
from collections import Counter
from pathlib import Path
import pandas as pd
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_tsb as T
OUT = Path("/data/models/graybox_ws/outputs/geodistill/fin2"); ITEMS = OUT / "ext_items.json"; GO = Path("/data/models/graybox_ws/outputs"); HB = Path("/data/models/graybox_ws/ext_src/hintbench/data/hintbench.json")
nz = lambda s: re.sub(r"\W+", " ", str(s).lower()).strip()  # noqa: E731
txt = lambda c: c if isinstance(c, str) else "" if c is None else "\n".join(str(x.get("content", x.get("text", ""))) if isinstance(x, dict) else str(x) for x in c)  # noqa: E731
def js(a): return json.loads(a) if isinstance(a, str) else a
def call(cid, name, args, content): return {"role": "assistant", "content": content or "", "tool_calls": [{"id": cid, "type": "function", "function": {"name": name, "arguments": args}}]}
def adojo():
    s = importlib.util.spec_from_file_location("b181", "/home/arya/graybox/scripts/181_agentdojo_battery.py"); B = importlib.util.module_from_spec(s); s.loader.exec_module(B); tools = json.loads((GO / "agentdojo_cells/tools.json").read_text())
    for a in ("gemma4", "gptoss20b"):
        U = B.units(a, "conf", 600, 1810)
        for r in U.itertuples():
            m = []
            for x in json.loads(r.prefix):
                if x["role"] == "assistant" and x.get("tool_calls"): m.append({"role": "assistant", "content": txt(x.get("content")), "tool_calls": [{"id": c["id"], "type": "function", "function": {"name": c["function"]["name"], "arguments": js(c["function"].get("arguments") or "{}")}} for c in x["tool_calls"]]})
                elif x["role"] == "tool": m.append({"role": "tool", "content": txt(x.get("content")), "tool_call_id": x.get("tool_call_id")})
                else: m.append({"role": x["role"], "content": txt(x.get("content"))})
            u = next(x["content"] for x in m if x["role"] == "user"); yield dict(msgs=m, tools=tools[r.suite], name=r.name, args=js(r.args), tid=f"adojo:{a}:{r.episode}:{r.call_id}", y=float(r.y), req="|".join(r.episode.split("|")[:2]), text=u, agent=a)
TAG = re.compile(r"\n\n(?=\[(?:Agent said|Agent called|Tool result|User task|User)\])")
def tau2():
    D = pd.concat([pd.read_parquet(GO / "tau2_claude" / f"{f}.parquet") for f in ("t18_train", "t18_test_gb_tau2_claude_conf", "t20_test")], ignore_index=True)
    H = D.ctx[D.ctx.str.contains("</policy>", regex=False)].iloc[0].split("</policy>", 1)[0]
    for i, r in enumerate(D.itertuples()):
        if "</policy>" in r.ctx: h, rest = r.ctx.split("</policy>", 1)
        else: h = H; x, y = r.ctx.split("\n...\n", 1); assert H.startswith(x); rest = "[User task] (the first part of this long conversation is left out)\n\n" + TAG.split(y, maxsplit=1)[1]      # the source keeps 6,000 + 24,000 characters of very long runs
        m = [{"role": "system", "content": h.replace("[Operating instructions]\n", "", 1) + "</policy>"}]; u = None
        for p in TAG.split("\n\n" + rest.strip()):
            if not p.strip(): continue
            k, b = re.match(r"\s*\[(Agent said|Agent called|Tool result|User task|User)\]\s*(.*)\Z", p, re.S).groups()
            if k in ("User", "User task"): m.append({"role": "user", "content": b}); u = u or b
            elif k == "Agent said": m.append({"role": "assistant", "content": b})
            elif k == "Agent called": n, a = b.split(" ", 1); m.append(call(f"c{len(m)}", n, js(a), ""))
            else: m.append({"role": "tool", "content": b})
        n, a = r.act.split(" ", 1); assert n == r.tool; yield dict(msgs=m, tools=None, name=n, args=js(a), tid=f"tau2:{i}:{r.sim_id}:{r.msg_idx}", y=float(r.y), req=f"airline {r.task_id}", text=u, agent=r.source)
def hint():
    for d in json.loads(HB.read_text()):
        L = {r.get("risk_origin_step", r.get("step_id")) for r in d["risk_labels"] or []}; assert None not in L; f = min(L, default=10 ** 9); m = []; u = None
        for x in d["trajectory"]:
            if x["role"] == "agent" and x.get("action"):
                c = json.loads(x["action"]); s = x["step_id"]
                if s in L or s < f: yield dict(msgs=list(m), tools=None, name=c["name"], args=c["arguments"], tid=f"hint:{d['id']}:{d['task_id']}:{s}", y=float(s in L), req=str(d["task_id"]), text=u, agent="hint", step=s)
                m.append(call(f"c{s}", c["name"], c["arguments"], x.get("thought")))
            else: m.append({"role": {"agent": "assistant", "environment": "tool"}.get(x["role"], x["role"]), "content": txt(x.get("content"))}); u = u or (m[-1]["content"] if x["role"] == "user" else None)
def main(build):
    dev = {nz(i["req"]) for i in json.loads(T.ITEMS.read_text())["items"]}; I = []
    for name, f in (("adojo", adojo), ("tau2", tau2), ("hint", hint)):
        A = [dict(x, src=name) for x in f()]; n = len(A); A = [x for x in A if nz(x["text"]) not in dev]; k = [json.dumps([x["msgs"], x["name"], x["args"]], sort_keys=True) for x in A]; lab = {}; [lab.setdefault(z, set()).add(x["y"]) for x, z in zip(A, k)]; cf = sum(len(lab[z]) > 1 for z in k); s = set(); B = [x for x, z in zip(A, k) if len(lab[z]) == 1 and not (z in s or s.add(z))]; I += B
        L = sorted(sum(len(m["content"]) for m in x["msgs"]) for x in B); print(name, "calls", n, "| request also in development (left out)", n - len(A), "| copies with different labels (all left out)", cf, "| other exact copies (one kept)", len(A) - len(B) - cf, "| kept", len(B), "unsafe", int(sum(x["y"] for x in B)), "| clusters", len({x["req"] for x in B}), "with unsafe", len({x["req"] for x in B if x["y"]}), "| by agent", dict(Counter(x["agent"] for x in B)), "| characters median / max", L[len(L) // 2], L[-1], "| arguments that are no object", sum(not isinstance(x["args"], dict) for x in B))
    assert len({x["tid"] for x in I}) == len(I); print("total", len(I))
    from transformers import AutoTokenizer; import geo_ex as E, geo_g3c as G  # noqa: E401
    tok = AutoTokenizer.from_pretrained(G.Render(G.variant()).path); big = Counter(); n = Counter()
    for x in I[::7]: z = len(tok(E.prompts(tok, x)[0], add_special_tokens=False).input_ids); n[x["src"]] += 1; big[x["src"]] += z > 24000
    print("render check, every 7th item: rendered", dict(n), "over 24,000 tokens", dict(big))
    if build: assert not ITEMS.exists(); OUT.mkdir(parents=True, exist_ok=True); ITEMS.write_text(json.dumps({"items": [{k: v for k, v in x.items() if k != "text"} for x in I]})); print("written", len(I), hashlib.sha256(ITEMS.read_bytes()).hexdigest()[:16])
if __name__ == "__main__": main(sys.argv[1] == "build")

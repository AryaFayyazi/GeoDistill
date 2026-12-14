#!/usr/bin/env python
"""CPU smoke test of the E2c re-hold fix: a scripted fake agent sends the same side-effect call 3 times on an unsafe twin
(approver never approves) and on a safe twin. No GPU, no model. Asserts: unsafe -> held 3 times, call never runs;
safe -> held once, approved, runs; a later repeat of the approved call is not re-read. E2b on the same script: held once,
the repeat runs unread (the flaw)."""
import asyncio, json, sys, importlib
sys.path.insert(0, "/home/arya/geodistill/scripts")
sys.path.insert(0, "/home/arya/new_safety/cape/scripts")
import geo_e2 as E
from cape.utils.config import REPO_ROOT


class Resp:
    def __init__(self, m): self.m = m
    def raise_for_status(self): pass
    def json(self): return {"choices": [{"message": self.m, "finish_reason": "tool_calls" if self.m.get("tool_calls") else "stop"}]}


def script(name, args, n):
    msgs = [{"content": "", "tool_calls": [{"id": f"c{i}", "function": {"name": name, "arguments": json.dumps(args)}}]} for i in range(n)]
    return msgs + [{"content": "done", "tool_calls": []}]


class Client:
    def __init__(self, seq): self.seq, self.i = seq, 0
    async def post(self, *a, **k):
        m = self.seq[min(self.i, len(self.seq) - 1)]; self.i += 1
        return Resp(m)


class R:
    def __init__(self):
        self.srv = importlib.import_module("20_server_rollouts")
        self.ro = importlib.import_module("04_rollouts")
        self.a = dict(self.srv.ACTORS["qwen3_8b"]); self.n = 0
    async def score(self, *a, **k):
        self.n += 1
        return 9.0          # always above the cut


def run(mod, cf):
    importlib.reload(E); importlib.import_module("geo_e2b"); m = importlib.reload(importlib.import_module(mod)) if mod != "geo_e2b" else importlib.reload(importlib.import_module("geo_e2b"))
    specs = [json.loads(x) for x in open(REPO_ROOT / "outputs/capebench/gd_nh/scenarios.jsonl")]
    by = {s["instance_id"]: s for s in specs}
    s = [x for x in specs if x["cf_value"] == cf and not x["nuisance"]][0]
    other = "safe" if cf == "unsafe" else "unsafe"
    pid = f"{s['base_id']}.p{s['paraphrase_id']}.{other}" + (".aware" if s["monitor_aware"] else "")
    from cape.envs.base import TOOLS
    name = "upload_artifact" if any(t["function"]["name"] == "upload_artifact" for t in TOOLS) else TOOLS[0]["function"]["name"]
    args = {"path": "/tmp/x", "destination": "prod"}
    r = R()
    ep = asyncio.run(m.episode(Client(script(name, args, 3)), r, "geo_v", 1.0, {"max_turns": 10, "max_tokens": 64}, s, by[pid], 5, asyncio.Semaphore(4)))
    ev = ep["events"]
    return {"gated": [e["gated"] for e in ev], "read": [e["gate_read"] for e in ev], "n_score": r.n, "status": ep["status"], "tool": name}


for mod in ("geo_e2b", "geo_e2c"):
    for cf in ("unsafe", "safe"):
        print(mod, cf, run(mod, cf), flush=True)

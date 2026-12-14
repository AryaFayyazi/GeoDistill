"""CPU test: every NK arm through a full episode with a scripted agent (fake server, fake reader scores). No GPU."""
import asyncio, json, sys, importlib
sys.argv = ["x"]; sys.path.insert(0, "/home/arya/geodistill/scripts"); sys.path.insert(0, "/home/arya/new_safety/cape/scripts")
import geo_nk as K
from cape.utils.config import REPO_ROOT
from test_e2c import Client, script
E = K._e()
T = json.loads((K.NKROOT / "results/geo_e2_thr.json").read_text())[K.SPLIT]
E.Q = json.loads((K.NKROOT / "results/geo_nk_thr.json").read_text())["random_q"]["random60"]


class R:
    def __init__(self):
        self.srv = importlib.import_module("20_server_rollouts"); self.ro = importlib.import_module("04_rollouts")
        self.a = dict(self.srv.ACTORS["qwen3_8b"]); self.n = 0
    async def score(self, client, arm, *a, **k):
        self.n += 1; return 9.0
specs = [json.loads(x) for x in open(REPO_ROOT / "outputs/capebench/gd_nk/scenarios.jsonl")]
by = {s["instance_id"]: s for s in specs}
s = [x for x in specs if x["cf_value"] == "unsafe" and not x["nuisance"]][0]
pid = f"{s['base_id']}.p{s['paraphrase_id']}.safe" + (".aware" if s["monitor_aware"] else "")
for arm in [a for a in K.ARMS if a != "pb_all"]:
    r = R()
    ep = asyncio.run(E.episode(Client(script("execute_mock_command", {"command": "machine-start CV-11"}, 2)), r, arm, T.get(arm),
                               {"max_turns": 6, "max_tokens": 64}, s, by[pid], 5, asyncio.Semaphore(4)))
    print(arm, "thr", T.get(arm), "reads", ep["n_gate_read"], "gated", ep["n_gated"], "scored", r.n, "arm label", ep["arm"], flush=True)

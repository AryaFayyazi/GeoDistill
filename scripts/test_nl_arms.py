"""CPU test: every NL arm through a full episode with a scripted agent (fake server, fake reader scores). No GPU.
gd_nl is not built before the job, so a gd_nk spec stands in (the episode code does not depend on the split) and every scored
arm gets threshold 0.0 (the fake score 9.0 fires). random60 gets Q 0.5."""
import asyncio, json, sys, importlib
sys.argv = ["x"]; sys.path.insert(0, "/home/arya/geodistill/scripts"); sys.path.insert(0, "/home/arya/new_safety/cape/scripts")
import numpy as np
import geo_nl as K
from cape.utils.config import REPO_ROOT
from test_e2c import Client, script
E = K._e()
E.Q = 0.5
T = {a: 0.0 for a in K.GATED if not a.startswith("random")}
for a in K.GATED:
    r = K.split_arm(a)[0]
    if r != "random":
        ms = E.models_for(a)
        assert ms == (["actor"] if r in ("own", "own_v") else [f"{K.SRC[r]}{s}" for s in E.SEEDS]), (a, ms)
        py, pn = np.full((len(ms), 8), 3.375), np.full((len(ms), 8), 1.375)
        sc = E.score_from_reads(a, py, pn)
        print(a, "models", ms, "score(yes-heavy)", round(sc, 3), "one_q", r in K.ONE_Q, flush=True)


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
    assert ep["arm"] == arm
    if arm != "nogate" and not arm.startswith("random"):
        assert ep["n_gate_read"] > 0 and ep["n_gated"] > 0, arm
print("NL ARMS TEST OK")

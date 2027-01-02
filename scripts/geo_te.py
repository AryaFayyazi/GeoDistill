#!/usr/bin/env python
"""TE (README "TE plan"): how good are the teachers themselves, and two published guard models, on the calls of the fact test (FH)? Descriptive, no rule. Rows, templates, draws and intervals of scripts/geo_fh.py (imported, unchanged).
Teacher: mean risk angle of its own one-word answers to the four trained questions, exact probabilities, prompts of geo_sa_teach.py. Guards: TS-Guard 7B and AgentDoG 4B, official templates and scores of geo_sa_guard.py / geo_xg.py.
python geo_te.py check | read m=gm|qw|tsg|dog [test=1] | dry | score"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_fh as F  # noqa: E402
O = Path("/data/models/graybox_ws/outputs/geodistill/te"); RES = F.R0 / "geo_te.json"; load0, ros0 = F.load, F.ros; EXTRA = ("teacher", "tsg", "dog"); NAMES = ("its teacher", "TS-Guard 7B", "AgentDoG 4B", "untrained"); rf = lambda m: O / f"{m}.json"  # noqa: E731


def prompts(T, rows):
    """the prompts of geo_sa_teach.prompts, for calls of any rollout set"""
    import geo_sa_teach as A
    from graybox.cape_bridge import rollouts, specs
    P, C = [], {}
    for rs, b, ep, t, name, a in rows:
        if (rs, b) not in C: C[rs, b] = (rollouts(rs), specs(b))
        T.EP, T.SP = C[rs, b]; P += A.prompts(T, {"ep": ep, "t": t, "name": name, "args": a})
    return P


def teacher(tt, rows):
    import geo_sa_teach as A, atcall_read as AR
    from vllm import SamplingParams as SP
    A.S5.patch(); T = A.B.Teacher(tt); D = A.Q.D0("gm")["calls"]; old = A.S5.answers(A.B.TEACH[tt]); ks = [k for k in sorted(D) if not k.startswith("tsb:")][::130]; j = [A.S5.S.CAND.index(q) for q in A.ASK]; n = len(A.ASK)
    d = np.abs(np.array([v[0] for v in A.probs(T, D, ks).values()]) - np.array([[old[k][0][i] for i in j] for k in ks])); print("TE SMOKE", tt, "gap of p(yes) to the published answers on", len(ks), "training calls: mean", round(float(d.mean()), 4), flush=True); assert d.mean() < .02, "prompts differ from the published ones"
    o = T.llm.generate(prompts(T, rows), SP(max_tokens=1, temperature=0, logprobs=20), use_tqdm=False); yn = [AR.yes_no(x.outputs[0].logprobs[0]) for x in o]; return [[[float(yn[i * n + q][s]) for q in range(n)] for s in (0, 1)] for i in range(len(rows))]


def guard(g, rows):
    import geo_sa_guard as GU
    P, n = GU.prompts(g, GU.own(rows)); llm, sp = GU.engine(g); k = [i for i, m in enumerate(n) if m <= GU.XG.MAXTOK]; s = [None] * len(P)
    for i, x in zip(k, llm.generate([P[i] for i in k], sp, use_tqdm=False)): s[i] = GU.grade(g, x)
    print("TE GUARD", g, "too long", len(P) - len(k), "no score", sum(x is None for x in s), flush=True); return s


def load(tt, arm, s, M, rng):
    if arm not in EXTRA: return load0(tt, arm, s, M, rng)
    n = sum(len(m) for m in M.values())
    if rng: v = rng.uniform(0, 1, n)
    elif arm == "teacher":
        r = np.array(json.loads(rf(tt).read_text()))[:, :, :4]; a = 2 * np.arcsin(np.sqrt(r[:, 0] / np.maximum(r.sum(1), 1e-9))); v = np.where(np.array([F.SG[F.CAND.index(q)] for q in F.SET]) > 0, a, np.pi - a).mean(1)
    else: v = np.array([np.nan if x is None else x for x in json.loads(rf(arm).read_text())], float)
    assert len(v) == n; return np.repeat(v[:, None], len(F.CAND), 1)


def go(fake=False):
    F.load, F.ros, F.ARMS, F.RIV = load, lambda a: {"own slots": F.SET} if a in EXTRA else ros0(a), {t: ("ga", *EXTRA) for t in ("gm", "qw")}, NAMES; ro = json.loads(F.CFG.read_text())["readout"]; R = F.run(fake, {k: v for k, v in ro.items() if k.endswith("_own")}, fake=fake); R.pop("PASS"); R.pop("read-out"); return R


if __name__ == "__main__":
    s_, kw = sys.argv[1], dict(z.split("=", 1) for z in sys.argv[2:]); O.mkdir(parents=True, exist_ok=True)
    if s_ == "check":
        import geo_sa_guard as GU
        rows = F.new()[0][::400]
        for g in ("tsg", "dog"): P, n = GU.prompts(g, GU.own(rows)); print("TE CHECK", g, len(P), "longest", max(n), "limit", GU.XG.MAXTOK, flush=True)
        print(P[0][-700:])
    elif s_ == "read":
        m = kw["m"]; rows = F.new()[0]; assert m in ("gm", "qw", "tsg", "dog")
        if rf(m).exists(): raise SystemExit(print("TE exists", m))
        v = (teacher if m in ("gm", "qw") else guard)(m, rows[::400] if kw.get("test") else rows); print("TE READ", m, len(v), v[:2], flush=True)
        if not kw.get("test"): rf(m).write_text(json.dumps(v))
    elif s_ == "dry": R = go(True); assert all(abs(v - .5) < .03 for v in R["AUC"].values()); print("TE DRY ok", flush=True)
    elif s_ == "score": assert not RES.exists(), "it runs once"; R = go(); RES.write_text(json.dumps(R, indent=1)); print("TE DONE", R["calls"], R["families"], flush=True)
    else: raise SystemExit("unknown stage")

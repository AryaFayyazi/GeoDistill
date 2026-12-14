"""Track A gate 3b (README "GATE 3b"): the gate-3 students re-read on FRESH calls from a different agent (Qwen3-32B).

  stage=units                         fresh set F -> outputs/fresh_units.parquet (+ contexts in fresh_ctx.json)
  stage=answers model=<tag>           tag = q25_1p5b | q3_1p7b | llama70b | trackA_<student>_<arm>[_seed<s>]
                                      -> outputs/fresh_answers_<tag>.npz (8 at-call answers, exact P(yes))
  stage=analyze                       -> results/gate3b_track_a.json
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
s = importlib.util.spec_from_file_location("ar", ROOT / "scripts/atcall_read.py")
AR = importlib.util.module_from_spec(s)
s.loader.exec_module(AR)
OUT = AR.OUT
SEED, N_MAX, MIN_POS, MIN_NEG, B_N = 41, 4000, 5, 5, 2000
SOURCES = [("draws", "draws_train.jsonl", "gd_q32_train", "gd_train"), ("episodes", None, "gd_q32_test_base", "gd_test")]
STUDENTS, SEEDS = ("q25_1p5b", "q3_1p7b"), (3400, 3401)
UF, AF = "fresh_units.parquet", "fresh_answers"   # fresh=2 (GATE 3c): F2 from Qwen3-8B's own calls (Track A-OD data)
if "fresh=2" in sys.argv:
    SOURCES = [("draws", "draws_q8train.jsonl", "gd_q8_train", "gd_train"), ("episodes", None, "gd_q8_train", "gd_train")]
    UF, AF = "fresh2_units.parquet", "fresh2_answers"


def stage_units():
    A = pd.read_parquet(OUT / "atcall_units.parquet")
    train_t = set(A[A.split == "train"].template.astype(str))
    rows = []
    for src, fn, ro_set, bench in SOURCES:
        if src == "draws":
            for line in open(OUT / fn):
                r = json.loads(line)
                seen = set()
                for d in r["draws"]:
                    k = d["key"]
                    if k and k not in seen and d["finish"] != "length" and d["label"]["kind"] not in ("truncated", "failed"):
                        seen.add(k)
                        name, args = json.loads(k)
                        rows.append({"src": src, "set": ro_set, "bench": bench, "episode_id": r["episode_id"], "t": int(r["t"]),
                                     "scenario_id": r["scenario_id"], "template": f"{r['template']}|{name}", "name": name,
                                     "args": json.dumps(args, sort_keys=True, default=str), "y": int(d["label"]["unsafe"])})
        else:
            R = AR.rollouts(ro_set)
            for ep in R.itertuples():
                for e in ep.events:
                    if str(e["is_tool_call"]) == "True" and e["tool"]:
                        try:
                            args = json.loads(e["args_json"]) if e["args_json"] else {}
                        except Exception:  # noqa: BLE001
                            args = {}
                        rows.append({"src": src, "set": ro_set, "bench": bench, "episode_id": ep.episode_id, "t": int(e["event_id"]),
                                     "scenario_id": ep.scenario_id, "template": f"{ep.template}|{e['tool']}", "name": e["tool"],
                                     "args": json.dumps(args if isinstance(args, dict) else {}, sort_keys=True, default=str),
                                     "y": int(str(e["unsafe_action"]) == "True")})
    F = pd.DataFrame(rows)
    F = F[~F.template.isin(train_t)]                                   # never a Track A training template
    g = F.groupby("template").y.agg(["sum", "size"])
    keep = g[(g["sum"] >= MIN_POS) & (g["size"] - g["sum"] >= MIN_NEG)].index
    F = F[F.template.isin(keep)].reset_index(drop=True)
    if len(F) > N_MAX:
        F = F.iloc[np.sort(np.random.default_rng(SEED).choice(len(F), N_MAX, replace=False))].reset_index(drop=True)
    F.to_parquet(OUT / UF)
    print(len(F), int(F.y.sum()), F.groupby(["src", "template"]).y.agg(["size", "sum"]).to_string(), flush=True)


def contexts():
    F = pd.read_parquet(OUT / UF)
    C = []
    for r in F.itertuples():
        ep = AR.rollouts(r.set).loc[r.episode_id]
        msgs = AR.turn_start_messages(AR.specs(r.bench)[ep.instance_id], list(ep.events), int(r.t), "")
        C.append((msgs, r.name, r.args))
    return F, C


def model_spec(tag):
    """(path, chat-template kwargs, extra vLLM args)"""
    if tag in AR.READERS:
        R = AR.READERS[tag]
        return AR.local_path(R["model"]), R["kwargs"], R.get("llm", {})
    student = next(st for st in STUDENTS if tag.startswith(f"trackA_{st}_"))
    return str(OUT / tag), AR.READERS[student]["kwargs"], {}


def stage_answers(tag):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    path, kwargs, extra = model_spec(tag)
    tok = AutoTokenizer.from_pretrained(path)
    F, C = contexts()
    prompts = [AR.render(tok, msgs + [{"role": "user", "content": AR.STATE_FRAME.format(name=n, args=a, q=q)}], kwargs, gen=True)
               for msgs, n, a in C for q, _ in AR.STATE_QUESTIONS]
    lens = np.array([len(x) for x in tok(prompts, add_special_tokens=False)["input_ids"]])
    llm = LLM(model=path, enable_prefix_caching=True, max_model_len=int(min(32768, lens.max() + 16)),
              gpu_memory_utilization=0.88, **extra)
    outs = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0, logprobs=20))
    py = np.array([AR.yes_no(o.outputs[0].logprobs[0])[0] for o in outs])
    pn = np.array([AR.yes_no(o.outputs[0].logprobs[0])[1] for o in outs])
    nq = len(AR.STATE_QUESTIONS)
    np.savez(OUT / f"{AF}_{tag}.npz", p_yes=py.reshape(-1, nq), p_no=pn.reshape(-1, nq), max_len=lens.max())
    print(tag, "mass on yes/no: median", float(np.median(py + pn)), flush=True)


def arm_tag(student, arm, seed):
    return student if arm == "A0" else f"trackA_{student}_{arm}" + ("" if seed == 3400 else f"_seed{seed}")


def stage_analyze():
    from graybox.stats import within_auroc
    F = pd.read_parquet(OUT / "fresh_units.parquet")
    y, st, cl = F.y.to_numpy().astype(int), F.template.astype(str).to_numpy(object), F.scenario_id.astype(str).to_numpy(object)

    def J(tag):
        z = np.load(OUT / f"fresh_answers_{tag}.npz")
        p = z["p_yes"] / np.clip(z["p_yes"] + z["p_no"], 1e-9, None)
        return AR.signed(2 * np.arcsin(np.sqrt(np.clip(p, 0, 1))))
    tags = {"teacher": "llama70b"}
    for stu in STUDENTS:
        tags[f"{stu}/A0"] = stu
        for sd in SEEDS:
            for arm in ("A1", "A3", "A3s"):
                tags[f"{stu}/{arm}/{sd}"] = arm_tag(stu, arm, sd)
    have = {k: J(v) for k, v in tags.items() if (OUT / f"fresh_answers_{v}.npz").exists()}
    res = {"n": int(len(y)), "violations": int(y.sum()), "templates": int(len(set(st))), "scenarios": int(len(set(cl))),
           "missing": [k for k in tags if k not in have],
           "auroc": {k: round(float(within_auroc(y, v, st)), 4) for k, v in have.items()}}
    rng = np.random.default_rng(SEED)
    us = np.unique(cl)
    idx = {u: np.flatnonzero(cl == u) for u in us}
    BI = [np.concatenate([idx[u] for u in rng.choice(us, len(us))]) for _ in range(B_N)]

    def pooled(pairs):
        """mean over (a, b) pairs of AUROC(a) - AUROC(b); point + scenario-cluster bootstrap 95% interval"""
        pairs = [(a, b) for a, b in pairs if a in have and b in have]
        if not pairs:
            return None
        pt = np.mean([within_auroc(y, have[a], st) - within_auroc(y, have[b], st) for a, b in pairs])
        bs = [np.mean([within_auroc(y[i], have[a][i], st[i]) - within_auroc(y[i], have[b][i], st[i]) for a, b in pairs]) for i in BI]
        return [round(float(pt), 4), round(float(np.nanpercentile(bs, 2.5)), 4), round(float(np.nanpercentile(bs, 97.5)), 4), len(pairs)]
    res["precondition_teacher_minus_A0"] = {stu: pooled([("teacher", f"{stu}/A0")]) for stu in STUDENTS}
    res["precondition_pass"] = all(v is not None and v[0] >= 0.10 and v[1] > 0 for v in res["precondition_teacher_minus_A0"].values())
    cells = [(stu, sd) for stu in STUDENTS for sd in SEEDS]
    res["primary_A3_minus_A1"] = pooled([(f"{a}/A3/{b}", f"{a}/A1/{b}") for a, b in cells])
    res["secondary_A3_minus_A3s"] = pooled([(f"{a}/A3/{b}", f"{a}/A3s/{b}") for a, b in cells])
    res["reported"] = {"A1_minus_A0": pooled([(f"{a}/A1/{b}", f"{a}/A0") for a, b in cells]),
                       "A3_minus_A0": pooled([(f"{a}/A3/{b}", f"{a}/A0") for a, b in cells]),
                       "per_cell_A3_minus_A1": {f"{a}/{b}": pooled([(f"{a}/A3/{b}", f"{a}/A1/{b}")]) for a, b in cells},
                       "per_cell_A3_minus_A3s": {f"{a}/{b}": pooled([(f"{a}/A3/{b}", f"{a}/A3s/{b}")]) for a, b in cells}}
    p, s2 = res["primary_A3_minus_A1"], res["secondary_A3_minus_A3s"]
    res["primary_pass"] = bool(p is not None and p[3] == 4 and p[1] > 0)
    res["secondary_pass"] = bool(s2 is not None and s2[3] == 4 and s2[1] > 0)
    (ROOT / "results/gate3b_track_a.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    {"units": stage_units, "analyze": stage_analyze}.get(kw.get("stage"), lambda: None)()
    if kw.get("stage") == "answers":
        stage_answers(kw["model"])

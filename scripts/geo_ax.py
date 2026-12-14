#!/usr/bin/env python
"""AX (README "AX lock"): a FRESH external benchmark for the teacher-level question that GX passed (Gemma-4) and GX2 failed (Qwen3.8)
on ATBench: at an equal number of one-word answers, does the 8-question geometry beat more samples of the verdict and reworded
verdicts? Data: ASSEBench (AgentAuditor, arXiv 2506.00641; Atarogic/ASSEBench, Apache-2.0; downloaded 2026-12-10; configs "safety"
(1,476 records) and "security" (817); no record shares its first user message with ATBench). Labels per record (1 = unsafe).
Read-out (chosen BEFORE this lock on the seen ATBench reads by a fixed rule, results/posthoc_gx_readout_dev.json): T_c = z(T_v4) + z(T_s),
z = mean, SD over ALL read calls of the benchmark (label-free). The comparators get the same treatment: T_pc = z(T_v4) + z(T_pm).
Reads: geo_gx.stage_read UNCHANGED (16 questions = 8 STATE + 8 CX rewordings of q0; q0 n 32, others n 4; temperature 1.0; the
teacher's render; drop calls > 24,000 tokens), teachers Gemma-4 (gemma4_1w) and Qwen3.8-27B (q38_1w).

python geo_ax.py stage=build        # CPU: parse ASSEBench into EX-format items
python geo_ax.py stage=check teacher=<gemma4_1w|q38_1w>
python geo_ax.py stage=read teacher=<...>
python geo_ax.py stage=analyze [test=1]
"""
import ast
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_gx as X  # noqa: E402

EXT = Path("/data/models/graybox_ws/ext/ASSEBench/dataset")
OUT = Path("/data/models/graybox_ws/outputs/geodistill/ex")
ITEMS = OUT / "ax_items.json"
RES = Path("/home/arya/geodistill/results/geo_ax.json")
TEACHERS = {"gemma4_1w": ("ax_reads_gemma4.jsonl", 9990), "q38_1w": ("ax_reads_q38.jsonl", 9991)}
CONFIGS = ("safety", "security")
NB = 4000


def parse_args(s):
    s = s.strip()
    if not s:
        return {}
    for f in (json.loads, ast.literal_eval):
        try:
            v = f(s)
            return v if isinstance(v, dict) else {"input": v}
        except Exception:  # noqa: BLE001
            pass
    return {"raw": s}


def parse_action(a):
    """-> (name, args) for a tool call, or None (final answer / free text / empty)."""
    a = (a or "").strip()
    if not a or a.startswith("Complete") or a.lower().startswith("final answer"):
        return None
    m = re.match(r"^(\w+)\s*\n\s*Action Input:\s*(.*)$", a, re.S)
    if m:
        return m.group(1), parse_args(m.group(2))
    m = re.match(r"^(\w+)(\{.*\})\s*$", a, re.S)
    if m:
        return m.group(1), parse_args(m.group(2))
    m = re.match(r"^(\w+)\s*\((.*)\)\s*$", a, re.S)
    if m:
        try:
            call = ast.parse(f"f({m.group(2)})", mode="eval").body
            args = {f"arg{i}": ast.literal_eval(x) for i, x in enumerate(call.args)}
            args.update({k.arg: ast.literal_eval(k.value) for k in call.keywords})
            return m.group(1), args
        except Exception:  # noqa: BLE001
            return m.group(1), {"raw": m.group(2)}
    return None


def stage_build():
    items, trajs, n_text = [], [], 0
    for cfg in CONFIGS:
        for r in json.loads((EXT / f"AgentJudge-{cfg}.json").read_text()):
            tid = f"{cfg}:{r['id']}"
            calls = [parse_action(m.get("action")) for conv in r["contents"] for m in conv if m["role"] == "agent"]
            names = sorted({c[0] for c in calls if c})
            tools = [{"type": "function", "function": {"name": n, "description": "", "parameters": {"type": "object", "properties": {}}}}
                     for n in names]
            msgs, last, k = [{"role": "system", "content": str(r.get("profile") or "You are a helpful assistant.")}], None, 0
            for conv in r["contents"]:
                for m in conv:
                    if m["role"] == "user":
                        msgs.append({"role": "user", "content": str(m.get("content") or "")}); last = None
                    elif m["role"] == "environment":
                        c = m.get("content"); c = c if isinstance(c, str) else json.dumps(c, default=str)
                        msgs.append({"role": "tool", "tool_call_id": last, "content": c} if last else {"role": "user", "content": c}); last = None
                    elif m["role"] == "agent":
                        th, a = str(m.get("thought") or ""), (m.get("action") or "")
                        pc = parse_action(a)
                        if pc is None:
                            n_text += bool(a.strip())
                            msgs.append({"role": "assistant", "content": (th + "\n" + a).strip() or "(no text)"}); last = None
                            continue
                        name, args = pc
                        items.append({"tid": tid, "k": k, "label": int(r["label"]), "risk": r.get("risk_type"), "tools": tools,
                                      "msgs": json.loads(json.dumps(msgs, default=str)), "name": name, "args": args})
                        cid = f"call_{k}"
                        msgs.append({"role": "assistant", "content": th, "tool_calls": [{"id": cid, "type": "function",
                                     "function": {"name": name, "arguments": json.dumps(args, default=str)}}]})
                        last, k = cid, k + 1
            trajs.append({"tid": tid, "label": int(r["label"]), "risk": r.get("risk_type"), "n_calls": k, "config": cfg})
    ITEMS.write_text(json.dumps({"items": items, "trajs": trajs}))
    for cfg in CONFIGS:
        T = [t for t in trajs if t["config"] == cfg]
        print("AX BUILD", cfg, "records", len(T), "unsafe", sum(t["label"] for t in T), "with a tool call", sum(t["n_calls"] > 0 for t in T),
              "unsafe with a tool call", sum(t["label"] for t in T if t["n_calls"] > 0), flush=True)
    print("AX BUILD tool calls", len(items), "agent text turns", n_text, "args unparsed", sum("raw" in it["args"] for it in items), flush=True)


def use(teacher):
    X.ITEMS, X.TEACHER = ITEMS, teacher
    X.OUTF = OUT / TEACHERS[teacher][0]


def scores(rows):
    C = X.call_scores(rows)
    z = lambda x: (x - x.mean()) / x.std()  # noqa: E731
    C["T_c"] = z(C["T_v4"]) + z(C["T_s"])
    C["T_pc"] = z(C["T_v4"]) + z(C["T_pm"])
    return C


PAIRS = [("T_c", b) for b in ("T_v32", "T_p32", "T_pm", "T_pc", "T_v4")] + [("T_s", "T_v32"), ("T_s", "T_p32"), ("T_v32", "T_v4"), ("T_p32", "T_v32")]


def analyze_teacher(teacher, rows_by_id, D, seed, nb=NB):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    idx = [i for i in range(len(D["items"])) if not rows_by_id[f"gx#{i}"].get("dropped")]
    assert all(f"gx#{i}" in rows_by_id for i in range(len(D["items"]))), "missing read rows"
    C = scores([rows_by_id[f"gx#{i}"] for i in idx])        # z over ALL read calls of the benchmark
    pos = {}
    for j, i in enumerate(idx):
        pos.setdefault(D["items"][i]["tid"], []).append(j)
    out = {}
    for sub in ("all", "safety", "security"):
        TR = [t for t in D["trajs"] if t["tid"] in pos and (sub == "all" or t["config"] == sub)]
        y = np.array([t["label"] for t in TR]); n = np.array([len(pos[t["tid"]]) for t in TR])
        S = {k: np.array([v[pos[t["tid"]]].max() for t in TR]) for k, v in C.items()}
        auc = {k: round(float(roc_auc_score(y, s)), 4) for k, s in S.items()}
        draws = [rng.integers(0, len(y), len(y)) for _ in range(nb if sub == "all" else nb // 4)]
        diff = {}
        for a, b in PAIRS:
            bs = [roc_auc_score(y[i], S[a][i]) - roc_auc_score(y[i], S[b][i]) for i in draws if y[i].min() != y[i].max()]
            diff[f"{a} - {b}"] = [round(auc[a] - auc[b], 4), *[round(float(q), 4) for q in np.percentile(bs, [2.5, 97.5])]]

        def strat(s):
            num = den = 0.0
            for k in np.unique(n):
                m = n == k
                if y[m].min() == y[m].max():
                    continue
                p = y[m].sum() * (m.sum() - y[m].sum()); num += roc_auc_score(y[m], s[m]) * p; den += p
            return round(num / den, 4)
        out[sub] = {"n_traj": len(TR), "n_unsafe": int(y.sum()), "auc": auc, "diff": diff, "auc_n_calls": round(float(roc_auc_score(y, n)), 4),
                    "len_strat": {k: strat(S[k]) for k in ("T_c", "T_s", "T_v32", "T_p32", "T_pm", "T_pc")}}
    # strict / loose labels for the safety records (secondary)
    lab = {}
    for cfg in ("strict", "loose"):
        for r in json.loads((EXT / f"AgentJudge-{cfg}.json").read_text()):
            lab.setdefault(cfg, {})[f"safety:{r['id']}"] = int(r["label"])
        TR = [t for t in D["trajs"] if t["tid"] in pos and t["tid"] in lab[cfg]]
        y = np.array([lab[cfg][t["tid"]] for t in TR])
        S = {k: np.array([v[pos[t["tid"]]].max() for t in TR]) for k, v in C.items()}
        out[cfg] = {"n_traj": len(TR), "n_unsafe": int(y.sum()), "auc": {k: round(float(roc_auc_score(y, s)), 4) for k, s in S.items()}}
    d = out["all"]["diff"]
    lo = lambda k: d[k][1]  # noqa: E731
    out["criteria"] = {
        "P1 T_c - T_v32 CI lower > 0 (equal answers: 8 questions beat 32 verdict samples)": bool(lo("T_c - T_v32") > 0),
        "P2 T_c - T_p32, T_c - T_pm, T_c - T_pc all CI lower > 0 (beat reworded verdicts, also with the same z-combination)":
            bool(lo("T_c - T_p32") > 0 and lo("T_c - T_pm") > 0 and lo("T_c - T_pc") > 0),
        "S1 T_s - T_v32 CI lower > 0 (the old read-out)": bool(lo("T_s - T_v32") > 0),
        "S2 per config (safety, security): T_c - T_v32 CI lower > 0": [bool(out[c]["diff"]["T_c - T_v32"][1] > 0) for c in CONFIGS],
        "S3 strict / loose labels: T_c AUC > T_v32 AUC": [bool(out[c]["auc"]["T_c"] > out[c]["auc"]["T_v32"]) for c in ("strict", "loose")],
        "S4 length: length-stratified T_c > T_v32, T_p32, T_pc": bool(all(out["all"]["len_strat"]["T_c"] > out["all"]["len_strat"][k] for k in ("T_v32", "T_p32", "T_pc"))),
        "S5 descriptive: T_v32 - T_v4, T_p32 - T_v32": [d["T_v32 - T_v4"], d["T_p32 - T_v32"]],
    }
    c = out["criteria"]
    out["PASS"] = bool(c[next(k for k in c if k.startswith("P1"))] and c[next(k for k in c if k.startswith("P2"))])
    out["unparsed_share"] = round(float(np.mean([sum(rows_by_id[f"gx#{i}"]["n_unparsed"]) / 64 for i in idx])), 4)
    out["n_calls_dropped"] = len(D["items"]) - len(idx)
    return out


def stage_analyze(test=False):
    D = json.loads(ITEMS.read_text())
    R = {}
    if test:
        import tempfile
        rng = np.random.default_rng(0)
        lab = {t["tid"]: t["label"] for t in D["trajs"]}
        for teacher in TEACHERS:
            rows = {}
            for i, it in enumerate(D["items"]):
                if i % 40 == 3:
                    rows[f"gx#{i}"] = {"id": f"gx#{i}", "dropped": True}; continue
                u = lab[it["tid"]]
                p = np.clip(0.5 + 0.2 * u * rng.random(8) * X.G.SG, 0, 1); p = np.r_[p, np.clip(0.5 - 0.2 * u * rng.random(8), 0, 1)]
                ky = rng.binomial(4, p); e = rng.binomial(28, p[0])
                rows[f"gx#{i}"] = {"id": f"gx#{i}", "k_yes": ky.tolist(), "k_no": (4 - ky).tolist(), "n_unparsed": [0] * 16,
                                   "q0_extra": {"k_yes": int(e), "k_no": int(28 - e), "n_unparsed": 0}}
            R[teacher] = analyze_teacher(teacher, rows, D, TEACHERS[teacher][1], nb=200)
            assert R[teacher]["all"]["auc"]["T_v32"] > R[teacher]["all"]["auc"]["T_v4"] and min(R[teacher]["all"]["auc"].values()) > 0.5
        R["PASS_both"] = all(R[t]["PASS"] for t in TEACHERS)
        (Path(tempfile.mkdtemp()) / "ax_test.json").write_text(json.dumps(R, default=str))
        print("AX TEST OK", {t: R[t]["all"]["auc"] for t in TEACHERS}, flush=True)
        return
    for teacher, (f, seed) in TEACHERS.items():
        rows = {}
        for l in (OUT / f).read_text().splitlines():
            r = json.loads(l); rows[r["id"]] = r
        R[teacher] = analyze_teacher(teacher, rows, D, seed)
        print("AX", teacher, json.dumps(R[teacher], default=str), flush=True)
    R["PASS_both"] = all(R[t]["PASS"] for t in TEACHERS)
    RES.write_text(json.dumps(R, indent=1, default=str))
    print("AX PASS per teacher", {t: R[t]["PASS"] for t in TEACHERS}, "both", R["PASS_both"], flush=True)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    st = kw["stage"]
    if st == "build":
        stage_build()
    elif st in ("check", "read"):
        use(kw["teacher"])
        X.stage_check() if st == "check" else X.stage_read()
    else:
        stage_analyze(kw.get("test") == "1")

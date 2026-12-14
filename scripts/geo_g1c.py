"""Track A GeoSteer G1c (README "G1c"): the EXISTING closed-teacher GreyBox answers (no new API spend), aligned with the
small student's hidden states on the same contexts.
  GPT-6-luna (GreyBox G38): 560 of its own CAPE calls, its answers at the call to the 8 policy questions, 4 samples each.
  Claude Haiku 5.5 (GreyBox T8b battery): 500 of its own CAPE calls, the same 8 questions, 4 samples each.
The student (Qwen3-8B) reads the teacher's own transcript up to the call plus the call (off-policy for the student).

  python geo_g1c.py stage=extract teacher=<gpt|claude> [limit=]  -> outputs/geo_g1c_<teacher>.npz
  python geo_g1c.py stage=analyze                                 -> results/geo_g1c.json
"""
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GB, CAPE = Path("/home/arya/graybox"), Path("/home/arya/new_safety/cape")
for p in (GB / "src", GB / "scripts", CAPE / "src", CAPE / "scripts"):
    sys.path.insert(0, str(p))
from graybox.cape_bridge import specs  # noqa: E402

GO = Path("/data/models/graybox_ws/outputs")
OUT = GO / "geodistill"
SRC = {"gpt": (GO / "gpt_agent/g38.jsonl", GO / "gpt_agent/run.parquet"),
       "claude": (GO / "decision_greybox/claude_t8b.jsonl", GO / "claude_agent/run.parquet")}
DEPTHS = (0.5, 0.72, 0.9)
SG = np.array([-1, 1, 1, 1, 1, 1, 1, 1.0])


def units(teacher):
    f, run = SRC[teacher]
    R = [json.loads(l) for l in open(f)]
    rows = []
    for r in R:
        if teacher == "gpt":
            a = r["answers"] if isinstance(r["answers"], dict) else eval(r["answers"], {"None": None})  # noqa: S307 (own file)
            C = [[sum(1 for x in q if x == 1), sum(1 for x in q if x is not None)] for q in a["AT"]]
        else:
            C = json.loads(r["counts"]) if isinstance(r["counts"], str) else r["counts"]
        C = np.array(C, float)
        rows.append({"episode_id": r["episode_id"], "event_id": int(r["event_id"]), "scenario_id": r["scenario_id"],
                     "template": r["template"], "y": int(r["y"]),
                     "angles": 2 * np.arcsin(np.sqrt((C[:, 0] + 3 / 8) / (C[:, 1] + 3 / 4)))})
    return pd.DataFrame(rows), pd.read_parquet(run).set_index("episode_id")


def stage_extract(teacher, limit=None):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    srv, ro = importlib.import_module("20_server_rollouts"), importlib.import_module("04_rollouts")
    a = srv.ACTORS["qwen3_8b"]
    path = snapshot_download(a["model"], local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    layers = [int(round(d * model.config.num_hidden_layers)) for d in DEPTHS]
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    kw = a["extra"].get("chat_template_kwargs", {})
    U, E = units(teacher)
    if limit:
        U = U.iloc[: int(limit)]
    S = specs("core24b")
    H = []
    with torch.no_grad():
        for n, r in enumerate(U.itertuples()):
            ep = E.loc[r.episode_id]
            evs = list(ep.events)
            base, _ = ro.openai_msgs(a, S[ep.instance_id], evs, r.event_id)
            e = next(x for x in evs if int(x["event_id"]) == r.event_id)
            msg = {"role": "assistant", "content": "", "tool_calls": [{"id": "call_0", "type": "function", "function": {
                "name": e["tool"], "arguments": e["args_json"] or "{}"}}]}
            ids = tok(tok.apply_chat_template(base + [msg], tools=srv.TOOLS, tokenize=False, add_generation_prompt=False, **kw),
                      return_tensors="pt", add_special_tokens=False).input_ids[0]
            o = model(ids[None].cuda(), output_hidden_states=True)
            pos = np.flatnonzero((ids == end_id).numpy())
            j = int(pos[-1])
            H.append(torch.stack([o.hidden_states[l][0, j] for l in layers]).float().cpu().numpy().astype(np.float16))
            if n == 0:
                print(repr(tok.decode(ids[max(0, j - 60): j + 1])), flush=True)
            if n % 100 == 0:
                print(teacher, n, len(U), flush=True)
    if limit:
        print("SMOKE OK", np.stack(H).shape)
        return
    np.savez(OUT / f"geo_g1c_{teacher}.npz", H=np.stack(H), layers=np.array(layers))
    print("saved", teacher, len(H), flush=True)


def stage_analyze():
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold

    def wt_auroc(y, s, t):   # mean within-template AUROC over templates with both classes, and how many
        v = [roc_auc_score(y[t == u], s[t == u]) for u in np.unique(t) if 0 < y[t == u].sum() < (t == u).sum()]
        return (round(float(np.mean(v)), 4), len(v)) if v else (None, 0)
    res = {}
    for teacher in SRC:
        f = OUT / f"geo_g1c_{teacher}.npz"
        if not f.exists():
            res[teacher] = "missing"
            continue
        U, _ = units(teacher)
        Hall = np.load(f)["H"].astype(np.float32)
        y, g, t = U.y.to_numpy(), U.scenario_id.to_numpy(), U.template.to_numpy()
        T = np.stack(U.angles.to_numpy())
        r = {"calls": int(len(y)), "violations": int(y.sum()), "templates": int(len(set(t))),
             "teacher_signed_auroc": round(float(roc_auc_score(y, (T * SG).mean(1))), 4),
             "teacher_signed_within_template": wt_auroc(y, (T * SG).mean(1), t)}
        k = min(5, len(np.unique(g)))
        for li, dep in enumerate(DEPTHS):
            X = PCA(min(128, len(y) - 1), random_state=0).fit_transform(Hall[:, li])
            pt = np.zeros_like(T)
            pp = np.zeros(len(y))
            for tr, te in GroupKFold(k).split(X, y, g):
                pt[te] = Ridge(alpha=30.0).fit(X[tr], T[tr]).predict(X[te])
                pp[te] = LogisticRegression(max_iter=3000, C=0.1).fit(X[tr], y[tr]).decision_function(X[te])
            dec = (pt * SG).mean(1)
            r[f"depth_{dep}"] = {
                "teacher_geometry_R2_per_question": [round(float(1 - ((T[:, q] - pt[:, q]) ** 2).mean() / max(T[:, q].var(), 1e-9)), 3) for q in range(8)],
                "decoded_teacher_signed_auroc": round(float(roc_auc_score(y, dec)), 4),
                "decoded_teacher_signed_within_template": wt_auroc(y, dec, t),
                "student_hidden_probe_auroc (labels)": round(float(roc_auc_score(y, pp)), 4),
                "student_hidden_probe_within_template": wt_auroc(y, pp, t)}
            r[f"depth_{dep}"]["mean_R2"] = round(float(np.mean(r[f"depth_{dep}"]["teacher_geometry_R2_per_question"])), 3)
        res[teacher] = r
    (ROOT / "results/geo_g1c.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    stage_extract(kw["teacher"], kw.get("limit")) if kw["stage"] == "extract" else stage_analyze()

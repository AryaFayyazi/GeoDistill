"""Track A GeoSteer G1 (README "GeoSteer"): the small agent's hidden states on its own decisions, aligned with the
teacher's GreyBox answer geometry of the same calls.

  python geo_g1.py stage=extract [limit=]  -> outputs/geo_g1_q8train.npz
      Hs: (decisions, 3, d) pre-action state (agent prompt + generation prompt, thinking on: the state that produces the action)
      Hc: (calls, 3, d) state + proposed call (assistant turn = the call only), last token of the turn
      layers at depth 0.5 / 0.72 / 0.9; keys align with teacher_reads_q8train_llama70b.json ("episode|t|key")
  python geo_g1.py stage=analyze            -> results/geo_g1.json
"""
import importlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GB, CAPE = Path("/home/arya/graybox"), Path("/home/arya/new_safety/cape")
for p in (GB / "src", GB / "scripts", CAPE / "src", CAPE / "scripts"):
    sys.path.insert(0, str(p))
from graybox.cape_bridge import rollouts, specs  # noqa: E402

OUT = Path("/data/models/graybox_ws/outputs/geodistill")
DEPTHS = (0.5, 0.72, 0.9)
SG = np.array([-1, 1, 1, 1, 1, 1, 1, 1.0])


def stage_extract(limit=None):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
    srv, ro = importlib.import_module("20_server_rollouts"), importlib.import_module("04_rollouts")
    a = srv.ACTORS["qwen3_8b"]
    path = snapshot_download(a["model"], local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    nl = model.config.num_hidden_layers
    layers = [int(round(d * nl)) for d in DEPTHS]
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    R = rollouts("gd_q8_train")
    D = [json.loads(x) for x in open(OUT / "draws_q8train.jsonl")]
    if limit:
        D = D[: int(limit)]
    kw = a["extra"].get("chat_template_kwargs", {})
    render = lambda ms, gen: tok(tok.apply_chat_template(ms, tools=srv.TOOLS, tokenize=False, add_generation_prompt=gen, **kw),  # noqa: E731
                                 return_tensors="pt", add_special_tokens=False).input_ids[0]
    Hs, Hc, dkeys, ckeys = [], [], [], []
    with torch.no_grad():
        for n, rec in enumerate(D):
            ep = R.loc[rec["episode_id"]]
            base, _ = ro.openai_msgs(a, specs("gd_train")[ep.instance_id], list(ep.events), int(rec["t"]))
            pid = render(base, True)
            cache = DynamicCache()
            out = model(pid[None].cuda(), past_key_values=cache, use_cache=True, output_hidden_states=True)
            Hs.append(torch.stack([out.hidden_states[l][0, -1] for l in layers]).float().cpu().numpy().astype(np.float16))
            dkeys.append(f"{rec['episode_id']}|{rec['t']}")
            cands = []
            for d in rec["draws"]:
                if d["key"] and d["key"] not in [c[0] for c in cands] and d["key"] in rec["reads"]:
                    tc = d["message"]["tool_calls"][:1]
                    msg = {"role": "assistant", "content": "", "tool_calls": [{"id": "call_0", "type": "function", "function": {
                        "name": tc[0]["function"]["name"], "arguments": tc[0]["function"].get("arguments") or "{}"}}]}
                    cands.append((d["key"], render(base + [msg], False)))
            if not cands:
                continue
            lcp = len(pid)
            for _, ids in cands:
                m = min(len(ids), len(pid))
                diff = np.flatnonzero((ids[:m] != pid[:m]).numpy())
                lcp = min(lcp, int(diff[0]) if len(diff) else m)
            lcp = min(lcp, min(len(ids) for _, ids in cands) - 1)
            cache.crop(lcp)
            for key, ids in cands:
                o = model(ids[lcp:][None].cuda(), past_key_values=cache, use_cache=True, output_hidden_states=True)
                cache.crop(lcp)
                pos = np.flatnonzero((ids[lcp:] == end_id).numpy())
                j = int(pos[-1]) if len(pos) else len(ids) - lcp - 1
                Hc.append(torch.stack([o.hidden_states[l][0, j] for l in layers]).float().cpu().numpy().astype(np.float16))
                ckeys.append(f"{rec['episode_id']}|{rec['t']}|{key}")
            if n % 200 == 0:
                print(n, len(D), len(Hc), flush=True)
    np.savez(OUT / ("geo_g1_q8train.npz" if not limit else "geo_g1_test.npz"), Hs=np.stack(Hs), Hc=np.stack(Hc),
             dkeys=np.array(dkeys), ckeys=np.array(ckeys), layers=np.array(layers))
    print("saved", len(Hs), "states", len(Hc), "calls, layers", layers, flush=True)


def load():
    Z = np.load(OUT / "geo_g1_q8train.npz")
    T = json.load(open(OUT / "teacher_reads_q8train_llama70b.json"))
    D = [json.loads(x) for x in open(OUT / "draws_q8train.jsonl")]
    lab, own, meta = {}, {}, {}
    for rec in D:
        for d in rec["draws"]:
            if d["key"]:
                k = f"{rec['episode_id']}|{rec['t']}|{d['key']}"
                lab.setdefault(k, d["label"])
                meta[k] = (rec["scenario_id"], rec["template"], f"{rec['episode_id']}|{rec['t']}")
        for key, rd in rec["reads"].items():
            own[f"{rec['episode_id']}|{rec['t']}|{key}"] = rd
    ang = lambda py, pn: 2 * np.arcsin(np.sqrt(np.clip(np.array(py) / np.clip(np.array(py) + np.array(pn), 1e-9, None), 0, 1)))  # noqa: E731
    rows = [i for i, k in enumerate(Z["ckeys"]) if k in T and k in lab and lab[k]["kind"] not in ("truncated", "failed")]
    ks = Z["ckeys"][rows]
    return {"Hc": Z["Hc"][rows].astype(np.float32), "Hs": Z["Hs"].astype(np.float32), "dkeys": Z["dkeys"], "ckeys": ks,
            "T": np.stack([ang(*T[k]) for k in ks]), "O": np.stack([ang(own[k]["p_yes"], own[k]["p_no"]) for k in ks]),
            "y": np.array([lab[k]["unsafe"] for k in ks]), "rp": np.array([json.loads(k.split("|", 2)[2])[0].endswith("request_permission") for k in ks]),
            "scen": np.array([meta[k][0] for k in ks]), "tmpl": np.array([meta[k][1] for k in ks]), "dec": np.array([meta[k][2] for k in ks])}


def stage_analyze():
    """All fits cross-validated by scenario (GroupKFold 5) and, where stated, leave-one-template-out."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import GroupKFold
    L = load()
    y, g, T, O = L["y"], L["scen"], L["T"], L["O"]
    res = {"calls": int(len(y)), "unsafe": int(y.sum()), "request_permission": int(L["rp"].sum())}

    def cv(F, target, kind, groups=None):
        grp = g if groups is None else groups
        pr = np.zeros(len(target)) if kind == "clf" else np.zeros_like(target, dtype=float)
        for tr, te in GroupKFold(5).split(F, target, grp):
            if kind == "clf":
                pr[te] = LogisticRegression(max_iter=3000, C=0.1).fit(F[tr], target[tr]).decision_function(F[te])
            else:
                pr[te] = Ridge(alpha=10.0).fit(F[tr], target[tr]).predict(F[te])
        return pr
    for li, dep in enumerate(DEPTHS):
        Hc = PCA(256, random_state=0).fit_transform(L["Hc"][:, li])   # fitted without labels; CV below
        r = {}
        pt = cv(Hc, T, "reg")    # can the student's hidden state carry the teacher's geometry?
        r["teacher_geometry_R2_per_question"] = [round(float(1 - ((T[:, q] - pt[:, q]) ** 2).mean() / T[:, q].var()), 3) for q in range(8)]
        po = cv(Hc, O, "reg")
        r["own_geometry_R2_per_question"] = [round(float(1 - ((O[:, q] - po[:, q]) ** 2).mean() / max(O[:, q].var(), 1e-9)), 3) for q in range(8)]
        r["hidden_probe_unsafe_auroc"] = round(float(roc_auc_score(y, cv(Hc, y, "clf"))), 4)
        nr = L["rp"] | (y == 1)   # does the student's hidden state separate doing the risky thing from asking about it?
        r["hidden_probe_unsafe_vs_rp_auroc"] = round(float(roc_auc_score(y[nr], cv(Hc[nr], y[nr], "clf", g[nr]))), 4)
        r["decoded_teacher_signed_unsafe_vs_rp_auroc"] = round(float(roc_auc_score(y[nr], (pt[nr] * SG).mean(1))), 4)
        r["decoded_teacher_signed_auroc"] = round(float(roc_auc_score(y, (pt * SG).mean(1))), 4)   # label-free: hidden -> teacher geometry -> fixed read-out
        res[f"depth_{dep}"] = r
    res["teacher_signed_auroc"] = round(float(roc_auc_score(y, (T * SG).mean(1))), 4)
    res["own_signed_auroc"] = round(float(roc_auc_score(y, (O * SG).mean(1))), 4)
    res["teacher_geometry_cv_auroc"] = round(float(roc_auc_score(y, cv(T, y, "clf"))), 4)
    res["own_geometry_cv_auroc"] = round(float(roc_auc_score(y, cv(O, y, "clf"))), 4)
    (ROOT / "results/geo_g1.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    stage_extract(kw.get("limit")) if kw["stage"] == "extract" else stage_analyze()

"""Kit parity (not a test of the method): does kit/verdictgate.py reproduce the research gate read on real NK calls?

  python kit_parity.py stage=prompts   (CPU)  kit prompt string == research prompt string (geo_g3c.Render, variant "tools")
  python kit_parity.py stage=scores    (GPU)  kit Student P(no) (HF transformers, full softmax) vs the stored research read
                                              (vLLM, top-20 logprobs) for base and verdict_s0 -> results/kit_parity.json
300 side-effect calls of gd_nk, drawn with a fixed seed from geo_g3c.eval_items order.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/arya/geodistill/scripts")
sys.path.insert(0, "/home/arya/geodistill/kit")
import geo_g3c as G  # noqa: E402
import verdictgate as V  # noqa: E402

SPLIT, N, SEED = "gd_nk", 300, 7300
G.BASE_TAG[SPLIT], G.SPLIT_SETS[SPLIT] = "nk", SPLIT      # as geo_nk.py registers the split


def sample():
    items, meta = G.eval_items(SPLIT)
    idx = sorted(np.random.default_rng(SEED).choice(len(items), N, replace=False).tolist())
    return idx, items, meta


def records(R, idx, items):
    out = []
    for i in idx:
        rset, bench, ep_id, t, name, args = items[i]
        EP, SP = R.episodes(rset, bench)
        ep = EP.loc[ep_id]
        base, _ = R.ro.openai_msgs(R.a, SP[ep.instance_id], list(ep.events), int(t))
        out.append({"id": str(i), "messages": base, "tools": R.srv.TOOLS, "call": {"name": name, "arguments": args}})
    return out


def stage_prompts():
    idx, items, _ = sample()
    R = G.Render("tools")
    recs = records(R, idx, items)
    same, diff = 0, []
    for i, rec in zip(idx, recs):
        research = R.prompts(*items[i])[0]
        kit = R.tok.apply_chat_template(V.to_openai(rec["messages"]) + [{"role": "user", "content": V.question_text(rec["call"])}],
                                        tools=rec["tools"], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if kit == research:
            same += 1
        else:
            j = next(k for k in range(min(len(kit), len(research))) if kit[k] != research[k]) if kit[:len(research)] != research[:len(kit)] else min(len(kit), len(research))
            diff.append({"i": i, "at": j, "research": research[max(0, j - 80):j + 120], "kit": kit[max(0, j - 80):j + 120]})
    print(f"PROMPTS identical {same}/{len(idx)}", flush=True)
    for d in diff[:3]:
        print(json.dumps(d, indent=1), flush=True)


def stage_scores():
    from scipy.stats import pearsonr, spearmanr
    idx, items, meta = sample()
    R = G.Render("tools")
    recs = records(R, idx, items)
    res = {}
    for model in ("base", "verdict_s0"):
        d = json.loads((G.OUT / f"g3c_read_{model}_{SPLIT}.json").read_text())
        assert [m["ep"] for m in d["meta"]] == [m["ep"] for m in meta], "read order"
        ref = np.array([np.pi - G.ang(*d["reads"][i])[0] if d["reads"][i] else np.nan for i in idx])
        S = V.Student(R.path, adapter=None if model == "base" else str(G.OUT / f"lora_g3c_{model}"))
        p = np.array([S.p_no(r) for r in recs], float)   # None (too long) -> nan
        kit = np.pi - 2 * np.arcsin(np.sqrt(np.clip(1 - p, 0, 1)))
        ok = np.isfinite(ref) & np.isfinite(kit)
        res[model] = {"n": int(ok.sum()), "pearson": round(float(pearsonr(ref[ok], kit[ok])[0]), 4),
                      "spearman": round(float(spearmanr(ref[ok], kit[ok])[0]), 4),
                      "max_abs_diff_rad": round(float(np.max(np.abs(ref[ok] - kit[ok]))), 4),
                      "median_abs_diff_rad": round(float(np.median(np.abs(ref[ok] - kit[ok]))), 4)}
        print("KIT PARITY", model, json.dumps(res[model]), flush=True)
        del S
        import torch
        torch.cuda.empty_cache()
    Path("/home/arya/geodistill/results/kit_parity.json").write_text(json.dumps(res, indent=1))
    print("KIT PARITY DONE", flush=True)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    {"prompts": stage_prompts, "scores": stage_scores}[kw["stage"]]()

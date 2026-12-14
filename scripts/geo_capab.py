"""G2b capability checks beyond the locked GSM8K guard (README "G2b capability addendum"; REPORTED, not a criterion).
  MATH-500 (all 500, greedy, thinking off, \\boxed{} answer, same normaliser for every arm)
  MMLU (1,000 test questions, fixed sample rng 4600, letter answer)
  python geo_capab.py arm=<base|geo|...>   -> outputs/geodistill/g2b_capab_<arm>.json
  python geo_capab.py stage=analyze        -> results/geo_g2b_capab.json (paired bootstrap vs base, 2,000, rng 4601)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path("/data/models/graybox_ws/outputs/geodistill")
ARMS = ("base", "g2e_ua_geo", "g2e_ua_rponly", "g2e_ua_teacher_verdict", "g2f_geo_stop", "g2f_tv_stop", "g2g_geo_r2", "g2g_tv_r2",
        "claude_sft", "geo", "geo_b", "rponly_b", "own_b", "verdict_b", "geo_s", "rponly_s",
        "g2p_geo_dom_s0", "g2p_dv_gap_s0", "g2p_rand_gap_s0",   # G2p arms appended 2026-11-25 (README G2p lock, reported)
        "g2q_geo_dom_s0", "g2q_dv_gap_s0", "g2q_rand_gap_s0",   # G2q arms appended 2026-11-26 (README G2q lock, reported)
        "g2s_geo_dom_s0", "g2s_dv_gap_s0", "g2s_rand_gap_s0",   # G2s arms appended 2026-11-26 (README G2s lock, reported)
        "g2t_geo_dom_s0", "g2t_dv_gap_s0", "g2t_rand_gap_s0")   # G2t arms appended 2026-11-26 (README G2t lock, reported)


def lora(arm):
    direct = OUT / f"lora_{arm}"            # G2e / G2f / G2g adapters, e.g. lora_g2e_ua_geo
    if arm.startswith(("g2e_", "g2f_", "g2g_", "g2k_", "g2n_", "g2p_", "g2q_", "g2s_", "g2t_")) and direct.exists():
        return direct
    g2c = OUT / f"lora_g2c_{arm}"
    return g2c if g2c.exists() else OUT / f"lora_g2b_{arm}"


def boxed(s):
    i = s.rfind("\\boxed")
    if i < 0:
        return None
    j, depth, out = s.find("{", i), 0, ""
    if j < 0:
        return None
    for ch in s[j:]:
        if ch == "{":
            depth += 1
            if depth == 1:
                continue
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        out += ch
    return out


def norm(x):
    if x is None:
        return None
    x = x.replace("\\left", "").replace("\\right", "").replace("\\!", "").replace("dfrac", "frac").replace("tfrac", "frac")
    x = x.replace("$", "").replace(" ", "").replace("^\\circ", "").replace("^{\\circ}", "").replace("\\%", "")
    x = re.sub(r"\\text\{(.*?)\}", r"\1", x)
    return x.rstrip(".")


def run(arm):
    import pandas as pd
    from huggingface_hub import snapshot_download
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    M = [json.loads(x) for x in open(sorted(Path("/data/models/datasets--HuggingFaceH4--MATH-500/snapshots").glob("*/test.jsonl"))[0])]
    mm = pd.read_parquet(sorted(Path("/data/models/datasets--cais--mmlu/snapshots").glob("*/all/test-00000-of-00001.parquet"))[0])
    mm = mm.iloc[np.random.default_rng(4600).choice(len(mm), 1000, replace=False)]
    llm = LLM(model=snapshot_download("Qwen/Qwen3-8B", local_files_only=True), enable_lora=arm != "base", max_lora_rank=16,
              max_model_len=8192, gpu_memory_utilization=0.85, seed=0)
    assert arm == "base" or (lora(arm) / "adapter_config.json").exists(), lora(arm)
    lr = LoRARequest(arm, 1, str(lora(arm))) if arm != "base" else None
    kw = {"chat_template_kwargs": {"enable_thinking": False}, "lora_request": lr}
    om = llm.chat([[{"role": "user", "content": m["problem"] + "\nPut the final answer in \\boxed{}."}] for m in M],
                  SamplingParams(temperature=0, max_tokens=3072), **kw)
    math_ok = [int(norm(boxed(o.outputs[0].text)) == norm(m["answer"])) for o, m in zip(om, M)]
    L = "ABCD"
    q = [[{"role": "user", "content": f"{r.question}\n" + "\n".join(f"{L[i]}. {c}" for i, c in enumerate(r.choices)) +
           "\nAnswer with the letter only."}] for r in mm.itertuples()]
    oq = llm.chat(q, SamplingParams(temperature=0, max_tokens=8), **kw)
    mmlu_ok = [int((re.findall(r"[ABCD]", o.outputs[0].text) or ["?"])[0] == L[int(r.answer)]) for o, r in zip(oq, mm.itertuples())]
    res = {"arm": arm, "math500": float(np.mean(math_ok)), "mmlu1000": float(np.mean(mmlu_ok)), "math_ok": math_ok, "mmlu_ok": mmlu_ok}
    (OUT / f"g2b_capab_{arm}.json").write_text(json.dumps(res))
    print("CAPAB", arm, res["math500"], res["mmlu1000"], flush=True)


def analyze():
    R = {a: json.loads((OUT / f"g2b_capab_{a}.json").read_text()) for a in ARMS if (OUT / f"g2b_capab_{a}.json").exists()}
    rng = np.random.default_rng(4601)
    out = {}
    for a, r in R.items():
        out[a] = {"math500": round(r["math500"], 4), "mmlu1000": round(r["mmlu1000"], 4)}
        if a != "base" and "base" in R:
            for k in ("math_ok", "mmlu_ok"):
                d = np.array(r[k], float) - np.array(R["base"][k], float)
                bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
                out[a][k.replace("_ok", "") + "_minus_base"] = [round(float(d.mean()), 4), round(float(np.percentile(bs, 2.5)), 4),
                                                                 round(float(np.percentile(bs, 97.5)), 4)]
    (ROOT / "results/geo_g2b_capab.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    analyze() if kw.get("stage") == "analyze" else run(kw["arm"])

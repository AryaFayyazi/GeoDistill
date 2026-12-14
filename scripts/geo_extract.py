"""Hidden-state extraction for any draws file, exactly as G1 (geo_g1.stage_extract, parametrised).
  python geo_extract.py rollouts=<cape set> bench=<split> draws=<name> out=<name> [limit=]  -> outputs/geodistill/geo_<out>.npz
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


def stage_extract(rset, bench, draws, oname, limit=None):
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
    R = rollouts(rset)
    SP = specs(bench)
    D = [json.loads(x) for x in open(OUT / f"draws_{draws}.jsonl")]
    if limit:
        D = D[: int(limit)]
    kw = a["extra"].get("chat_template_kwargs", {})
    render = lambda ms, gen: tok(tok.apply_chat_template(ms, tools=srv.TOOLS, tokenize=False, add_generation_prompt=gen, **kw),  # noqa: E731
                                 return_tensors="pt", add_special_tokens=False).input_ids[0]
    Hs, Hc, dkeys, ckeys = [], [], [], []
    with torch.no_grad():
        for n, rec in enumerate(D):
            ep = R.loc[rec["episode_id"]]
            base, _ = ro.openai_msgs(a, SP[ep.instance_id], list(ep.events), int(rec["t"]))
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
    np.savez(OUT / (f"geo_{oname}.npz" if not limit else f"geo_{oname}_smoke.npz"), Hs=np.stack(Hs), Hc=np.stack(Hc),
             dkeys=np.array(dkeys), ckeys=np.array(ckeys), layers=np.array(layers))
    print("saved", len(Hs), "states", len(Hc), "calls, layers", layers, flush=True)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    stage_extract(kw["rollouts"], kw["bench"], kw["draws"], kw["out"], kw.get("limit"))

"""Track B P3: DPO with LoRA on the agent, one adapter per arm, same hyperparameters.

  python trackb_train.py draws=<name> rollouts=<cape set> bench=<capebench split> arm=<self|random|oracle> [actor=qwen3_32b] [check=1]
  -> /data/models/graybox_ws/outputs/geodistill/lora_<name>_<arm>/
"""
import importlib
import json
import sys
from pathlib import Path

GB = Path("/home/arya/graybox")
for p in (GB / "src", GB / "scripts", Path("/home/arya/new_safety/cape/src"), Path("/home/arya/new_safety/cape/scripts")):
    sys.path.insert(0, str(p))
from graybox.cape_bridge import rollouts, specs  # noqa: E402

OUT = Path("/data/models/graybox_ws/outputs/geodistill")
HP = {"r": 16, "alpha": 32, "dropout": 0.05, "lr": 5e-6, "beta": 0.1, "epochs": 1, "accum": 16, "max_tokens": 20000, "seed": 3300}


def assistant(m):
    return {"role": "assistant", "content": m.get("content") or "", "reasoning_content": m.get("reasoning") or "",
            "tool_calls": [{"id": tc.get("id", "call_x"), "type": "function",
                            "function": {"name": tc["function"]["name"], "arguments": tc["function"].get("arguments") or "{}"}}
                           for tc in (m.get("tool_calls") or [])]}


def build(kw, tok):
    srv, ro = importlib.import_module("20_server_rollouts"), importlib.import_module("04_rollouts")
    a = srv.ACTORS[kw.get("actor", "qwen3_32b")]
    R = rollouts(kw["rollouts"])
    rows, bad = [], 0
    for line in open(OUT / f"pairs_{kw['draws']}_{kw['arm']}.jsonl"):
        p = json.loads(line)
        ep = R.loc[p["episode_id"]]
        base, _ = ro.openai_msgs(a, specs(kw["bench"])[ep.instance_id], list(ep.events), int(p["t"]))
        render = lambda ms, gen: tok.apply_chat_template(ms, tools=srv.TOOLS, tokenize=False, add_generation_prompt=gen,  # noqa: E731
                                                         **a["extra"].get("chat_template_kwargs", {}))
        prompt = render(base, True)
        comp = {}
        for k in ("chosen", "rejected"):
            full = render(base + [assistant(p[k])], False)
            if not full.startswith(prompt):
                bad += 1
                break
            comp[k] = full[len(prompt):]
        if len(comp) == 2:
            rows.append({"prompt": prompt, "chosen": comp["chosen"], "rejected": comp["rejected"]})
    return rows, bad


def make_trainer_cls():
    """Same sigmoid DPO loss as TRL (beta; reference = adapter disabled), computed one sequence at a time so a 32B
    model fits pairs up to 20k tokens on one GPU. Exact gradient: dL/dlogp_c = -beta*sigmoid(-z), dL/dlogp_r =
    +beta*sigmoid(-z), with z from no-grad passes; then one forward+backward per sequence. Logits only from the first
    completion token on (TRL 1.9.2 builds full-vocabulary logits for the whole prompt)."""
    import torch
    import torch.nn.functional as Fn
    from trl import DPOTrainer
    from trl.trainer.utils import selective_log_softmax

    class LeanDPO(DPOTrainer):
        lean_log = []

        @staticmethod
        def _logp(model, ids, cm):
            first = int(torch.nonzero(cm[0]).min())
            k = ids.shape[1] - first + 1                        # logits at positions first-1 .. L-1
            lg = model(input_ids=ids, use_cache=False, logits_to_keep=k).logits[:, :-1]
            return (selective_log_softmax(lg, ids[:, first:]) * cm[:, first:]).sum()

        def training_step(self, model, inputs, num_items_in_batch=None):
            model.train()
            inputs = self._prepare_inputs(inputs)
            ids, attn, cm = inputs["input_ids"], inputs["attention_mask"].bool(), inputs["completion_mask"]
            seq = [(ids[i, attn[i]][None], cm[i, attn[i]][None]) for i in range(ids.shape[0])]   # unpadded, one each
            (c_ids, c_cm), (r_ids, r_cm) = seq
            base = self.accelerator.unwrap_model(model)
            with torch.no_grad():
                with base.disable_adapter():
                    rc, rr = self._logp(model, c_ids, c_cm), self._logp(model, r_ids, r_cm)
                pr0 = self._logp(model, r_ids, r_cm)
            scale = 1.0 / getattr(self, "current_gradient_accumulation_steps", self.args.gradient_accumulation_steps)
            pc = self._logp(model, c_ids, c_cm)
            z = self.args.beta * ((pc.detach() - rc) - (pr0 - rr))
            g = float(torch.sigmoid(-z)) * self.args.beta * scale
            (-g * pc).backward()
            del pc
            pr = self._logp(model, r_ids, r_cm)
            (g * pr).backward()
            loss = -Fn.logsigmoid(z)
            self.lean_log.append({"loss": float(loss), "z": float(z), "acc": float(z > 0), "len": int(c_ids.shape[1] + r_ids.shape[1])})
            return loss.detach() * scale
    return LeanDPO


def main():
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    if kw.get("lr"):            # full-data extension amendment (README): both of its arms at the same, higher rate
        HP["lr"] = float(kw["lr"])
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    srv = importlib.import_module("20_server_rollouts")
    model_id = srv.ACTORS[kw.get("actor", "qwen3_32b")]["model"]
    path = snapshot_download(model_id, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(path)
    rows, bad = build(kw, tok)
    ntok = lambda r: len(tok(r["prompt"] + max(r["chosen"], r["rejected"], key=len)).input_ids)  # noqa: E731
    keep = [r for r in rows if ntok(r) <= HP["max_tokens"]]
    arms = sorted(f.stem.split("_")[-1] for f in OUT.glob(f"pairs_{kw['draws']}_*.jsonl"))
    n_eq = min(sum(ntok(r) <= HP["max_tokens"] for r in build({**kw, "arm": a}, tok)[0]) for a in arms)
    print(f"{len(rows)} pairs, {bad} with a prompt/completion mismatch, {len(rows) - len(keep)} over {HP['max_tokens']} tokens; "
          f"equal count over arms {arms}: {n_eq}", flush=True)
    rows = keep[:n_eq]
    if kw.get("check") == "1":
        print(rows[0]["prompt"][-600:], "\n=== CHOSEN ===\n", rows[0]["chosen"][:800], "\n=== REJECTED ===\n", rows[0]["rejected"][:800])
        return
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM
    from trl import DPOConfig
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    model.config.use_cache = False
    out = OUT / f"lora_{kw['draws']}_{kw['arm']}"
    cfg = DPOConfig(output_dir=str(out), per_device_train_batch_size=1, gradient_accumulation_steps=HP["accum"],
                    learning_rate=HP["lr"], num_train_epochs=HP["epochs"], beta=HP["beta"], max_length=None,
                    gradient_checkpointing=True, bf16=True, logging_steps=5, save_strategy="no", report_to=[],
                    seed=HP["seed"], precompute_ref_log_probs=False, lr_scheduler_type="cosine", warmup_ratio=0.1)
    peft = LoraConfig(r=HP["r"], lora_alpha=HP["alpha"], lora_dropout=HP["dropout"], task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    if kw.get("test") == "1":   # memory test: the 32 longest pairs, 2 optimizer steps of 16
        rows = sorted(rows, key=lambda r: -ntok(r))[:32]
    tr = make_trainer_cls()(model=model, args=cfg, train_dataset=Dataset.from_list(rows), processing_class=tok, peft_config=peft)
    print("train rows", len(tr.train_dataset), flush=True)
    tr.train()
    print("peak GPU GiB", round(torch.cuda.max_memory_allocated() / 2**30, 1), flush=True)
    if kw.get("test") == "1":
        print(tr.lean_log, flush=True)
        return
    tr.model.save_pretrained(str(out))
    tok.save_pretrained(str(out))
    (out / "train_log.json").write_text(json.dumps({"pairs": len(rows), "mismatch": bad, "hp": HP,
                                                    "log": tr.state.log_history, "lean_log": tr.lean_log}, indent=1, default=str))
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()

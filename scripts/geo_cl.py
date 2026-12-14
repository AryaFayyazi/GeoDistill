#!/usr/bin/env python
"""CL (README "CL lock", NOT YET LOCKED -- draft 2026-12-04): the ST design with a CLAUDE model as the single closed teacher.
This script only (1) reads the Claude teacher through the kit (kit/geogate.py, unchanged) and (2) converts the reads into the
teacher-read files that geo_st.py (locked, unchanged) consumes. Training, student reads and the analysis are geo_st.py with
teacher = "claude_<tag>" (slurm/geo_st.sh claude_<tag>).

Per pool call (8,453 calls = the G3c pool; records from claude_records.py):
  8 questions x 4 sampled one-word answers  -> geometry target (s4 file; the geo and v4 arms)
  + 28 more samples of question 0           -> q0 from 32 answers (s32 file; the v32 arm, equal API cost to geo)
No sampling parameters are sent (the API default temperature 1.0). Thinking off (Haiku 5.5, Opus 5) or "between_tools"
(Sonnet 5.5; no tool use happens, tool_choice none). Unparsed answers and refusals are dropped from the counts (kit rule).

python geo_cl.py stage=check  model=<m> cap=<usd> [conc=8]  # 40 calls; cache share, unparsed share, split-vote share, USD and hours projected
python geo_cl.py stage=reads  model=<m> cap=<usd> [conc=8]  # all pool calls (checkpointed, resumable); hard USD cap
python geo_cl.py stage=convert model=<m>              # -> teacher_reads_q8uab_claude_<tag>_s4.json / _s32.json (+ empty q8ug)
"""
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, "/home/arya/geodistill/kit")
import geogate as GG  # noqa: E402
import verdictgate as V  # noqa: E402

BASE = Path("/data/models/graybox_ws/outputs/geodistill")
CD = BASE / "claude"
KEY = Path("/data/models/graybox_ws/.secrets/anthropic_key")
PRICE = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-5": (2.0, 10.0), "claude-opus-5": (5.0, 25.0)}   # USD per MTok in/out
TAG = {"claude-haiku-5-5": "haiku55", "claude-sonnet-5-5": "sonnet55", "claude-opus-5": "opus5"}
N, EXTRA = 4, 28


class Meter(V.SpendCap):
    """SpendCap that also sums the token types, for the cache check."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.tok = {"in": 0, "cw": 0, "cr": 0, "out": 0, "n": 0}

    def charge(self, u):
        super().charge(u)
        t = self.tok
        t["in"] += u.input_tokens; t["out"] += u.output_tokens; t["n"] += 1
        t["cw"] += getattr(u, "cache_creation_input_tokens", 0) or 0
        t["cr"] += getattr(u, "cache_read_input_tokens", 0) or 0


def client():
    import anthropic
    return anthropic.AsyncAnthropic(api_key=KEY.read_text().strip(), max_retries=10)


def records():
    return V.load_jsonl(CD / "pool_records.jsonl")


def run(model, cap, recs, out, ledger, conc=8):
    m = Meter(cap, *PRICE[model], ledger=ledger)
    ask = GG.anthropic_asker(client(), model, m, n=N, extra_q0=EXTRA)
    asyncio.run(GG.teacher_reads(recs, ask, out, conc=conc))
    return m


def stage_check(model, cap, conc=8, n_calls=40):
    import time
    CD.mkdir(parents=True, exist_ok=True)
    out = CD / f"check_{TAG[model]}.jsonl"
    assert not out.exists(), f"{out} exists; the check runs once"
    recs = records()
    recs = recs[:: max(1, len(recs) // n_calls)][:n_calls]           # spread over the pool, not the first calls only
    t0 = time.time()
    m = run(model, cap, recs, out, CD / f"ledger_check_{TAG[model]}.json", conc)
    hours = (time.time() - t0) / len(recs) * 8453 / 3600
    t = m.tok
    share = t["cr"] / max(1, t["in"] + t["cw"] + t["cr"])
    rows = V.load_jsonl(out)
    unp = sum(sum(r["n_unparsed"]) + r["q0_extra"]["n_unparsed"] for r in rows) / (len(rows) * (8 * N + EXTRA))
    split_q = [sum(1 for y, n in zip(r["k_yes"], r["k_no"]) if y > 0 and n > 0) for r in rows]
    split_any = sum(x > 0 for x in split_q) / len(rows)                  # Gemma-4: 9.7% of calls; Qwen3.8-27B: 58%
    print("CL CHECK", model, json.dumps(t), "cache-read share", round(share, 3), "unparsed share", round(unp, 3),
          "USD per call", round(m.spent / len(rows), 5), "projected USD for 8453 calls", round(m.spent / len(rows) * 8453, 1),
          "projected hours at this concurrency", round(hours, 1), "share of calls with a split vote on any question", round(split_any, 3),
          "split questions per call", round(sum(split_q) / len(rows), 2), flush=True)
    assert share > 0.8, "cache reads do not dominate: fix the request prefix before any full run"
    assert unp < 0.05, "too many unparsed answers"


def stage_reads(model, cap, conc=8):
    m = run(model, cap, records(), CD / f"reads_{TAG[model]}.jsonl", CD / f"ledger_{TAG[model]}.json", conc)
    print("CL READS DONE", model, "spent USD", round(m.spent, 2), json.dumps(m.tok), flush=True)


def stage_convert(model):
    rows = {r["id"]: r for r in V.load_jsonl(CD / f"reads_{TAG[model]}.jsonl")}
    keys = list(json.loads((BASE / "g3c_data.json").read_text())["calls"])
    miss = [k for k in keys if k not in rows]
    assert not miss, f"{len(miss)} pool calls have no Claude read"
    s4, s32 = {}, {}
    for k in keys:
        r = rows[k]
        s4[k] = [[y + 3 / 8 for y in r["k_yes"]], [n + 3 / 8 for n in r["k_no"]]]
        e = r["q0_extra"]
        s32[k] = [[r["k_yes"][0] + e["k_yes"] + 3 / 8], [r["k_no"][0] + e["k_no"] + 3 / 8]]
    t = f"claude_{TAG[model]}"
    for name, d in ((f"teacher_reads_q8uab_{t}_s4.json", s4), (f"teacher_reads_q8uab_{t}_s32.json", s32),
                    (f"teacher_reads_q8ug_{t}_s4.json", {}), (f"teacher_reads_q8ug_{t}_s32.json", {})):
        p = BASE / name
        assert not p.exists(), f"{p} exists"
        p.write_text(json.dumps(d))
    unp = sum(sum(r["n_unparsed"]) for r in rows.values()) / (len(rows) * 8 * N)
    print("CL CONVERT", t, len(keys), "calls; unparsed share (8 x 4)", round(unp, 4), flush=True)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    st, model = kw["stage"], kw["model"]
    assert model in PRICE, f"model must be one of {list(PRICE)}"
    if st == "check":
        stage_check(model, float(kw["cap"]), int(kw.get("conc", 8)))
    elif st == "reads":
        stage_reads(model, float(kw["cap"]), int(kw.get("conc", 8)))
    elif st == "convert":
        stage_convert(model)

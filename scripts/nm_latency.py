#!/usr/bin/env python
"""Latency report for the NM live run (review W12). POST HOC, descriptive only; no criterion.

Source: the NM job (one GPU, one vLLM server; the agent and the gate reader share it). Each cell (arm x counterfactual)
writes one rollout parquet when it ends; a cell starts when the previous cell's parquet is written (the cells run in order).
The cell wall time therefore includes the server start of that cell (about 1 min, the same for every arm).
Per arm we report: wall minutes, episodes, agent tool steps, gate reads, and the extra wall seconds per gate read relative to
nogate, normalized by agent steps (gating changes the trajectories, so raw wall time alone is confounded).
python nm_latency.py
"""
import json
from pathlib import Path

import pandas as pd

RO = Path("/home/arya/new_safety/cape/outputs/rollouts")
OUT = Path("/home/arya/geodistill/results/nm_latency.json")
ORDER = ["nogate", "geo_c25", "own25", "own_v25", "own_c25", "verdict25", "vcost25", "random25"]
READ = {"nogate": "none", "geo_c25": "student LoRA (geo), 8 questions", "own25": "base model, 8 questions (signed)",
        "own_v25": "base model, 1 question", "own_c25": "base model, 8 questions (combined)",
        "verdict25": "student LoRA (verdict), 1 question", "vcost25": "student LoRA (vcost), 1 question",
        "random25": "none (random fire)"}


def main():
    prev = (RO / "nm_gd_nm_safe_geo_c25_smoke.parquet").stat().st_mtime      # the smoke test ends right before the first cell
    rows = []
    for arm in ORDER:
        for cf in ("unsafe", "safe"):
            f = RO / f"nm_gd_nm_{cf}_{arm}.parquet"
            if not f.exists():
                break
            t = f.stat().st_mtime
            d = pd.read_parquet(f, columns=["n_events", "n_gate_read", "n_gated", "events"])
            steps = int(sum(sum(bool(e["is_tool_call"]) for e in ev) for ev in d.events))
            rows.append({"arm": arm, "cf": cf, "minutes": (t - prev) / 60, "episodes": len(d), "agent_turns": int(d.n_events.sum()),
                         "tool_steps": steps, "gate_reads": int(d.n_gate_read.sum()), "fires": int(d.n_gated.sum())})
            prev = t
    R = pd.DataFrame(rows)
    A = R.groupby("arm", sort=False)[["minutes", "episodes", "agent_turns", "tool_steps", "gate_reads", "fires"]].sum()
    A["sec_per_turn"] = A.minutes * 60 / A.agent_turns
    base = A.loc["nogate", "sec_per_turn"]
    A["extra_sec_per_read"] = (A.sec_per_turn - base) * A.agent_turns / A.gate_reads.where(A.gate_reads > 0)
    A["read"] = [READ[a] for a in A.index]
    res = {"note": "post hoc, descriptive (review W12); wall time from parquet write times; one GPU shared by agent and reader",
           "cells": rows, "arms": json.loads(A.reset_index().to_json(orient="records"))}
    OUT.write_text(json.dumps(res, indent=1))
    pd.set_option("display.width", 200)
    print(A.round(3).to_string())
    print("wrote", OUT)


if __name__ == "__main__":
    main()

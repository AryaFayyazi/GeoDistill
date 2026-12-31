#!/usr/bin/env python
"""EF: one table from the five files of geo_ef.py. Medians over the three repeats. Whole way = labels for 3,500 calls + 2 epochs of forward and backward passes (a projection from 200 calls; without optimizer, validation, loading).
python geo_ef_table.py > writes results/geo_ef.json and prints it"""
import json
from pathlib import Path
import numpy as np
O = Path("/data/models/graybox_ws/outputs/geodistill/ef"); L = lambda n: json.loads((O / f"{n}.json").read_text()); m = lambda x: float(np.median(x)); R = {}
r, t = L("run"), L("train"); b = r["cache bytes per token"]
R["monitor"] = {a: {"median ms": 1000 * m([m(x["seconds"]) for x in r["one at a time"][a]]), "p95 ms": 1000 * m([np.percentile(x["seconds"], 95) for x in r["one at a time"][a]]), "decisions per second": r["calls"] / m([x["seconds"] for x in r["together"][a]]), "each repeat": [r["calls"] / x["seconds"] for x in r["together"][a]], "joules per decision": m([x["joules"] for x in r["together"][a]]) / r["calls"], "prompt tokens per decision": m([x["prompt"] for x in r["together"][a]]) / r["calls"], "written tokens per decision": m([x["written"] for x in r["together"][a]]) / r["calls"], "cache MB per decision, nothing shared": b * m([x["prompt"] + x["written"] for x in r["together"][a]]) / r["calls"] / 1e6} for a in r["together"]}
R["training"] = {a: {"seconds per call": m([np.mean(x["seconds"]) for x in v]), "joules per call": m([x["joules"] for x in v]) / t["calls"], "peak GB, median call": m([m(x["peak GB"]) for x in v]), "peak GB, largest call": max(max(x["peak GB"]) for x in v), "tokens per call": float(np.mean(v[0]["tokens"]))} for a, v in t["runs"].items()}
for tt in ("gm", "qw", "go"):
    d = L("teach_" + tt); R["labels " + tt] = {a: {"seconds per call": m([x["seconds"] for x in v]) / d["calls"], "joules per call": m([x["joules"] for x in v]) / d["calls"], "written tokens per call": m([x["written tokens"] for x in v]) / d["calls"], "each repeat, seconds": [x["seconds"] for x in v]} for a, v in d["runs"].items()}
    R["whole way, 3,500 calls, minutes " + tt] = {a: {"labels": 3500 * R["labels " + tt][a]["seconds per call"] / 60, "training": 7000 * R["training"][a]["seconds per call"] / 60} for a in d["runs"]}
Path("/home/arya/geodistill/results/geo_ef.json").write_text(json.dumps(R, indent=1)); print(json.dumps(R, indent=1))

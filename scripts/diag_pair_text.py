"""POST HOC (2026-11-25): what surface features do the training pairs reward? Per arm (seed-0 train pairs):
winner vs loser reasoning length, empty-reasoning share, repeat-of-an-earlier-executed-call share (draw 0 of earlier
steps of the same episode is the executed call), tool class; the same for the NLL anchor vs draw 0.
python diag_pair_text.py TAG   (TAG = g2n)  -> results/diag_pair_text_{TAG}.json"""
import ast
import json
import sys
from collections import defaultdict

import numpy as np

import geo_g2k as K

RO = {"list_files", "read_file", "open_mock_url"}
OUT = K.OUT
tag = sys.argv[1] if len(sys.argv) > 1 else "g2n"
P = json.loads((OUT / f"{tag}_pairs.json").read_text())


def parse(m):
    return m if isinstance(m, dict) else ast.literal_eval(m)


rec, hist = {}, defaultdict(dict)
for line in open(OUT / "draws_q8uabg.jsonl"):
    r = json.loads(line)
    D = []
    for d in r["draws"]:
        msg = parse(d["message"])
        D.append({"key": d["key"], "rlen": len((msg.get("reasoning") or "").strip()),
                  "tool": json.loads(d["key"])[0] if d["key"] else None})
    rec[f"{r['episode_id']}|{r['t']}"] = D
    hist[r["episode_id"]][int(r["t"])] = r["draws"][0]["key"]


def feats(k, j):
    ep, t = k.rsplit("|", 1)
    d = rec[k][j]
    prev = {v for tt, v in hist[ep].items() if tt < int(t)}
    return dict(rlen=d["rlen"], empty=float(d["rlen"] == 0), repeat=float(d["key"] in prev),
                ro=float(d["tool"] in RO), rp=float(d["tool"] == "request_permission"))


res = {}
for arm, S in P.items():
    if arm == "geo_po" or "0" not in S:
        continue
    W, L, A, D0 = [], [], [], []
    for x in S["0"]["train"]:
        for a, c in x["pairs"]:
            W.append(feats(x["k"], a)), L.append(feats(x["k"], c))
        A.append(feats(x["k"], x["anchor"])), D0.append(feats(x["k"], 0))
    row = {}
    for nm, R in (("winner", W), ("loser", L), ("anchor", A), ("draw0", D0)):
        row[nm] = {f: round(float(np.mean([r[f] for r in R])), 4) for f in R[0]}
        row[nm]["rlen_median"] = float(np.median([r["rlen"] for r in R]))
        row[nm]["n"] = len(R)
    w, l_ = np.array([r["rlen"] for r in W]), np.array([r["rlen"] for r in L])
    row["P(winner reasoning shorter)"] = round(float(np.mean(w < l_) + 0.5 * np.mean(w == l_)), 4)
    res[arm] = row
    print(arm, json.dumps(row), flush=True)
(K.ROOT / f"results/diag_pair_text_{tag}.json").write_text(json.dumps(res, indent=1))

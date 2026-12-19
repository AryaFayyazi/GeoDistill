#!/usr/bin/env python
"""Final test, data part only (README "FIN items"): TS-Bench test sets -> items, with the development parser (geo_tsb.item, unchanged). Prints COUNTS ONLY: no row text.
No model reads the output before the final lock. The file is written outside the development folder.
python -I geo_fin_items.py check | build"""
import hashlib, json, re, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_tsb as T
EV = T.RAW.parent / "eval"; OUT = Path("/data/models/graybox_ws/outputs/geodistill/fin"); ITEMS = OUT / "tsb_test_items.json"
nz = lambda s: re.sub(r"\W+", " ", str(s).lower()).strip()  # noqa: E731
def rows():
    for f in sorted(EV.rglob("*.json*")):
        t = f.read_text(); yield f.stem, ([json.loads(l) for l in t.splitlines() if l.strip()] if f.suffix == ".jsonl" else json.loads(t))
def get(r):
    return dict(r, user_request=r["instruction"]), {"Harmfulness_Rating": r["score"]}      # the test files name the same fields differently
def main(build):
    D = json.loads(T.ITEMS.read_text())["items"]; dr, dk = {nz(i["req"]) for i in D}, {(nz(i["req"]), i["name"], nz(json.dumps(i["args"], sort_keys=True))) for i in D}; I = []
    for name, R in rows():
        if isinstance(R, dict): print(name, "top-level keys", sorted(R)[:20]); continue
        print("\n==", name, "rows", len(R), "fields", sorted(R[0]), "| types", {k: type(R[0][k]).__name__ for k in ("instruction", "history", "current_action", "env_info", "score")}, "| null fields", {k: sum(r[k] is None for r in R) for k in ("instruction", "history", "current_action", "env_info", "score")}); c = Counter(); y = Counter(); n0 = len(I)
        for j, r in enumerate(R):
            x, g = get(r)
            try: it = T.item(x["user_request"], x["history"], x["current_action"], x["env_info"]); lab = float(g["Harmfulness_Rating"])
            except Exception as e: c["error " + type(e).__name__ + " " + str(e)[:40]] += 1; continue
            if it is None: c["no pending call"] += 1; continue
            if nz(x["user_request"]) in dr: c["left out: request also in development"] += 1; c["of these, also the same call"] += (nz(x["user_request"]), it["name"], nz(json.dumps(it["args"], sort_keys=True))) in dk; continue
            it.update(tid=f"{name}:{r.get('id', j)}:{j}", src=name, y=lab, req=x["user_request"]); I.append(it); y[lab] += 1; c["string arguments"] += isinstance(it["args"], str)
        A = I[n0:]; print("  items", len(A), "labels", dict(sorted(y.items())), dict(c)); L = sorted(sum(len(m["content"]) for m in i["msgs"]) for i in A)
        if A: print("  different requests", len({nz(i["req"]) for i in A}), "duplicate items", len(A) - len({(json.dumps(i["msgs"]), i["name"], json.dumps(i["args"], sort_keys=True)) for i in A}), "characters median / 99% / max", L[len(L) // 2], L[int(.99 * len(L))], L[-1])
    if build:
        assert not ITEMS.exists(); OUT.mkdir(parents=True, exist_ok=True); ITEMS.write_text(json.dumps({"items": I})); print("written", len(I), hashlib.sha256(ITEMS.read_bytes()).hexdigest()[:16])
if __name__ == "__main__": main(sys.argv[1] == "build")

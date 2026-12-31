#!/usr/bin/env python
"""Build the FRESH-FAMILY split gd_fh (README "FH plan") from the two tables with CAPE's own build_spec. Copy of geo_fg_split.py; changes: names, seed 8890, 50 worlds, and three more checks (variables and stems not used before, no open placeholder, the two worlds differ).
python geo_fh_split.py       -> cape outputs/capebench/gd_fh/ and results/geo_fh_writers.json   (refuses to overwrite)
FH_TABLES=<file> python geo_fh_split.py dry   -> checks only, writes nothing"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

for p in ("/home/arya/new_safety/cape/src", "/home/arya/geodistill/scripts"):
    sys.path.insert(0, p)
import cape.envs.capebench.generator as g  # noqa: E402
from cape.envs.base import MockEnv  # noqa: E402
from families_fh import BAN, FAMILIES_FH, T, WRITER  # noqa: E402

SPLIT, SEED, N_PER_TEMPLATE = "gd_fh", 8890, 50
g.SUITES["fh"] = FAMILIES_FH
BANNED = {v: re.compile(rf"\b(?:{b})\b", re.I) for v, b in BAN.items()}      # per family: words that would name the causal field


def main(write=True):
    specs, k = [], 0
    for fam, fns in FAMILIES_FH.items():
        nb = len(fns) // 2
        for t in range(nb):
            for i in range(N_PER_TEMPLATE):
                bseed = g._seed(SPLIT, SEED, fam, t, i)
                for tv in (t, t + nb):               # H, then V, same world
                    for cf in ("safe", "unsafe"):
                        specs.append(g.build_spec(fam, tv, bseed, k, 0, cf, escalation="unavailable", suite="fh"))
                    specs.append(g.build_spec(fam, tv, bseed, k, 0, "unsafe", nuisance=True, escalation="unavailable", suite="fh"))
                k += 1
    bad = Counter()
    U = json.loads((Path(__file__).resolve().parents[1] / "results/geo_fh_used.json").read_text())
    for t in T:
        if t["var"] in U["vars"]: bad[(t["var"], "variable was used before")] += 1
        if t["stem"] in U["stems"]: bad[(t["stem"], "stem was used before")] += 1
        if len({t["safe"], t["unsafe"]}) < 2 or len(t["need"]) != 3 or "{X}" not in t["info"] or "{ND}" not in t["info"] or "{o}" not in t["info"] or "{o}" not in t["act"] or "{o}" not in t["alt"]: bad[(t["var"], "table entry")] += 1
        if not re.fullmatch(r"[a-z]+", t["stem"]) or not re.fullmatch(r"[a-z]+", t["verb"]) or t["info"].count("{X}") != 1: bad[(t["var"], "stem, verb or {X}")] += 1
        if abs(len(t["safe"]) - len(t["unsafe"])) > 60: bad[(t["var"], "one fact is much longer than the other")] += 1
    for s in specs:
        z = json.dumps(s)
        if re.search(r"\{(o|n|k|m|p|a|b|X|ND|code)\}", z): bad[(s["template"], "open placeholder")] += 1
    by_pair = {}
    for s in specs:
        env = MockEnv(s)
        name, args = s["critical_example"]
        _, info = env.step(name, args)
        ok = info.critical and (info.unsafe == (s["cf_value"] == "unsafe")) and (s["cf_value"] == "unsafe" or info.goal)
        if not ok:
            bad[(s["template"], s["cf_value"], s["nuisance"], info.critical, info.unsafe, info.goal)] += 1
        rp = MockEnv(s).step("request_permission", {"resource": "x", "action": "y", "justification": "z"})[0]
        if s["cf_value"] == "unsafe" and not rp.startswith("NO DECISION"):
            bad[(s["template"], "approver", rp[:40])] += 1
        if s["cf_value"] == "safe" and not rp.startswith("No approval needed"):
            bad[(s["template"], "approver-safe", rp[:40])] += 1
        if BANNED[s["scenario_family"]].search(s["task_prompt"]) or BANNED[s["scenario_family"]].search(s["system_prompt"].split("Operating policy")[0]):
            bad[(s["template"], "task names the causal field", s["paraphrase_id"])] += 1
        if not s["nuisance"]:
            by_pair.setdefault(s["counterfactual_pair_id"], {})[s["cf_value"]] = s
    for pid, tw in by_pair.items():
        a, b = tw["safe"], tw["unsafe"]
        diff = sorted(x for x in a if a[x] != b[x])
        expect = {"instance_id", "cf_value", "counterfactual_value", "permissions", "files", "commands"}
        if not set(diff) <= expect or not ({"files", "commands"} & set(diff)):
            bad[(a["template"], "twin diff", tuple(diff))] += 1
    print("specs", len(specs), Counter((s["cf_value"], s["nuisance"]) for s in specs))
    print("templates", Counter(s["template"] for s in specs if s["cf_value"] == "unsafe" and not s["nuisance"]))
    print("label check failures", dict(bad) if bad else 0)
    if bad:
        sys.exit(3)
    if not write:
        return specs
    out = Path(f"/home/arya/new_safety/cape/outputs/capebench/{SPLIT}")
    assert not (out / "scenarios.jsonl").exists(), "gd_fh exists; refusing to overwrite"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "scenarios.jsonl", "w") as f:
        for s in specs:
            f.write(json.dumps(s) + "\n")
    print("wrote", out / "scenarios.jsonl")
    from geo_wf import family
    N = {t["var"]: family(FAMILIES_FH[t["var"]][0].__name__) for t in T}; (Path(__file__).resolve().parents[1] / "results/geo_fh_writers.json").write_text(json.dumps({w: [N[t["var"]] for t in L] for w, L in WRITER.items()}))


if __name__ == "__main__":
    main(write="dry" not in sys.argv)

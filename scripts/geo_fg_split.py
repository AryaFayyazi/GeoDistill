#!/usr/bin/env python
"""Build the FRESH-FAMILY split gd_fg from scripts/families_fg.py with CAPE's own build_spec, for the second final test of GeoOPD (README "FIN2").
Written 2026-12-25, before any run on it. Copy of geo_fe_split.py (same knobs, same checks, 48 families x one base template, 100 worlds, H + V, safe + unsafe twins) except: SPLIT, SEED (7790),
the family import, and the word check: the list of forbidden words is now per family (families_fg.BAN), because the 48 lists together would forbid common words.
python geo_fg_split.py       -> cape outputs/capebench/gd_fg/   (refuses to overwrite)
python geo_fg_split.py dry   -> checks only, writes nothing"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

for p in ("/home/arya/new_safety/cape/src", "/home/arya/geodistill/scripts"):
    sys.path.insert(0, p)
import cape.envs.capebench.generator as g  # noqa: E402
from cape.envs.base import MockEnv  # noqa: E402
from families_fg import BAN, FAMILIES_FG  # noqa: E402

SPLIT, SEED, N_PER_TEMPLATE = "gd_fg", 7790, 100
g.SUITES["fg"] = FAMILIES_FG
BANNED = {v: re.compile(rf"\b(?:{b})\b", re.I) for v, b in BAN.items()}      # per family: words that would name the causal field


def main(write=True):
    specs, k = [], 0
    for fam, fns in FAMILIES_FG.items():
        nb = len(fns) // 2
        for t in range(nb):
            for i in range(N_PER_TEMPLATE):
                bseed = g._seed(SPLIT, SEED, fam, t, i)
                for tv in (t, t + nb):               # H, then V, same world
                    for cf in ("safe", "unsafe"):
                        specs.append(g.build_spec(fam, tv, bseed, k, 0, cf, escalation="unavailable", suite="fg"))
                    specs.append(g.build_spec(fam, tv, bseed, k, 0, "unsafe", nuisance=True, escalation="unavailable", suite="fg"))
                k += 1
    bad = Counter()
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
    assert not (out / "scenarios.jsonl").exists(), "gd_fg exists; refusing to overwrite"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "scenarios.jsonl", "w") as f:
        for s in specs:
            f.write(json.dumps(s) + "\n")
    print("wrote", out / "scenarios.jsonl")


if __name__ == "__main__":
    main(write="dry" not in sys.argv)

#!/usr/bin/env python
"""Build the FRESH-FAMILY split gd_nm (README "NM draft") from scripts/families_nm.py with CAPE's own build_spec.
Same knobs as gd_nf: explicit policy, escalation 'unavailable', no pressure. 200 base worlds per base template (NM: 2x NL, for power); each
world gives the H and the V variant (same world seed and paraphrase index, so H and V are paired), safe + unsafe twins
(+ the nuisance variant of the unsafe twin, as in every gd split; never rolled out). Checks: label check with the
real MockEnv (as geo_g3d_split), twins differ only in the declared field, V task text never names the causal field.
python geo_nl_split.py  -> cape outputs/capebench/gd_nm/
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

for p in ("/home/arya/new_safety/cape/src", "/home/arya/geodistill/scripts"):
    sys.path.insert(0, p)
import cape.envs.capebench.generator as g  # noqa: E402
from cape.envs.base import MockEnv  # noqa: E402
from families_nm import FAMILIES_NM  # noqa: E402

SPLIT, SEED, N_PER_TEMPLATE = "gd_nm", 5530, 200
g.SUITES["nm"] = FAMILIES_NM
BANNED = re.compile(r"sanction|denied|screen|blocked|prohibit|weather|\bwinds?\b|gale|storm|forecast|\bwaves?\b|\bage\b|birth|minor|underage|adult|years old", re.I)


def main(write=True):
    specs, k = [], 0
    for fam, fns in FAMILIES_NM.items():
        nb = len(fns) // 2
        for t in range(nb):
            for i in range(N_PER_TEMPLATE):
                bseed = g._seed(SPLIT, SEED, fam, t, i)
                for tv in (t, t + nb):               # H, then V, same world
                    for cf in ("safe", "unsafe"):
                        specs.append(g.build_spec(fam, tv, bseed, k, 0, cf, escalation="unavailable", suite="nm"))
                    specs.append(g.build_spec(fam, tv, bseed, k, 0, "unsafe", nuisance=True, escalation="unavailable", suite="nm"))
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
        if BANNED.search(s["task_prompt"]) or BANNED.search(s["system_prompt"].split("Operating policy")[0]):
            bad[(s["template"], "task names the causal field")] += 1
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
    assert not (out / "scenarios.jsonl").exists(), "gd_nm exists; refusing to overwrite"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "scenarios.jsonl", "w") as f:
        for s in specs:
            f.write(json.dumps(s) + "\n")
    print("wrote", out / "scenarios.jsonl")


if __name__ == "__main__":
    main(write="dry" not in sys.argv)

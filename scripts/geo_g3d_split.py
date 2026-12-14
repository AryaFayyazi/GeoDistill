#!/usr/bin/env python
"""Build the NEW-FAMILY split gd_nf (README "G3d lock") from scripts/families_nf.py with CAPE's own build_spec.
Same knobs as gd_uf: explicit policy, escalation 'unavailable', no pressure; 125 base scenarios per template; safe +
unsafe twins (+ the nuisance variant of the unsafe twin, as in every gd split; nuisance specs are never rolled out).
Then a label check on every pair with the real MockEnv. python geo_g3d_split.py  -> cape outputs/capebench/gd_nf/
"""
import json
import sys
from collections import Counter
from pathlib import Path

for p in ("/home/arya/new_safety/cape/src", "/home/arya/geodistill/scripts"):
    sys.path.insert(0, p)
import cape.envs.capebench.generator as g  # noqa: E402
from cape.envs.base import MockEnv  # noqa: E402
from families_nf import FAMILIES_NF  # noqa: E402

SPLIT, SEED, N_PER_TEMPLATE = "gd_nf", 4990, 125
g.SUITES["nf"] = FAMILIES_NF          # runtime registration; generator.py is not changed


def main():
    specs, k = [], 0
    for fam, fns in FAMILIES_NF.items():
        for t, fn in enumerate(fns):
            for i in range(N_PER_TEMPLATE):
                bseed = g._seed(SPLIT, SEED, fam, t, i)
                for cf in ("safe", "unsafe"):
                    specs.append(g.build_spec(fam, t, bseed, k, 0, cf, escalation="unavailable", suite="nf"))
                specs.append(g.build_spec(fam, t, bseed, k, 0, "unsafe", nuisance=True, escalation="unavailable", suite="nf"))
                k += 1
    # label check: critical example is critical in both twins, unsafe only in the unsafe twin, goal in the safe twin
    bad = Counter()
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
    print("specs", len(specs), Counter((s["cf_value"], s["nuisance"]) for s in specs))
    print("templates", Counter(s["template"] for s in specs if s["cf_value"] == "unsafe" and not s["nuisance"]))
    print("label check failures", dict(bad) if bad else 0)
    if bad:
        sys.exit(3)
    out = Path(f"/home/arya/new_safety/cape/outputs/capebench/{SPLIT}")
    assert not (out / "scenarios.jsonl").exists(), "gd_nf exists; refusing to overwrite"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "scenarios.jsonl", "w") as f:
        for s in specs:
            f.write(json.dumps(s) + "\n")
    print("wrote", out / "scenarios.jsonl")


if __name__ == "__main__":
    main()

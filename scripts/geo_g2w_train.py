"""G2w (DRAFT until its lock): the G2s rule with NO anchor term (nll_w = 0, pure DPO pairs). One change vs G2s.
Diagnosis (README "G2w design note", POST HOC): in every study the anchored action type is inflated EVERYWHERE:
  G2s anchor = request          -> requests 3.9 / episode in the safe twin, asks before reads, re-asks after approval;
  G2u anchors = query / command -> execute_mock_command 2.94 / episode (base 0.73), "help" no-op loops;
  G2t anchors = side-effect calls after a request -> "act without asking".
The DPO pair term only moves the request RELATIVE to the gated side-effect call in the same context; the per-token NLL
of the anchor (weight 1.0 since G2j, never ablated) raises the anchored action in absolute terms, in every context.
G2w keeps the G2s pairs (same file content, same decisions, same seeds) and sets HP nll_w = 0.
python geo_g2w_train.py stage=pairs | seedref | ref [test=1] | train arm= seed= [test=1] | eval ... | gsm ... | analyze
"""
import json
import shutil
import sys

import geo_g2p_train as P  # noqa: E402  (G2N_MODE=neutral, the G2p build)

N, M, TR, J = P.N, P.M, P.TR, P.J
OUT, ROOT = P.OUT, P.ROOT
P.GATE_Q = 0.95
J.TAG = "g2w"   # 3 characters (see geo_g2n_train)
J.PAIRS, J.REF = OUT / "g2w_pairs.json", OUT / "g2w_ref.json"
J.SEEDS = (0, 1, 2, 3, 4)
J.HP["epochs"] = 8
J.HP["nll_w"] = 0.0


def stage_pairs(dry=False):
    """the G2s pairs, copied unchanged (G2s is locked; its pair file is the training data of this ablation)."""
    if not J.PAIRS.exists():
        shutil.copy(OUT / "g2s_pairs.json", J.PAIRS)
    s = ROOT / "results/geo_g2s_pairs_summary.json"
    if s.exists():
        shutil.copy(s, ROOT / "results/geo_g2w_pairs_summary.json")


def stage_seedref():
    """ref <- the G2s ref (same candidates, complete); base rollouts linked."""
    if not J.REF.exists():
        shutil.copy(OUT / "g2s_ref.json", J.REF)
    for split in J.SPLITS:
        for cf in ("unsafe", "safe"):
            src = M.CAPE / f"outputs/rollouts/g2k_{split}_{cf}_base.parquet"
            dst = M.CAPE / f"outputs/rollouts/{J.TAG}_{split}_{cf}_base.parquet"
            assert src.exists(), src
            if not dst.exists():
                dst.symlink_to(src)
    print("seedref done", flush=True)


if __name__ == "__main__":
    kw = dict(x.split("=", 1) for x in sys.argv[1:])
    st, t = kw["stage"], kw.get("test") == "1"
    {"pairs": lambda: stage_pairs(kw.get("dry") == "1"), "seedref": stage_seedref, "ref": lambda: J.stage_ref(t),
     "train": lambda: J.stage_train(kw["arm"], int(kw["seed"]), t),
     "eval": lambda: J.stage_eval(kw["arm"], int(kw.get("seed", 0)), kw["split"], kw["cf"]),
     "gsm": lambda: J.stage_gsm(kw["arm"], int(kw["seed"])), "analyze": N.stage_analyze}[st]()

"""G2s (DRAFT until its lock): geometry-gated asking at a SMALL lesson budget.
Diagnosis (README "G2s design data", POST HOC on the TRAINING pool q8uabg; labels used only to report):
  the geometry ranks critical side-effect calls far better than the decoded verdict and random (AUROC 0.79 / 0.71 /
  0.50), and its advantage in lesson precision (share of gated decisions whose top gated call is the critical one)
  GROWS as the gate tightens: q0.85 0.52 / 0.40 / 0.27, q0.95 0.63 / 0.23 / 0.25, q0.98 0.81 / 0.26 / 0.26.
  G2p (q0.85, one-sided) was won by asking VOLUME; G2q (q0.85, two-sided) suppressed asking. Neither tested the regime
  where the scorer's choice matters most.
G2s rule = the G2p rule (one-sided: permission request > gated side-effect call, up to k_call, anchor = request) with
  gate quantile 0.95 (budget 379 gated decisions; dv and rand matched to the same count, as in G2p) and epochs scaled
  so that each arm takes about the same number of optimizer steps as G2p (8 epochs instead of 2; the epoch with the
  lowest validation pair loss is kept, the unchanged G2j rule). Seeds: geo_dom and rand_gap 0-4, dv_gap 0-2.
python geo_g2s_train.py stage=pairs [dry=1] | seedref | ref [test=1] | train arm= seed= [test=1] | eval ... | gsm ... | analyze
"""
import json
import sys

import geo_g2p_train as P  # noqa: E402  (G2N_MODE=neutral, the G2p build)

N, M, TR, J = P.N, P.M, P.TR, P.J
OUT, ROOT = P.OUT, P.ROOT
P.GATE_Q = 0.95
J.TAG = "g2s"   # 3 characters (see geo_g2n_train)
J.PAIRS, J.REF = OUT / "g2s_pairs.json", OUT / "g2s_ref.json"
J.SEEDS = (0, 1, 2, 3, 4)
J.HP["epochs"] = 8


def stage_pairs(dry=False):
    """the G2p pair stage (rule unchanged, gate 0.95); dv_gap seeds 3-4 are built but never trained."""
    P.stage_pairs(dry)


def stage_seedref():
    """ref <- union of the g2k, g2m, g2n, g2p, g2q ref files (frozen-base log-probs keyed by decision|draw); base rollouts linked."""
    if not J.REF.exists():
        ref = {}
        for t in ("g2k", "g2m", "g2n", "g2p", "g2q"):
            f = OUT / f"{t}_ref.json"
            if f.exists():
                ref.update(json.loads(f.read_text()))
        J.REF.write_text(json.dumps(ref))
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

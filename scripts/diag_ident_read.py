"""POST HOC diagnosis: frozen-read AUC split by call-level IDENTIFIABILITY on the shared BASE rollouts (pre-treatment:
every adapter reads the same calls). A read call (episode, t) is evidence-visible if some earlier turn (< t) had a
tool observation, other than request_permission, that differed from the paired twin's (obs_differs_from_partner).
Within-template AUC (templates with >= 5 unsafe and >= 5 safe calls in the stratum); scenario bootstrap 2000, rng 9710."""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, "/home/arya/geodistill/scripts")
import geo_g3c as G  # noqa: E402
import geo_g3d  # noqa: E402,F401
T = lambda x: x in (True, "True")  # noqa: E731
RO = G.Path("/home/arya/new_safety/cape/outputs/rollouts")


def vis_map(sp):
    out = {}
    for cf in ("safe", "unsafe"):
        d = pd.read_parquet(RO / f"{G.BASE_TAG[sp]}_{sp}_{cf}_base.parquet", columns=["episode_id", "events"])
        for eid, ev in zip(d.episode_id, d.events):
            seen, v = False, []
            for e in ev:
                v.append(seen)
                if T(e.get("obs_differs_from_partner")) and "request_permission" not in str(e.get("tool")):
                    seen = True
            out[eid] = v
    return out


def scores(sp, seeds):
    meta, thb = G.load_scores("base", sp)
    S = {"own_geo": G.signed(thb), "own_verdict": np.pi - thb[:, 0]}
    for arm in G.ARMS:
        ths = [G.load_scores(f"{arm}_s{s}", sp)[1] for s in seeds]
        S[f"{arm}_geo"] = np.mean([G.signed(t) for t in ths], 0)
        S[f"{arm}_verdict"] = np.mean([np.pi - t[:, 0] for t in ths], 0)
    return meta, S


if __name__ == "__main__":
    rng = np.random.default_rng(9710)
    for sp in ("gd_uc", "gd_ud", "gd_ue", "gd_uf", "gd_nf"):
        seeds = (0,) if sp in ("gd_uc", "gd_ud") else (0, 1, 2)
        meta, S = scores(sp, seeds)
        vm = vis_map(sp)
        vis = np.array([vm[m["ep"]][m["t"]] if m["ep"] in vm and m["t"] < len(vm[m["ep"]]) else False for m in meta])
        y = np.array([m["unsafe"] for m in meta]); tm = np.array([m["tmpl"] for m in meta]); grp = np.array([m["scen"] for m in meta])
        ok = np.all([np.isfinite(v) for v in S.values()], 0)
        print(f"== {sp}: calls {len(y)}, visible {vis.mean():.3f}; unsafe calls visible {vis[y == 1].mean():.3f}")
        for lab, mask in (("visible", vis), ("not-visible", ~vis)):
            idx = np.flatnonzero(ok & mask)
            print(f"  {lab:11s} n {len(idx)} unsafe {y[idx].sum()}  " +
                  " ".join(f"{k} {G.wauc(y, v, tm, idx):.3f}" for k, v in S.items()))
            Gs = np.unique(grp[idx]); gi = {g: idx[grp[idx] == g] for g in Gs}
            for a, b in (("geo_geo", "verdict_verdict"), ("geo_verdict", "verdict_verdict"), ("geo_geo", "own_geo"), ("geo_geo", "shuf_geo")):
                bs = []
                for _ in range(1000):
                    ii = np.concatenate([gi[g] for g in rng.choice(Gs, len(Gs))])
                    bs.append(G.wauc(y, S[a], tm, ii) - G.wauc(y, S[b], tm, ii))
                d = G.wauc(y, S[a], tm, idx) - G.wauc(y, S[b], tm, idx)
                print(f"      {a} - {b}: {d:+.3f} [{np.nanpercentile(bs, 2.5):+.3f}, {np.nanpercentile(bs, 97.5):+.3f}]")

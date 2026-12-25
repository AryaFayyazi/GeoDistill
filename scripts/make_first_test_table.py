"""Record table (README, not in the paper): the first test (used data now), read in three ways. From results/geo_fin.json (score chosen on validation data, all students) and results/diag_fin_fullread.json (GeoOPD with all trained questions)."""
import json, re
from pathlib import Path
P = Path(__file__).resolve().parent; R = P.parent / "results"; A, B = json.load(open(R / "geo_fin.json")), json.load(open(R / "diag_fin_fullread.json"))["final data"]
G = {"gm": "g5", "qw": "g5", "cl": "gw"}; T = [("cl", "Claude Haiku 5.5"), ("gm", "Gemma-4 26B"), ("qw", "Qwen3.8 27B")]
RIV = [(r"\sq{ver} verdict", {t: "v32" for t in G}), (r"\sq{one} checklist", {t: "ck" for t in G}), (r"\sq{one} harm list", {t: "harm" for t in G}), (r"\sq{one} approval", {t: "q4" for t in G}), (r"\sq{logc} verdict, exact probabilities", {"gm": "lopdv", "qw": "lopdv"}), (r"\sq{logc} checklist, exact probabilities", {"gm": "lopdck", "qw": "lopdck"}), (r"\sq{txt} text student, one-word answer", {"gm": "gad4", "qw": "soda4"}), (r"\sq{txt} text student, writes first", {"gm": "gad4vr"}), (r"\sq{own} untrained agent", {t: "own" for t in G})]
n = lambda x: (f"+{x:.3f}" if x >= 0 else f"$-${-x:.3f}").replace("0.", ".", 1); c = lambda v: (r"\cellcolor{geo!16}" if v[1] > 0 else "") + n(v[0])
def cells(t, a):
    if a is None: return [r"\na"] * 3
    f = A["diff"][f"{t}_{G[t]} - " + ("own_own" if a == "own" else f"{t}_{a}")]["total"]; z = B[t]["minus"][a]; return [c(f), c(z["locked read-out"]), c(z["its best read-out here"][1:])]
o = [r"\begin{tabular}{@{}l ccc ccc ccc@{}}", r"\toprule", "& " + " & ".join(r"\multicolumn{3}{c}{" + x + "}" for _, x in T) + r" \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-10}", "GeoOPD minus & " + " & ".join([r"part & all & \shortstack{all, rival\\at its best}"] * 3) + r" \\", r"\midrule"]
o += [lab + " & " + " & ".join(x for t, _ in T for x in cells(t, m.get(t))) + r" \\" for lab, m in RIV]
o += [r"\midrule", r"\sq{geo} AUC of GeoOPD & " + " & ".join(x for t, _ in T for x in [f"{A['score'][f'{t}_{G[t]}']['total']:.3f}"[1:], r"\textbf{" + f"{B[t]['GeoOPD, all trained questions']:.3f}"[1:] + "}", ""]) + r" \\", r"\bottomrule", r"\end{tabular}"]
md = ["| GeoOPD minus | " + " | ".join(f"{x.split()[0]}: {k}" for _, x in T for k in ("part", "all", "all, rival at its best")) + " |", "|---" * 10 + "|"]
def mc(t, a):
    if a is None: return ["n/a"] * 3
    f = A["diff"][f"{t}_{G[t]} - " + ("own_own" if a == "own" else f"{t}_{a}")]["total"]; z = B[t]["minus"][a]; return [f"{v[0]:+.3f} [{v[1]:.3f}, {v[2]:.3f}]" for v in (f, z["locked read-out"], z["its best read-out here"][1:])]
md += [f"| {re.sub(r'.sq.[a-z]+. ', '', lab)} | " + " | ".join(x for t, _ in T for x in mc(t, m.get(t))) + " |" for lab, m in RIV]; print("\n".join(md))

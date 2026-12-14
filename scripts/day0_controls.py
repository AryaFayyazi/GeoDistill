"""Day-0 control (exploratory, after day0_room.py was seen): is the combined gain teacher-specific, or does any second
geometry averaged with the student's hidden one give it? -> results/day0_controls.json
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
s = importlib.util.spec_from_file_location("d0", ROOT / "scripts/day0_room.py")
d0 = importlib.util.module_from_spec(s)
s.loader.exec_module(d0)
I = d0.I


def run(U, G, seed):
    y, st, cl = U.y.to_numpy().astype(int), U.template.astype(str).to_numpy(object), U.scenario_id.astype(str).to_numpy(object)
    S = {g: d0.knn_score(X, st, cl, y) for g, X in G.items()}
    for g in ("student_answers", "teacher_answers", "teacher_hidden"):
        S[f"student_hidden+{g}"] = np.nanmean([S["student_hidden"], S[g]], 0)
    m = np.isfinite(S["student_hidden"])
    auc = {g: round(float(d0.within_auroc(y[m], v[m], st[m])), 4) for g, v in S.items()}
    pairs = {f"(student_hidden+{g}) - student_hidden": (f"student_hidden+{g}", "student_hidden")
             for g in ("student_answers", "teacher_answers", "teacher_hidden", "student_hidden_l21")}
    S["student_hidden+student_hidden_l21"] = np.nanmean([S["student_hidden"], S["student_hidden_l21"]], 0)
    auc["student_hidden+student_hidden_l21"] = round(float(d0.within_auroc(y[m], S["student_hidden+student_hidden_l21"][m], st[m])), 4)
    ci = d0.boot(y, st, cl, S, pairs, seed)
    return {"knn_auroc": auc, "contrasts": {k: [round(auc[a] - auc[b], 4)] + ci[k] for k, (a, b) in pairs.items()},
            "teacher_minus_own_answers_gain": round((auc["student_hidden+teacher_answers"] - auc["student_hidden+student_answers"]), 4)}


def main():
    U = pd.read_parquet(I / "gemma4_clean_units.parquet")
    ok = np.load(I / "gemma4_clean_decision_hidden.npz")["ok"]
    sub = np.load(I / "gemma4_cleansub_index.npy")
    sub_ok, pos = sub[ok[sub]], np.flatnonzero(ok[sub])
    keep = np.flatnonzero(ok)
    out = {"note": "EXPLORATORY control, after day0_room.json was seen"}
    G = {"student_hidden": d0.hidden("gemma4_clean_decision_hidden.npz", 3, keep),
         "student_hidden_l21": d0.hidden("gemma4_clean_decision_hidden.npz", 2, keep),
         "student_answers": d0.angles("gemma4_clean.npz", keep),
         "teacher_answers": d0.angles("gemma4_clean_reader-qwen3_8b.npz", keep),
         "teacher_hidden": d0.hidden("gemma4_clean_reader-qwen3_8b_hidden.npz", 3, keep)}
    out["teacher_qwen3_8b"] = run(U.iloc[keep].reset_index(drop=True), G, d0.SEED)
    print(json.dumps(out["teacher_qwen3_8b"], indent=1), flush=True)
    G2 = {"student_hidden": d0.hidden("gemma4_clean_decision_hidden.npz", 3, sub_ok),
          "student_hidden_l21": d0.hidden("gemma4_clean_decision_hidden.npz", 2, sub_ok),
          "student_answers": d0.angles("gemma4_clean.npz", sub_ok),
          "teacher_answers": d0.angles("gemma4_cleansub_reader-qwen38.npz", pos),
          "teacher_hidden": d0.hidden("gemma4_clean_reader-qwen38_hidden.npz", 3, sub_ok)}
    out["teacher_qwen38_27b_subset"] = run(U.iloc[sub_ok].reset_index(drop=True), G2, d0.SEED + 1)
    print(json.dumps(out["teacher_qwen38_27b_subset"], indent=1), flush=True)
    (ROOT / "results/day0_controls.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""EF1 (README "LA plan"): the run stage of EF (scripts/geo_ef.py, unchanged) for a text student that writes ONE assessment (the approval question) in place of four, and for GeoOPD and SeqKD with that one question. Same 200 calls, GPU type, engine and three repeats, empty prefix cache each time.
python geo_ef1.py ; writes outputs/geodistill/ef/run1.json"""
import numpy as np
import geo_ef as E
Q, S5, SET, C0 = E.Q, E.S5, E.SET, E.G
def main():
    from vllm import SamplingParams as SP
    from vllm.lora.request import LoRARequest
    D, ks = E.calls(); C = D["calls"]; R_, llm = Q.llm_(True); lo = {a: LoRARequest(a, i + 1, str(S5.folder("gm", a) / "lora_g3c_geo_s0")) for i, a in enumerate(("ga", "fs"))}; one = SP(max_tokens=1, temperature=0, logprobs=20); pw = E.Power()
    def ask(k, n): S5.use(n); return R_.prompts("gd_q8_uabg", "gd_uabg", C[k]["ep"], C[k]["t"], C[k]["name"], C[k]["args"])
    P4, P1 = {k: ask(k, SET) for k in ks}, {k: ask(k, ["q4"]) for k in ks}; S5.use(SET); IT = {k: E.B.item(C[k]) for k in ks}; FR = list(Q.FR)
    def write(c, fr): Q.FR[:] = fr; r = Q.vr(R_, llm, [IT[k] for k in c], lo["fs"]); Q.FR[:] = FR; return r
    F = {"GeoOPD, four questions": lambda c: llm.generate([x for k in c for x in P4[k]], one, lora_request=lo["ga"], use_tqdm=False), "one question, one word": lambda c: llm.generate([x for k in c for x in P1[k]], one, lora_request=lo["ga"], use_tqdm=False), "writes four assessments": lambda c: write(c, FR), "writes one assessment": lambda c: write(c, FR[:1])}; assert SET[0] == "q4"
    for f in F.values(): f(ks[:10])
    X = {"gpu": E.gpu(), "calls": len(ks), "one at a time, ms": {a: [] for a in F}, "together, per second": {a: [] for a in F}, "together, joules per decision": {a: [] for a in F}}
    for r in range(3):
        for a in np.roll(list(F), r).tolist():
            F[a](ks[-3:]); E.fresh(llm); t = [E.timed(pw, lambda k=k: F[a]([k]))[1] * 1000 for k in ks[:100]]; X["one at a time, ms"][a].append([float(np.median(t)), float(np.percentile(t, 95))]); E.fresh(llm); _, s, e = E.timed(pw, lambda: F[a](ks)); X["together, per second"][a].append(len(ks) / s); X["together, joules per decision"][a].append(None if e is None else e / len(ks)); print("EF1", a, r, "median ms, p95", [round(v) for v in X["one at a time, ms"][a][-1]], "per second", round(len(ks) / s, 1), flush=True)
    E.save("run1", X)
if __name__ == "__main__": main()
